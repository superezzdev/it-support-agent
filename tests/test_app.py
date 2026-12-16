import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

try:
    from pydantic_settings import BaseSettings
except ModuleNotFoundError:
    BaseSettings = BaseModel  # type: ignore[misc,assignment]


def _install_stub_modules():
    """Install minimal stubs for optional cloud/LLM dependencies not present in local test env."""
    if "langchain_google_genai" not in sys.modules:
        mod = types.ModuleType("langchain_google_genai")
        mod.ChatGoogleGenerativeAI = MagicMock()
        mod.GoogleGenerativeAIEmbeddings = MagicMock()
        sys.modules["langchain_google_genai"] = mod

    if "langchain_pinecone" not in sys.modules:
        mod = types.ModuleType("langchain_pinecone")
        mod.PineconeVectorStore = MagicMock()
        sys.modules["langchain_pinecone"] = mod

    if "pinecone" not in sys.modules:
        mod = types.ModuleType("pinecone")
        mod.Pinecone = MagicMock()
        mod.ServerlessSpec = MagicMock()
        sys.modules["pinecone"] = mod

    if "langchain_tavily" not in sys.modules:
        mod = types.ModuleType("langchain_tavily")
        mod.TavilySearch = MagicMock()
        sys.modules["langchain_tavily"] = mod

    if "langchain_core.documents" not in sys.modules:
        core_mod = sys.modules.setdefault("langchain_core", types.ModuleType("langchain_core"))
        docs_mod = types.ModuleType("langchain_core.documents")

        class _Doc:
            def __init__(self, page_content="", metadata=None):
                self.page_content = page_content
                self.metadata = metadata or {}

        docs_mod.Document = _Doc
        core_mod.documents = docs_mod
        sys.modules["langchain_core.documents"] = docs_mod

    if "langchain_core.messages" not in sys.modules:
        core_mod = sys.modules.setdefault("langchain_core", types.ModuleType("langchain_core"))
        msg_mod = types.ModuleType("langchain_core.messages")

        class _Msg:
            def __init__(self, content=""):
                self.content = content

        msg_mod.HumanMessage = _Msg
        msg_mod.SystemMessage = _Msg
        core_mod.messages = msg_mod
        sys.modules["langchain_core.messages"] = msg_mod

    if "langgraph.graph" not in sys.modules:
        lg_mod = sys.modules.setdefault("langgraph", types.ModuleType("langgraph"))
        graph_mod = types.ModuleType("langgraph.graph")

        class _Compiled:
            def invoke(self, state):
                return state

        class _StateGraph:
            def __init__(self, _state_cls):
                pass

            def add_node(self, *_args, **_kwargs):
                pass

            def add_edge(self, *_args, **_kwargs):
                pass

            def add_conditional_edges(self, *_args, **_kwargs):
                pass

            def compile(self):
                return _Compiled()

        graph_mod.StateGraph = _StateGraph
        graph_mod.START = "START"
        graph_mod.END = "END"
        lg_mod.graph = graph_mod
        sys.modules["langgraph.graph"] = graph_mod

    if "langchain_text_splitters" not in sys.modules:
        mod = types.ModuleType("langchain_text_splitters")
        mod.RecursiveCharacterTextSplitter = MagicMock()
        sys.modules["langchain_text_splitters"] = mod

    if "langchain_community.document_loaders" not in sys.modules:
        comm_mod = sys.modules.setdefault("langchain_community", types.ModuleType("langchain_community"))
        loaders_mod = types.ModuleType("langchain_community.document_loaders")
        loaders_mod.PyPDFLoader = MagicMock()
        loaders_mod.TextLoader = MagicMock()
        comm_mod.document_loaders = loaders_mod
        sys.modules["langchain_community.document_loaders"] = loaders_mod

    if "docx" not in sys.modules:
        mod = types.ModuleType("docx")
        mod.Document = MagicMock()
        sys.modules["docx"] = mod

    if "pydantic_settings" not in sys.modules:
        mod = types.ModuleType("pydantic_settings")
        mod.BaseSettings = BaseSettings
        mod.SettingsConfigDict = dict
        sys.modules["pydantic_settings"] = mod


_install_stub_modules()

from app.core.config import Settings, validate_runtime_settings  # noqa: E402
from app.rag import vectorstore, workflow  # noqa: E402
from app.services import audit  # noqa: E402


class ConfigValidationTests(unittest.TestCase):
    def test_production_rejects_missing_keys_and_default_admin_key(self):
        cfg = Settings(
            app_env="production",
            gemini_api_key="",
            pinecone_api_key="",
            tavily_api_key="",
            admin_api_key="change-me",
        )
        errors, warnings = validate_runtime_settings(cfg)
        self.assertIn("GEMINI_API_KEY is missing", errors)
        self.assertIn("PINECONE_API_KEY is missing", errors)
        self.assertTrue(any("ADMIN_API_KEY" in e for e in errors))
        self.assertTrue(any("TAVILY_API_KEY" in w for w in warnings))

    def test_production_valid_configuration(self):
        cfg = Settings(
            app_env="production",
            gemini_api_key="AIza-test",
            pinecone_api_key="pc-test",
            tavily_api_key="tvly-test",
            admin_api_key="a-very-strong-random-key",
        )
        errors, warnings = validate_runtime_settings(cfg)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])


class VectorStoreSafetyTests(unittest.TestCase):
    def test_dimension_mismatch_raises_without_deleting_index(self):
        fake_pc = MagicMock()
        fake_pc.list_indexes.return_value = [{"name": "fde-it-support-rag"}]
        fake_pc.describe_index.return_value = {"dimension": 384}

        with (
            patch.object(vectorstore, "Pinecone", return_value=fake_pc),
            patch.object(vectorstore, "settings", Settings(pinecone_api_key="pc-test", embedding_model="gemini-embedding-001")),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                vectorstore.ensure_index()
            self.assertIn("Refusing to delete", str(ctx.exception))
            fake_pc.delete_index.assert_not_called()

    def test_embedding_dimension_override(self):
        with patch.object(
            vectorstore,
            "settings",
            Settings(embedding_model="gemini-embedding-001", embedding_dimension=1536),
        ):
            self.assertEqual(vectorstore.get_embedding_dimension(), 1536)

    def test_deterministic_chunk_ids_are_stable(self):
        doc_cls = sys.modules["langchain_core.documents"].Document
        chunks = [doc_cls(page_content="VPN setup steps", metadata={"source": "/tmp/a/handbook.md"})]
        chunks_same_name = [doc_cls(page_content="VPN setup steps", metadata={"source": "C:\\docs\\handbook.md"})]
        self.assertEqual(vectorstore.build_chunk_ids(chunks), vectorstore.build_chunk_ids(chunks_same_name))


class WorkflowSafetyTests(unittest.TestCase):
    def test_insufficient_clears_stale_citations(self):
        state = {
            "question": "unknown",
            "citations": [{"title": "Rejected site", "url": "https://example.com", "type": "web"}],
            "trace": [],
        }
        result = workflow.insufficient(state)
        self.assertEqual(result["source_used"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])

    def test_search_web_skips_when_tavily_key_missing(self):
        with patch.object(workflow, "settings", Settings(tavily_api_key="")):
            result = workflow.search_web({"current_query": "teams outage", "trace": []})
        self.assertEqual(result["web_results"], "")
        self.assertEqual(result["citations"], [])
        self.assertTrue(any("skipped" in t for t in result["trace"]))

    def test_extract_text_handles_string_and_block_list(self):
        self.assertEqual(workflow._extract_text("hello"), "hello")
        self.assertEqual(
            workflow._extract_text([{"type": "text", "text": "line 1"}, "line 2"]),
            "line 1\nline 2",
        )


class AuditDbTests(unittest.TestCase):
    def test_init_db_creates_missing_parent_dir_and_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "nested" / "dir" / "audit.db"
            with patch.object(audit, "settings", Settings(audit_db_path=str(db_path))):
                audit.init_db()
                audit.write_audit("How to reset password?", "private_kb", ["Router -> KB"])
            self.assertTrue(db_path.exists())


if __name__ == "__main__":
    unittest.main()
