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

if __name__ == '__main__':
    unittest.main()
