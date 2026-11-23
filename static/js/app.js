const chat = document.getElementById('chat');
const form = document.getElementById('chatForm');
const question = document.getElementById('question');
const trace = document.getElementById('trace');
const sourceUsed = document.getElementById('sourceUsed');

function escapeHtml(s=''){return String(s).replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function safeUrl(raw=''){
  const trimmed=String(raw||'').trim();
  if(!trimmed) return '';
  try{
    const parsed=new URL(trimmed);
    return (parsed.protocol==='https:'||parsed.protocol==='http:')?parsed.href:'';
  }catch(_){return '';}
}
function formatText(s=''){return escapeHtml(s).replace(/\n/g,'<br>');}
function addMessage(role, text, source='', citations=[]){
  const wrap=document.createElement('div'); wrap.className=`message ${role}`;
  const avatarLabel=role==='user'?'You':'AI';
  const citeHtml=citations.length?`<div class="citations"><strong>Sources</strong><br>${citations.map(c=>{const href=safeUrl(c.url||''); return href?`<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.title||href)}</a>`:escapeHtml(c.title||'');}).join('<br>')}</div>`:'';
  wrap.innerHTML=`<div class="avatar">${avatarLabel}</div><div class="bubble">${formatText(text)}${source?`<div class="answer-source">Source: ${escapeHtml(source)}</div>`:''}${citeHtml}</div>`;
  chat.appendChild(wrap); chat.scrollTop=chat.scrollHeight;
}
function renderTrace(items=[]){trace.innerHTML=items.length?items.map(x=>`<div class="trace-item">${escapeHtml(x)}</div>`).join(''):'<div class="empty">No trace.</div>';}
async function askAgent(q){
  addMessage('user',q); question.value=''; renderTrace(['Running LangGraph workflow...']); sourceUsed.textContent='Running';
  const btn=form.querySelector('button'); btn.disabled=true;
  try{

// trace rendering wired
