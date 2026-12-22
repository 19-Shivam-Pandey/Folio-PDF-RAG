'use strict';
const $ = id => document.getElementById(id);
const samples = ['travel.pdf', 'expenses.pdf', 'equipment.pdf'];
const suggestions = [
  [['travel.pdf'], 'What is the hotel reimbursement limit?'],
  [['expenses.pdf'], 'When are travel expense claims due?'],
  [['equipment.pdf'], 'What is the standard laptop loan period?'],
  [['travel.pdf', 'expenses.pdf'], 'What is the hotel reimbursement limit and when must I submit travel expense claims?']
];
const media = matchMedia('(max-width: 800px)');
let documents = [];
let busy = false;
const MEMORY_KEY = 'folio.memory.v1';
const ACTIVE_KEY = 'folio.active.v1';
let memoryId = null;
let conversation = null;
let recent = [];
try {
  memoryId = localStorage.getItem(MEMORY_KEY);
  if (!/^[a-f0-9]{32}$/.test(memoryId || '')) {
    memoryId = crypto.randomUUID().replaceAll('-', '');
    localStorage.setItem(MEMORY_KEY, memoryId);
  }
} catch {
  memoryId = null;
  $('memory-note').textContent = 'Browser storage is unavailable. Memory lasts for this chat only.';
  $('forget').hidden = true;
}

function rememberView() {
  if (!memoryId) return;
  try {
    localStorage.setItem(ACTIVE_KEY, JSON.stringify({conversation, filters:searchFilters()}));
  } catch { /* The current tab can still use the server's history. */ }
}

let noticeTimer;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}
function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'ico');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(ns, 'use');
  use.setAttribute('href', '#' + name);
  svg.append(use);
  return svg;
}
function button(className, label, action) {
  const btn = el('button', className, label);
  btn.type = 'button';
  btn.addEventListener('click', action);
  return btn;
}
async function request(url, options) {
  const response = await fetch(url, {cache:'no-store', ...options});
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || 'Request failed (' + response.status + ').');
  }
  return response;
}
function notify(text, kind = '') {
  clearTimeout(noticeTimer);
  $('notice-text').textContent = text;
  $('notice').className = kind;
  $('notice').hidden = !text;
  $('dismiss').hidden = kind === 'pending';
  if (!kind) noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 4000);
}
$('dismiss').onclick = () => notify('');

function lock(state) {
  busy = state;
  for (const control of document.querySelectorAll('.pick,.remove,.sample,.prompt,#reset,#retry,#forget,#recent button,.filters input,.filters select,#filter-clear')) {
    control.disabled = state;
  }
  $('submit').disabled = state || !$('question').value.trim() || !documents.length;
  $('question').disabled = !documents.length;
}
function drawer(show) {
  const wasOpen = !$('shade').hidden;
  $('library').classList.toggle('visible', show);
  $('shade').hidden = !show;
  $('open-library').setAttribute('aria-expanded', String(show));
  document.querySelector('main').inert = show;
  document.querySelector('header').inert = show;
  if (show) $('hide-library').focus();
  else if (wasOpen && media.matches) $('open-library').focus();
}
$('open-library').onclick = () => drawer(true);
$('hide-library').onclick = $('shade').onclick = () => drawer(false);
function modeLabel(provider) {
  if (provider === 'offline') return media.matches ? 'Offline' : 'Offline · Extractive';
  return ({local:'Local Qwen',nvidia:'NVIDIA',groq:'Groq',compatible:'Custom API'})[provider] || 'Connected';
}
media.addEventListener('change', () => {
  drawer(false);
  if ($('status').classList.contains('ok')) {
    $('status').textContent = modeLabel($('status').dataset.provider);
  }
});
document.addEventListener('keydown', e => {
  if ($('modal').open || $('shade').hidden) return;
  if (e.key === 'Escape') drawer(false);
  if (e.key !== 'Tab') return;
  const controls = [...$('library').querySelectorAll('button:enabled')]
    .filter(btn => btn.getClientRects().length);
  if (!controls.length) return;
  const index = controls.indexOf(document.activeElement);
  if (index < 0 || (e.shiftKey ? index === 0 : index === controls.length - 1)) {
    e.preventDefault();
    controls[e.shiftKey ? controls.length - 1 : 0].focus();
  }
});

function render() {
  const count = documents.length;
  const select = $('filter-doc');
  const current = select.value;
  select.replaceChildren(new Option('All documents', ''));
  for (const doc of documents) {
    select.add(new Option(doc.filename + ' / ' + doc.document_id.slice(0, 7), doc.document_id));
  }
  if (current && !documents.some(doc => doc.document_id === current)) {
    select.add(new Option('Removed document', current));
  }
  select.value = current;
  updateScope();
  const names = new Set(documents.map(d => d.filename));
  $('count').textContent = count;
  $('doc-list').replaceChildren();
  if (!count) $('doc-list').append(el('p','empty','No documents yet'));
  for (const doc of documents) {
    const row = el('div','doc');
    const open = button('open-doc', '', () => preview(doc.document_id,doc.filename));
    open.title = 'View text from ' + doc.filename;
    const info = el('span');
    info.append(el('b','',doc.filename), el('small','',doc.pages + (doc.pages === 1 ? ' page' : ' pages')));
    open.append(icon('file'),info);
    const remove = button('icon-btn remove','',() => confirmDelete(doc));
    remove.setAttribute('aria-label','Delete ' + doc.filename);
    remove.append(icon('trash'));
    row.append(open,remove);
    $('doc-list').append(row);
  }

  $('actions').hidden = Boolean(count);
  $('sample-side').hidden = !count || samples.every(f => names.has(f));
  $('intro').textContent = count ? 'Ask a question to find answers with page references from your library.' :
    'Upload a document or image to ask questions and see the pages that support each answer.';
  $('prompts').replaceChildren();
  for (const [required, question] of suggestions) {
    if (!required.every(f => names.has(f))) continue;
    const btn = button('outline prompt', question, () => ask(question));
    btn.append(icon('arrow'));
    $('prompts').append(btn);
  }
  lock(busy);
}
async function sync() {
  try {
    documents = await (await request('/documents')).json();
    $('retry').hidden = true;
    render();
  } catch (err) {
    $('retry').hidden = false;
    throw err;
  }
}
async function start() {
  lock(true);
  notify('');
  try {
    const {provider} = await (await request('/health')).json();
    const local = ['local','offline'].includes(provider);
    $('status').dataset.provider = provider;
    $('status').textContent = modeLabel(provider);
    $('status').className = 'ok';
    $('privacy-text').textContent = local ? 'The app processes files and questions locally.' :
      'Questions and excerpts are sent to the configured AI provider.';
    await sync();
    if (memoryId) {
      let view;
      try { view = JSON.parse(localStorage.getItem(ACTIVE_KEY)); } catch { /* First visit. */ }
      const filters = view?.filters || {};
      $('filter-doc').value = filters.document_id || '';
      $('filter-start').value = filters.page_from || '';
      $('filter-end').value = filters.page_to || '';
      $('filter-section').value = filters.section_heading || '';
      updateScope();
      await refreshHistory(view?.conversation || null);
    }
  } catch (err) {
    $('status').className = '';
    $('status').textContent = 'Unavailable';
    $('retry').hidden = false;
    notify('Unable to open the library. ' + err.message, 'error');
  } finally { lock(false); }
}
$('retry').onclick = start;

function dialog(title, node) {
  $('modal-title').textContent = title;
  $('content').replaceChildren(node);
  $('modal').showModal();
  $('content').scrollTop = 0;
}
$('close-modal').onclick = () => $('modal').close();
async function preview(id, name, chunk) {
  const loading = el('p','thinking','Opening indexed text…');
  dialog(name,loading);
  try {
    const data = await (await request('/documents/' + encodeURIComponent(id) + '/chunks')).json();
    if (!loading.isConnected) return;
    const view = document.createDocumentFragment();
    let target;
    for (const entry of data.items) {
      const block = el('section','chunk');
      block.append(el('h3','chunk-label','Page ' + entry.page + ' · Chunk ' + entry.chunk_id),el('p','',entry.text));
      if (entry.ocr) block.prepend(el('p','',entry.ocr.preview_only ?
        'OCR / Preview only. Readings are uncertain.' :
        'OCR / Two readings agree. Verify against the original.'));
      if (entry.chunk_id === chunk) {
        block.classList.add('highlight');
        target = block;
      }
      view.append(block);
    }
    if (!data.items.length || (chunk != null && !target)) throw new Error('The selected passage is unavailable.');
    $('content').replaceChildren(view);
    target?.scrollIntoView({block:'center'});
  } catch (err) {
    loading.className = '';
    loading.textContent = err.message;
  }
}
function confirmDelete(doc) {
  if (busy) return;
  const wrap = el('div');
  const buttons = el('div','dialog-actions');
  buttons.append(button('outline','Cancel',() => $('modal').close()), button('danger','Delete file',async () => {
    $('modal').close();
    lock(true);
    try {
      await request('/documents/' + encodeURIComponent(doc.document_id), {method:'DELETE'});
      documents = documents.filter(d => d.document_id !== doc.document_id);
      render();
      recent = [];
      reset();
      notify('Document removed and saved chats cleared.');
    } catch (err) {
      notify(err.message,'error');
    } finally { lock(false); }
  }));
  wrap.append(el('p','', 'Remove ' + doc.filename + ' and all its indexed text? This clears all saved chats in this library.'), buttons);
  dialog('Delete document?',wrap);
}
async function upload(files, sample = false) {
  if (!files.length || busy) return;
  lock(true);
  drawer(false);
  const errors = [];
  let added = 0;
  for (const [index,item] of files.entries()) {
    const name = sample ? item : item.name;
    notify('Indexing ' + (index + 1) + ' of ' + files.length + ' · ' + name + '…','pending');
    try {
      const file = sample ? await (await request('/samples/' + name)).blob() : item;
      if (!/\.(pdf|txt|png|jpe?g)$/i.test(name)) throw new Error('Choose a PDF, TXT, PNG or JPEG file.');
      const body = new FormData();
      body.append('file',file,name);
      const record = await (await request('/documents',{method:'POST',body})).json();
      documents.push(record);
      added++;
      render();
    } catch (err) { errors.push(name + ' — ' + err.message); }
  }
  lock(false);
  const summary = added ? added + (added === 1 ? ' file indexed.' : ' files indexed.') : '';
  notify([summary,...errors].join(' '),errors.length ? 'error' : '');
  if (added) $('question').focus();
}
for (const btn of document.querySelectorAll('.pick')) btn.onclick = () => $('picker').click();
for (const btn of document.querySelectorAll('.sample')) btn.onclick = () =>
  upload(samples.filter(name => !documents.some(doc => doc.filename === name)),true);
$('picker').onchange = e => {
  const files = Array.from(e.target.files);
  e.target.value = '';
  upload(files);
};
document.ondragover = e => e.preventDefault();
document.ondrop = e => e.preventDefault();
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  upload(Array.from(e.dataTransfer.files));
};

function reset() {
  conversation = null;
  rememberView();
  renderHistory();
  $('chat').replaceChildren();
  $('chat').hidden = true;
  $('welcome').hidden = false;
  $('question').value = '';
  $('question').style.height = '';
  lock(busy);
  if (!busy && documents.length) $('question').focus();
}
$('reset').onclick = () => {
  reset();
  if (recent.length) notify('New chat. Earlier topics are available with these filters.');
};
function bottom() { $('scroll').scrollTop = $('scroll').scrollHeight; }
function searchFilters() {
  const filters = {};
  if ($('filter-doc').value) filters.document_id = $('filter-doc').value;
  if ($('filter-start').value) filters.page_from = Number($('filter-start').value);
  if ($('filter-end').value) filters.page_to = Number($('filter-end').value);
  if ($('filter-section').value.trim()) filters.section_heading = $('filter-section').value.trim();
  return filters;
}
function updateScope() {
  const count = documents.length;
  const filtered = Object.keys(searchFilters()).length > 0;
  $('scope').textContent = filtered ? 'Filters active' :
    count ? 'Searching ' + count + (count === 1 ? ' document' : ' documents') : 'No documents indexed';
}
$('filter-panel').oninput = updateScope;
$('filter-panel').onchange = () => refreshHistory(conversation);
$('filter-clear').onclick = () => {
  for (const field of document.querySelectorAll('.filters input,.filters select')) field.value = '';
  updateScope();
  refreshHistory(conversation);
};

function memoryRequest(action, data = {}) {
  return request('/memory/' + action, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({memory_id:memoryId, ...data})
  });
}

function renderHistory() {
  const threads = new Map();
  for (const turn of recent) {
    const id = turn.conversation_id;
    const label = threads.get(id) || turn.question;
    threads.delete(id);
    threads.set(id, label);
  }
  $('recent').replaceChildren();
  for (const [id, label] of [...threads].reverse()) {
    const item = button('', label, () => {
      drawer(false);
      showChat(id);
    });
    item.title = label;
    item.setAttribute('aria-current', String(id === conversation));
    $('recent').append(item);
  }
}

function showChat(id) {
  const turns = recent.filter(turn => turn.conversation_id === id);
  conversation = turns.length ? id : null;
  $('chat').replaceChildren();
  $('welcome').hidden = !!conversation;
  $('chat').hidden = !conversation;
  for (const turn of turns) {
    const {answer, body} = appendQuestion(turn.question);
    displayAnswer(answer, body, turn, turn.mode, false, turn.ocr);
  }
  renderHistory();
  rememberView();
  bottom();
}

async function refreshHistory(id) {
  if (!memoryId) return;
  const filters = searchFilters();
  if (!document.querySelector('.filters input:invalid')) {
    lock(true);
    try {
      recent = await (await memoryRequest('history', {filters})).json();
      showChat(id);
    } catch (err) {
      recent = [];
      showChat(null);
      notify('Could not restore chats. ' + err.message, 'error');
    } finally { lock(false); }
  }
}

$('forget').onclick = () => {
  const wrap = el('div');
  const buttons = el('div','dialog-actions');
  buttons.append(button('outline','Cancel',() => $('modal').close()), button('danger','Clear memory',async () => {
    $('modal').close();
    lock(true);
    try {
      await memoryRequest('clear');
      recent = [];
      reset();
      localStorage.setItem('folio.cleared', String(Date.now()));
      notify('Saved chats cleared. Your documents are unchanged.');
    } catch (err) { notify(err.message,'error'); }
    finally { lock(false); }
  }));
  wrap.append(el('p','', 'Delete all saved chats for this browser in this library, across all search filters?'),buttons);
  dialog('Clear conversation memory?', wrap);
};
window.addEventListener('storage', event => {
  if (event.key === 'folio.cleared') {
    recent = [];
    reset();
  }
});

function appendQuestion(question) {
  $('welcome').hidden = true;
  const log = $('chat');
  log.hidden = false;
  const input = el('article','question');
  input.append(el('p','',question));
  const answer = el('article','answer');
  const body = el('p','thinking','Finding evidence…');
  answer.append(el('div','speaker','Folio'),body);
  log.append(input,answer);
  return {answer, body};
}

function displayAnswer(answer, body, result, mode, cached, ocr) {
  const labels = {'local-qwen':'Qwen verified', 'extractive-fallback':'Extractive fallback',
    'provider-error-fallback':'Model unavailable / extractive fallback',
    'semantic-extractive':'Semantic match', 'extractive':'Extractive', 'unknown':'Insufficient evidence',
    'section':'PDF section', 'help':'Help', 'memory':'Chat memory', 'clarify':'Clarification'};
  if (mode) answer.querySelector('.speaker').textContent = 'Folio / ' + (labels[mode] || mode);
  if (cached) {
    answer.querySelector('.speaker').textContent += ' / cached';
  }
  if (ocr) {
    answer.querySelector('.speaker').textContent += ' / OCR';
    answer.append(el('small','','Check scanned text against the original image.'));
  }
  body.className = '';
  body.textContent = result.answer;
  const sources = el('div','source-row');
  for (const ref of result.sources) {
    const samePage = result.sources.filter(s => s.document_id === ref.document_id && s.page === ref.page);
    const suffix = samePage.length > 1 ? ' \u00b7 chunk ' + ref.chunk_id : '';
    const btn = button('outline',ref.document + ' · p. ' + ref.page + suffix,
      () => preview(ref.document_id,ref.document,ref.chunk_id));
    btn.prepend(icon('file'));
    btn.title = 'View indexed passage ' + ref.chunk_id;
    sources.append(btn);
  }
  if (result.sources.length) answer.append(sources);
}

async function ask(question) {
  for (const field of document.querySelectorAll('.filters input')) if (!field.reportValidity()) return;
  if (busy || !question || !documents.length) return;
  lock(true);
  notify('');
  const {answer, body} = appendQuestion(question);
  bottom();
  $('question').value = '';
  $('question').style.height = '';
  try {
    const response = await request('/chat',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question, conversation_id:conversation, memory_id:memoryId, filters:searchFilters()})
    });
    const result = await response.json();
    const mode = response.headers.get('X-Answer-Mode');
    const ocr = response.headers.get('X-Source-Text') === 'ocr';
    displayAnswer(answer, body, result, mode, response.headers.get('X-Cache')?.endsWith('-hit'), ocr);
    conversation = result.conversation_id;
    if (memoryId) {
      recent = [...recent, {...result, question, mode, ocr}].slice(-40);
      renderHistory();
      rememberView();
    }
  } catch (err) {
    body.className = '';
    body.textContent = 'Could not answer. ' + err.message;
    if (!$('question').value) $('question').value = question;
  } finally {
    lock(false);
    bottom();
    if (!media.matches && !$('modal').open) $('question').focus();
  }
}
$('composer').onsubmit = e => {
  e.preventDefault();
  ask($('question').value.trim());
};
$('question').oninput = e => {
  e.target.style.height = 'auto';
  e.target.style.height = e.target.scrollHeight + 'px';
  lock(busy);
};
$('question').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $('composer').requestSubmit();
  }
};
start();