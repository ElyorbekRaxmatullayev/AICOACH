/* Клиент AI Coach API.
 *
 * API не меняется — этот файл целиком под его контракт:
 *   POST /api/session   -> session_id + приветствие голосом
 *   WS   /ws/{id}       -> поток PCM16 16 кГц, события в ответ
 *
 * Два независимых AudioContext, и это важно:
 *   micCtx  16 000 Гц — API принимает только этот формат, а просить
 *           контекст сразу в нужной частоте дешевле, чем ресемплить.
 *           Если браузер частоту проигнорировал, ворклет ресемплит сам.
 *   outCtx  системная — воспроизведение mp3 и спектр для сферы.
 *           Играть ответ через 16 кГц-контекст значило бы терять верх.
 */

import { CoachScene } from './scene.js';

/* Адрес бэкенда.
 *
 * Порт задаётся в .env, а фронтенд — статика и прочитать .env не может.
 * Поэтому при старте опрашиваем несколько кандидатов и берём первый
 * живой. Явное ?api=http://host:port отменяет поиск — так удобно на
 * деплое и при нестандартном порте.
 */
const API_OVERRIDE = new URLSearchParams(location.search).get('api');
const API_CANDIDATES = [
  `${location.protocol}//${location.hostname}:8009`,
  `${location.protocol}//${location.hostname}:8000`,
];

let API = API_OVERRIDE || API_CANDIDATES[0];
let WS_BASE = API.replace(/^http/, 'ws');

/** Ищет живой бэкенд среди кандидатов. Возвращает его /api/health. */
async function locateApi() {
  const tried = API_OVERRIDE ? [API_OVERRIDE] : API_CANDIDATES;

  for (const base of tried) {
    try {
      const response = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(2500) });
      if (!response.ok) continue;
      API = base;
      WS_BASE = base.replace(/^http/, 'ws');
      return await response.json();
    } catch {
      // Кандидат не ответил — пробуем следующий
    }
  }
  throw new Error(`не отвечает: ${tried.join(', ')}`);
}

const $ = (id) => document.getElementById(id);

const state = {
  personas: [],
  persona: null,
  userId: localStorage.getItem('aicoach_uid') || '',
  sessionId: null,
  ws: null,
  scene: null,
  micOn: false,
  muted: false,     // глушим себя, пока говорит коуч
  speaking: false,
};

/* Ворклет живёт в Blob — не хочется тащить ещё один файл ради 20 строк.
 * Ресемплинг линейный: качества хватает, ведь дальше всё равно Whisper. */
const WORKLET_SRC = `
class PCMWorklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.target = 16000;
    this.ratio = sampleRate / this.target;   // 1.0, если контекст уже 16к
    this.frac = 0;
    this.out = [];
    this.chunk = 1600;                        // ~100 мс при 16 кГц
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;

    if (this.ratio === 1) {
      for (let i = 0; i < ch.length; i++) this.out.push(ch[i]);
    } else {
      let i = this.frac;
      while (i < ch.length) {
        const i0 = Math.floor(i);
        const i1 = Math.min(i0 + 1, ch.length - 1);
        const w = i - i0;
        this.out.push(ch[i0] * (1 - w) + ch[i1] * w);
        i += this.ratio;
      }
      this.frac = i - ch.length;
    }

    while (this.out.length >= this.chunk) {
      const slice = this.out.splice(0, this.chunk);
      const pcm = new Int16Array(this.chunk);
      for (let k = 0; k < this.chunk; k++) {
        const s = Math.max(-1, Math.min(1, slice[k]));
        pcm[k] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor('pcm-worklet', PCMWorklet);
`;

// ===========================================================================
// Инициализация
// ===========================================================================

async function init() {
  $('start').addEventListener('click', startCall);
  $('btn-end').addEventListener('click', endCall);
  $('btn-mistakes').addEventListener('click', openDrawer);
  $('drawer-close').addEventListener('click', () => $('drawer').classList.remove('open'));
  $('mic').addEventListener('click', toggleMute);

  let health;
  try {
    health = await locateApi();
    $('api-led').classList.add('ok');
    const port = new URL(API).port || '80';
    $('api-text').textContent =
      `API :${port} · ${health.llm_providers.join(', ') || 'нет ключей'}`;
    if (!health.pronunciation) $('pron-note').hidden = false;
  } catch (err) {
    $('api-led').classList.add('err');
    $('api-text').textContent = 'API недоступен';
    toast(`Бэкенд не найден (${err.message}). Запущен ли python main.py? `
        + 'Порт можно задать явно: ?api=http://127.0.0.1:ПОРТ', true);
    return;
  }

  const [personas, models] = await Promise.all([
    (await fetch(`${API}/api/personas`)).json(),
    (await fetch(`${API}/api/models`)).json(),
  ]);

  state.personas = personas;
  renderPersonas(personas);
  renderModels(models);
  $('start').disabled = models.length === 0;
  if (!models.length) toast('Не настроена ни одна LLM — заполни .env', true);
}

function renderPersonas(personas) {
  const box = $('personas');
  box.innerHTML = '';

  personas.forEach((p, i) => {
    const el = document.createElement('button');
    el.className = 'persona' + (i === 0 ? ' on' : '');
    el.style.setProperty('--pc', p.color);

    // Строгость наглядно: 5 делений вместо абстрактного числа
    const filled = Math.round((p.strictness ?? 0.5) * 5);
    const meter = Array.from({ length: 5 }, (_, k) =>
      `<i class="${k < filled ? 'fill' : ''}"></i>`).join('');

    el.innerHTML = `
      <span class="p-emoji">${p.emoji || '◆'}</span>
      <div class="p-name">${esc(p.name)}</div>
      <div class="p-tag">${esc(p.tagline)}</div>
      <div class="p-meter">${meter}<b>СТРОГОСТЬ</b></div>`;

    el.addEventListener('click', () => {
      box.querySelectorAll('.persona').forEach((n) => n.classList.remove('on'));
      el.classList.add('on');
      state.persona = p;
    });

    box.appendChild(el);
    if (i === 0) state.persona = p;
  });
}

function renderModels(models) {
  const sel = $('model');
  sel.innerHTML = '';
  if (!models.length) {
    sel.innerHTML = '<option>нет доступных моделей</option>';
    return;
  }
  for (const m of models) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    sel.appendChild(opt);
  }
}

// ===========================================================================
// Разговор
// ===========================================================================

async function startCall() {
  $('start').disabled = true;
  $('start').querySelector('.btn-label').textContent = 'подключаюсь…';

  // Контекст создаём СИНХРОННО, пока мы внутри обработчика клика: после
  // первого await жест пользователя теряется, и Safari отказывает в звуке.
  initOutput();

  let data;
  try {
    const response = await fetch(`${API}/api/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: state.userId,
        persona: state.persona.slug,
        model: $('model').value,
        level: $('level').value,
        goal: $('goal').value,
        greet: true,
      }),
    });
    if (!response.ok) throw new Error(await readError(response));
    data = await response.json();
  } catch (err) {
    toast(explain(err.message), true);
    $('start').disabled = false;
    $('start').querySelector('.btn-label').textContent = 'Начать разговор';
    return;
  }

  state.sessionId = data.session_id;
  state.userId = data.user_id;
  localStorage.setItem('aicoach_uid', data.user_id);

  $('hud-emoji').textContent = state.persona.emoji || '◆';
  $('hud-name').textContent = state.persona.name;
  $('setup').classList.remove('active');
  $('call').classList.add('active');

  state.scene = new CoachScene($('scene'));
  state.scene.setPersonaColor(state.persona.color);
  state.scene.setMode('idle');
  state.scene.setAnalyser(out.analyser);
  state.scene.start();

  openSocket();

  if (data.greeting_audio) await playReply(data.greeting_audio);
  await startMic();
}

function endCall() {
  if (state.ws) { state.ws.close(); state.ws = null; }
  if (state.sessionId) {
    fetch(`${API}/api/session/${state.sessionId}/end`, { method: 'POST' })
      .catch(() => {});
  }
  stopMic();
  if (state.scene) { state.scene.dispose(); state.scene = null; }
  if (out.ctx) { out.ctx.close(); out.ctx = null; }

  $('call').classList.remove('active');
  $('setup').classList.add('active');
  $('drawer').classList.remove('open');
  $('readout').classList.remove('show');
  $('start').disabled = false;
  $('start').querySelector('.btn-label').textContent = 'Начать разговор';
}

function openSocket() {
  const ws = new WebSocket(`${WS_BASE}/ws/${state.sessionId}`);
  state.ws = ws;

  ws.onopen = () => setState('live', 'на связи');

  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    switch (msg.type) {
      case 'ready':
        break;
      case 'speech_started':
        if (!state.speaking) { setState('live', 'слушаю'); scene('listening'); }
        break;
      case 'speech_ended':
        setState('think', 'обрабатываю');
        scene('thinking');
        break;
      case 'processing':
        setState('think', msg.stage === 'transcribing' ? 'разбираю речь' : 'формулирую');
        scene('thinking');
        break;
      case 'pronunciation':
        showPronunciation(msg);
        break;
      case 'corrections':
        showCorrections(msg.items);
        break;
      case 'reply':
        playReply(msg.audio);
        break;
      case 'error':
        toast(msg.message, true);
        setState('live', 'на связи');
        scene('idle');
        break;
    }
  };

  ws.onclose = () => { setState('', 'соединение закрыто'); scene('idle'); };
  ws.onerror = () => toast('Ошибка соединения', true);
}

// ===========================================================================
// Микрофон -> PCM16 -> WebSocket
// ===========================================================================

const mic = { ctx: null, stream: null, node: null, source: null };

async function startMic() {
  try {
    mic.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
  } catch {
    toast('Нет доступа к микрофону', true);
    return;
  }

  // Просим сразу 16 кГц: если браузер согласится, ресемплинг не нужен
  mic.ctx = new AudioContext({ sampleRate: 16000 });
  await mic.ctx.audioWorklet.addModule(
    URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'application/javascript' }))
  );

  mic.source = mic.ctx.createMediaStreamSource(mic.stream);
  mic.node = new AudioWorkletNode(mic.ctx, 'pcm-worklet');

  mic.node.port.onmessage = ({ data }) => {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    if (state.muted || state.speaking) return;   // не даём коучу услышать себя
    state.ws.send(JSON.stringify({ type: 'audio', data: toBase64(data) }));
  };

  mic.source.connect(mic.node);
  // Ворклет не подключаем к destination — иначе слышно собственное эхо

  state.micOn = true;
  $('mic').disabled = false;
  $('mic').classList.add('live');
  $('hint').textContent = 'Микрофон открыт — просто говори';
}

function stopMic() {
  if (mic.node) { mic.node.port.onmessage = null; mic.node.disconnect(); mic.node = null; }
  if (mic.source) { mic.source.disconnect(); mic.source = null; }
  if (mic.stream) { mic.stream.getTracks().forEach((t) => t.stop()); mic.stream = null; }
  if (mic.ctx) { mic.ctx.close(); mic.ctx = null; }
  state.micOn = false;
  $('mic').classList.remove('live');
}

function toggleMute() {
  if (!state.micOn) return;
  state.muted = !state.muted;
  $('mic').classList.toggle('muted', state.muted);
  $('mic').classList.toggle('live', !state.muted);
  $('hint').textContent = state.muted
    ? 'Микрофон выключен — нажми, чтобы продолжить'
    : 'Микрофон открыт — просто говори';
  if (state.muted && state.ws?.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: 'cancel' }));
  }
}

// ===========================================================================
// Воспроизведение ответа + спектр для сферы
// ===========================================================================

const out = { ctx: null, analyser: null, gain: null };

function initOutput() {
  if (out.ctx) return;
  out.ctx = new AudioContext();
  out.analyser = out.ctx.createAnalyser();
  out.analyser.fftSize = 1024;
  out.analyser.smoothingTimeConstant = 0.72;
  out.gain = out.ctx.createGain();
  // gain -> analyser -> динамики: спектр снимается ровно с того, что слышно
  out.gain.connect(out.analyser);
  out.analyser.connect(out.ctx.destination);
}

function playReply(base64) {
  return new Promise((resolve) => {
    if (!base64) { resolve(); return; }
    if (out.ctx.state === 'suspended') out.ctx.resume();

    const url = URL.createObjectURL(b64ToBlob(base64, 'audio/mpeg'));
    const el = new Audio(url);
    el.crossOrigin = 'anonymous';

    let node;
    try {
      node = out.ctx.createMediaElementSource(el);
      node.connect(out.gain);
    } catch {
      el.play().catch(() => {});   // звук важнее картинки
      resolve();
      return;
    }

    state.speaking = true;
    setState('speak', 'говорит');
    scene('speaking');
    $('hint').textContent = 'Коуч отвечает…';

    const finish = () => {
      URL.revokeObjectURL(url);
      try { node.disconnect(); } catch { /* уже отключён */ }
      state.speaking = false;
      scene('idle');
      setState('live', 'на связи');
      $('hint').textContent = state.muted
        ? 'Микрофон выключен — нажми, чтобы продолжить'
        : 'Микрофон открыт — просто говори';
      resolve();
    };

    el.onended = finish;
    el.onerror = finish;
    el.play().catch(finish);
  });
}

// ===========================================================================
// HUD
// ===========================================================================

function scene(mode) {
  state.scene?.setMode(mode);
}

function setState(cls, text) {
  $('state-dot').className = cls;
  $('state-text').textContent = text;
}

function showPronunciation(p) {
  const value = Math.round(p.overall ?? 0);
  $('score-value').textContent = value;

  // Дуга: 327 — длина окружности r=52, отсюда dashoffset
  const arc = $('arc-fg');
  arc.style.strokeDashoffset = String(327 - (327 * Math.min(value, 100)) / 100);
  arc.style.stroke =
    value >= 80 ? 'var(--good)' : value >= 60 ? 'var(--warn)' : 'var(--bad)';

  const rows = [];
  const weak = Object.keys(p.weak_sounds || {});
  if (weak.length) {
    rows.push(`<div class="r-row">
      <span class="r-cap">проседают звуки</span>
      ${weak.slice(0, 6).map((s) => `<span class="ph">/${esc(s)}/</span>`).join('')}
    </div>`);
  }

  const hard = (p.words || []).filter((w) => w.accuracy < 70).slice(0, 4);
  if (hard.length) {
    rows.push(`<div class="r-row">
      <span class="r-cap">сложные слова</span>
      ${hard.map((w) => `${esc(w.word)} <b>${Math.round(w.accuracy)}</b>`).join(' · ')}
    </div>`);
  }

  $('readout-rows').innerHTML = rows.join('');
  reveal();
}

function showCorrections(items) {
  if (!items?.length) return;
  const html = items.slice(0, 3).map((c) => `
    <div class="r-row bad">
      <span class="r-cap">${esc(c.rule || c.type || 'ошибка')}</span>
      <span class="from">${esc(c.original)}</span> →
      <span class="to">${esc(c.corrected)}</span>
    </div>`).join('');
  $('readout-rows').insertAdjacentHTML('beforeend', html);
  reveal();
}

let revealTimer = null;
function reveal() {
  $('readout').classList.add('show');
  clearTimeout(revealTimer);
  revealTimer = setTimeout(() => $('readout').classList.remove('show'), 14000);
}

async function openDrawer() {
  const drawer = $('drawer');
  drawer.classList.add('open');
  const body = $('drawer-body');
  body.innerHTML = '<p class="d-empty">Загружаю…</p>';

  let data;
  try {
    data = await (await fetch(`${API}/api/stats/${encodeURIComponent(state.userId)}`)).json();
  } catch {
    body.innerHTML = '<p class="d-empty">Не удалось загрузить</p>';
    return;
  }

  if (!data.top?.length) {
    body.innerHTML = `<p class="d-empty">Пока ничего не накопилось.<br>
      Поговори подольше — ошибки начнут собираться здесь сами.</p>`;
    return;
  }

  const labels = {
    pronunciation_phoneme: 'произношение · звук',
    pronunciation_word: 'произношение · слово',
    grammar: 'грамматика',
    vocabulary: 'лексика',
    collocation: 'сочетаемость',
    fluency: 'беглость',
  };

  body.innerHTML = `
    <div class="d-stats">
      <div class="d-stat"><b>${data.active}</b><em>активных</em></div>
      <div class="d-stat"><b>${data.resolved}</b><em>закрыто</em></div>
    </div>
    ${data.top.map((m) => `
      <div class="d-item">
        <div class="d-top">
          <span class="d-key">${esc(m.key)}</span>
          <span class="d-count">${m.occurrences}×</span>
        </div>
        <div class="d-kind">${esc(labels[m.kind] || m.kind)}</div>
        ${m.correction ? `<div class="d-fix">→ ${esc(m.correction)}</div>` : ''}
        ${m.explanation ? `<div class="d-why">${esc(m.explanation)}</div>` : ''}
      </div>`).join('')}`;
}

// ===========================================================================
// Утилиты
// ===========================================================================

let toastTimer = null;
function toast(text, isError = false) {
  const el = $('toast');
  el.textContent = text;
  el.className = 'toast show' + (isError ? ' err' : '');
  clearTimeout(toastTimer);
  // Ошибку держим дольше: её надо успеть прочитать
  toastTimer = setTimeout(() => el.classList.remove('show'), isError ? 11000 : 4200);
}

/** Достаёт человекочитаемую причину из ответа FastAPI. */
async function readError(response) {
  const raw = await response.text();
  try {
    const data = JSON.parse(raw);
    return data.detail ? String(data.detail) : raw;
  } catch {
    return raw || `HTTP ${response.status}`;
  }
}

/** Переводит частые провалы провайдеров в понятный совет. */
function explain(message) {
  const m = String(message);
  if (/401|invalid_api_key|Incorrect API key/i.test(m)) {
    return 'Ключ OpenAI отклонён (401). Проверь OPENAI_API_KEY — переменная '
         + 'окружения Windows перебивает .env, если задана.';
  }
  if (/429|rate.?limit|quota/i.test(m)) {
    return 'Лимит или квота OpenAI исчерпаны (429). Проверь баланс аккаунта.';
  }
  if (/Failed to fetch|NetworkError/i.test(m)) {
    return `Бэкенд не отвечает на ${API}. Запущен ли python main.py?`;
  }
  return 'Не удалось начать разговор: ' + m.slice(0, 300);
}

function esc(str) {
  const d = document.createElement('div');
  d.textContent = str == null ? '' : String(str);
  return d.innerHTML;
}

/* btoa не принимает большие массивы через apply — режем на куски */
function toBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const CHUNK = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

function b64ToBlob(base64, type) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type });
}

init();
