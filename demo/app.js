const $ = (id) => document.getElementById(id);
const NAMES = {
  NORM: 'Normal', MI: 'Heart attack, now or in the past', STTC: 'ST or T wave change',
  CD: 'Signal travels slowly or takes a detour', HYP: 'Thickened heart muscle',
};
const LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'];
const N = 1000, RATE = 100;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const canvas = $('ecg'), ctx = canvas.getContext('2d');

let data, signals, session, at = 0, hidden = new Set(), started = 0, scores = null, revealed = false;
const tally = { you: 0, model: 0, seen: 0 };

/* ---------- the model ---------- */
function loadModel() {
  ort.env.wasm.numThreads = 1; // more threads need special server headers
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  return ort.InferenceSession.create('model.onnx', { executionProviders: ['wasm'] });
}
async function predict() {
  const x = new Float32Array(12 * N);
  for (let lead = 0; lead < 12; lead++) {
    if (hidden.has(lead)) continue; // zero is the average of the training data
    for (let t = 0; t < N; t++) x[lead * N + t] = (trace(lead)[t] / 1000 - data.mean[lead]) / data.std[lead];
  }
  const net = await session;
  const out = await net.run({ ecg: new ort.Tensor('float32', x, [1, 12, N]) });
  return [...out.logits.data].map((v) => 1 / (1 + Math.exp(-v)));
}
const trace = (lead) => signals.subarray((at * 12 + lead) * N, (at * 12 + lead + 1) * N);

/* ---------- the paper ---------- */
// The usual hospital layout: each view gets 2.5 of the 10 seconds, and lead II runs along the bottom.
const ORDER = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
function layout() {
  const w = canvas.clientWidth, wide = w > 640, cols = wide ? 4 : 2, rows = wide ? 3 : 6, rowH = wide ? 118 : 84;
  const cells = ORDER.flatMap((leads, c) => leads.map((lead, r) => ({
    lead, from: c * 250, to: (c + 1) * 250, x: (c % cols) * w / cols, y: (Math.floor(c / cols) * 3 + r) * rowH, w: w / cols, h: rowH,
  })));
  cells.push({ lead: 1, from: 0, to: N, x: 0, y: rows * rowH, w, h: rowH, strip: true });
  return { w, h: (rows + 1) * rowH, cells, second: w / cols / 2.5, mv: rowH / 3.6 };
}
let L;
function resize() {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  canvas.style.height = '';
  L = layout();
  canvas.style.height = L.h + 'px';
  canvas.width = Math.round(L.w * ratio); canvas.height = Math.round(L.h * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  draw(performance.now());
}
function draw(now) {
  if (!L || !signals) return;
  const seconds = still ? 1e9 : (now - started) / 1000;
  ctx.fillStyle = '#fff5f1'; ctx.fillRect(0, 0, L.w, L.h);
  for (const [step, colour] of [[L.second / 5, '#fbdcd3'], [L.second, '#f0b3a5']]) { // a line each 0.2 s and each second
    ctx.strokeStyle = colour; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = 0; x <= L.w; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, L.h); }
    for (let y = 0; y <= L.h; y += step) { ctx.moveTo(0, y); ctx.lineTo(L.w, y); }
    ctx.stroke();
  }
  ctx.lineJoin = 'round'; ctx.font = '700 15px system-ui, sans-serif';
  for (const c of L.cells) {
    const values = trace(c.lead), mid = c.y + c.h * 0.58, n = c.to - c.from, off = hidden.has(c.lead);
    const px = (i) => c.x + (i / n) * c.w, py = (i) => mid - (values[c.from + i] / 1000) * L.mv;
    const shown = c.strip ? Math.min(n, seconds * 400) : Math.min(n, seconds * 100);
    const label = LEADS[c.lead] + (off ? ' hidden' : '');
    ctx.fillStyle = '#7a2413'; ctx.fillText(label, c.x + 8, c.y + 19);
    // Tall beats may cross into the row above, as they do on real ECG paper.
    ctx.save(); ctx.beginPath(); ctx.rect(c.x, 0, c.w, L.h); ctx.clip();
    ctx.strokeStyle = '#14211f'; ctx.globalAlpha = off ? .12 : 1; ctx.lineWidth = 1.7; ctx.beginPath();
    for (let i = 0; i < shown; i++) i ? ctx.lineTo(px(i), py(i)) : ctx.moveTo(px(i), py(i));
    ctx.stroke(); ctx.globalAlpha = 1;
    if (c.strip && !still && !off && seconds > 2.5) { // a dot follows the beat in real time
      const i = Math.floor(((seconds - 2.5) * RATE) % n);
      ctx.fillStyle = '#c2371d'; ctx.beginPath(); ctx.arc(px(i), py(i), 6, 0, 7); ctx.fill();
    }
    ctx.restore();
  }
}
function loop(now) {
  if (!document.hidden && canvas.getBoundingClientRect().bottom > 0) draw(now);
  requestAnimationFrame(loop);
}

/* ---------- the game ---------- */
const best = (s) => s.indexOf(Math.max(...s));
const list = (labels) => labels.map((l) => NAMES[l].toLowerCase()).join(' and ');

function showBars() {
  const truth = data.ecgs[at].labels;
  $('bars').replaceChildren(...data.classes.map((c, i) => {
    const row = document.createElement('div'); row.className = 'bar' + (truth.includes(c) ? ' true' : '');
    const name = document.createElement('span'); name.textContent = NAMES[c];
    const value = document.createElement('b'); value.textContent = Math.round(scores[i] * 100) + ' / 100';
    const bar = document.createElement('i'); bar.style.setProperty('--v', scores[i]);
    row.append(name, value, bar); return row;
  }));
}
function updateBars() {
  [...$('bars').children].forEach((row, i) => {
    row.querySelector('b').textContent = Math.round(scores[i] * 100) + ' / 100';
    row.querySelector('i').style.setProperty('--v', scores[i]);
  });
}
async function answer(choice) {
  if (revealed) return;
  revealed = true;
  for (const b of $('choices').children) b.disabled = true;
  $('problem').textContent = '';
  try {
    scores = await predict();
  } catch (e) {
    $('problem').textContent = 'The model could not load. Check your connection, then choose again.';
    session = loadModel(); session.catch(() => {});
    revealed = false;
    for (const b of $('choices').children) b.disabled = false;
    return;
  }
  const truth = data.ecgs[at].labels, model = data.classes[best(scores)];
  const you = truth.includes(choice), it = truth.includes(model);
  tally.seen++; tally.you += you; tally.model += it;
  $('verdict').textContent = `${you ? 'You are right' : 'Not this time'}: ${list(truth)}. The model ${it ? 'got it' : `was wrong and said ${list([model])}`}.`;
  $('score').textContent = `You ${tally.you}, model ${tally.model}, out of ${tally.seen}.`;
  $('covered').textContent = '';
  showBars();
  $('guess').hidden = true; $('result').hidden = false;
  $('verdict').focus({ preventScroll: true });
  $('next').textContent = tally.seen === data.ecgs.length ? 'Start again' : 'Next heartbeat';
}
async function toggle(lead, button) {
  hidden.has(lead) ? hidden.delete(lead) : hidden.add(lead);
  button.setAttribute('aria-pressed', hidden.has(lead));
  const asked = at, now = await predict();
  if (asked !== at) return;
  scores = now; updateBars();
  $('covered').textContent = hidden.size ? `${hidden.size} hidden. Top answer now: ${list([data.classes[best(scores)]])}.` : '';
}
function show() {
  hidden = new Set(); scores = null; revealed = false; started = performance.now();
  for (const b of $('choices').children) b.disabled = false;
  for (const b of $('leads').children) b.setAttribute('aria-pressed', 'false');
  $('guess').hidden = false; $('result').hidden = true;
  draw(started);
}
$('next').addEventListener('click', () => {
  at = (at + 1) % data.ecgs.length;
  if (tally.seen === data.ecgs.length) { tally.you = tally.model = tally.seen = 0; $('score').textContent = 'A fresh start.'; }
  show(); scrollTo({ top: 0, behavior: still ? 'auto' : 'smooth' });
});

async function start() {
  try {
    const [info, bytes] = await Promise.all([fetch('ecgs.json').then((r) => r.json()), fetch('ecgs.bin').then((r) => r.arrayBuffer())]);
    data = info; signals = new Int16Array(bytes);
  } catch (e) { $('problem').textContent = 'The ECGs could not load. Check your connection and reload the page.'; return; }
  session = loadModel(); session.catch(() => {});
  for (const c of data.classes) {
    const b = document.createElement('button'); b.textContent = NAMES[c]; b.addEventListener('click', () => answer(c)); $('choices').append(b);
  }
  LEADS.forEach((name, i) => {
    const b = document.createElement('button'); b.textContent = name; b.setAttribute('aria-label', `Hide ${name}`); b.addEventListener('click', () => toggle(i, b)); $('leads').append(b);
  });
  const s = data.summary;
  $('facts').textContent = `On all ${s.test_ecgs.toLocaleString('en')} test ECGs, from patients it never saw, its top answer was one of the doctors' labels ${Math.round(s.top_answer_is_a_true_label * 100)}% of the time (macro AUROC ${s.macro_auroc.toFixed(3)}). It is weakest on thickened heart muscle.`;
  show(); addEventListener('resize', resize); resize();
  if (!still) requestAnimationFrame(loop);
}
start();
