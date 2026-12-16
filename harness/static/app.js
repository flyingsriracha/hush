/* Hush, vanilla JS front end. Markup, fit, loudness, captions and plans are computed by the server; this file
   only renders and edits. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const html = s => { const t = document.createElement("template"); t.innerHTML = s.trim(); return t.content.firstElementChild; };
const fmt = s => s == null ? "" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const pad2 = n => String(n).padStart(2, "0");
const secs1 = x => x == null ? "" : `${Number(x).toFixed(1)} s`;

const S = { meta: null, status: null, voices: [], project: null, sel: null, clipJobs: {}, quick: null, view: null, lexicon: [],
  est: {}, marks: {}, notes: {}, fit: {}, projects: null, timeline: null, multi: new Set(), undo: [] };
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/* Which enabled lexicon words a text contains (same whole-word rule as the server, incl. 's / s suffixes). */
const lexHits = text => S.lexicon.filter(e => e.enabled !== false && new RegExp(`(?<![\\p{L}\\p{N}_])${reEsc(e.word)}(?:['’]s|s'?)?(?![\\p{L}\\p{N}_])`, e.case_sensitive === false ? "iu" : "u").test(text || "")).map(e => e.word);
const activeTake = c => c?.takes?.find(x => x.id === c.active) || c?.takes?.at(-1);

async function api(path, opts = {}) {
  const o = { ...opts, headers: { "X-Voice-Studio": "1" } };  // server refuses state-changing requests without it (CSRF)
  if (o.body && !(o.body instanceof FormData)) { o.body = JSON.stringify(o.body); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) { const e = new Error((data && data.detail) || r.statusText); e.status = r.status; throw e; }
  return data;
}
function toast(msg, err = false, action = null) {
  const t = html(`<div class="toast ${err ? "err" : ""}">${esc(msg)}${action ? ` <button class="toast-act">${esc(action.label)}</button>` : ""}</div>`);
  if (action) $("button", t).onclick = () => { t.remove(); action.run(); };
  $("#toasts").append(t);
  setTimeout(() => t.remove(), action ? 9000 : err ? 6000 : 3200);
}
function notesCount() { const pn = $("#projNotes"), el = $("#notesCount"); if (pn && el) el.textContent = `${pn.value.length} / 5000`; }
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message, true); } };
/* Loading skeleton -> content, or an inline error with Retry. */
async function loadInto(el, skeleton, fn) {
  el.innerHTML = skeleton;
  try { await fn(); } catch (e) {
    el.innerHTML = `<div class="err-inline"><i class="ph-light ph-warning-circle"></i><span>${esc(e.message || "Could not load")}</span><button class="btn ghost small">Retry</button></div>`;
    $("button", el).onclick = () => loadInto(el, skeleton, fn);
  }
}
const skel = (n, h = 120) => Array.from({ length: n }, () => `<div class="skel" style="height:${h}px"></div>`).join("");

/* ---------------- theme ---------------- */
const THEMES = ["dark", "light", "kawaii"], THEME_NAMES = { dark: "Dark", light: "Light", kawaii: "Kawaii" };
let waveCols = null;
const drawers = new Set();
/* Players whose element left the page: drop their redraw and their ResizeObserver. */
const pruneDrawers = () => drawers.forEach(d => { if (!d.isConnected()) { d.ro.disconnect(); drawers.delete(d); } });
function applyTheme(t, save = true) {
  if (!THEMES.includes(t)) t = "dark";
  document.documentElement.dataset.theme = t;
  try { localStorage.hushTheme = t; } catch { /* private mode */ }
  waveCols = null;
  const fav = $("#favicon");
  if (t === "kawaii") fav.href = "/brand/peach-shh.svg";
  else fav.href = "data:image/svg+xml," + encodeURIComponent($(t === "light" ? ".mk-light" : ".mk-dark").outerHTML
    .replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ').replace(/currentColor/g, t === "light" ? "#c2255c" : "#a970ff"));
  $("#themeBtn").title = `Theme: ${THEME_NAMES[t]}. Click for ${THEME_NAMES[THEMES[(THEMES.indexOf(t) + 1) % 3]]}`;
  pruneDrawers(); drawers.forEach(d => d());
  if (save) api("/api/prefs", { method: "PUT", body: { theme: t } }).catch(() => {});
  if (S.view === "settings") renderSettings();
}
const nextTheme = () => applyTheme(THEMES[(THEMES.indexOf(document.documentElement.dataset.theme) + 1) % 3]);

/* ---------------- jobs ---------------- */
const tracked = new Map(), FINISHED = ["done", "error", "cancelled", "interrupted"];  // id -> callbacks
function track(job, cb) {
  if (!FINISHED.includes(job.status)) tracked.set(job.id, [...tracked.get(job.id) || [], cb]);
  cb(job);
}
setInterval(async () => {
  if (!tracked.size) return;
  let list;
  try { list = await api(`/api/jobs?ids=${[...tracked.keys()].join(",")}`); } catch { return; /* server restarting */ }
  for (const j of list) {
    const cbs = tracked.get(j.id) || [];
    if (FINISHED.includes(j.status)) tracked.delete(j.id);
    cbs.forEach(cb => Promise.resolve(j).then(cb).catch(e => console.error(e)));  // one failing callback never starves the others
  }
}, 900);
const waitJob = job => new Promise((res, rej) => track(job, j => {
  if (j.status === "done") res(j.result); else if (FINISHED.includes(j.status)) rej(new Error(j.status === "error" ? j.error : j.status));
}));

/* ---------------- audio + waveform ---------------- */
const AUD = new Audio();
let playingKey = null;
const peaksCache = new Map();
async function peaks(url) {
  if (!peaksCache.has(url)) peaksCache.set(url, (async () => {
    const buf = await (await fetch(url)).arrayBuffer();
    const audio = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(buf);
    const d = audio.getChannelData(0), n = 240, step = Math.floor(d.length / n) || 1, out = new Float32Array(n);
    let max = 0;
    for (let i = 0; i < n; i++) { let m = 0; for (let j = i * step; j < (i + 1) * step && j < d.length; j++) m = Math.max(m, Math.abs(d[j])); out[i] = m; max = Math.max(max, m); }
    return out.map(v => v / (max || 1));
  })());
  return peaksCache.get(url);
}
function cssVar(k) { return getComputedStyle(document.documentElement).getPropertyValue(k).trim(); }
function drawWave(cv, p, prog = 0, marks = [], dur = 0) {
  waveCols ||= { off: cssVar("--wave"), on: cssVar("--wave-on"), warn: cssVar("--warn") };
  const dpr = devicePixelRatio || 1, w = cv.clientWidth || 200, h = cv.clientHeight || 34;
  if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  if (!p) return;
  const bars = Math.max(10, Math.floor(w / 3));
  for (let i = 0; i < bars; i++) {
    const v = p[Math.floor(i / bars * p.length)], bh = Math.max(2, v * (h - 6));
    g.fillStyle = i / bars < prog ? waveCols.on : waveCols.off;
    g.fillRect(i * 3, (h - bh) / 2, 2, bh);
  }
  if (dur) { g.fillStyle = waveCols.warn; marks.forEach(t => g.fillRect(Math.min(w - 3, t / dur * w), h - 3, 3, 3)); }
}
function player(url, dur, label = "audio", opts = {}) {
  const el = html(`<div class="player"><button class="play" aria-label="Play ${esc(label)}"><i class="ph-light ph-play"></i></button><canvas aria-hidden="true"></canvas><span class="dur">${fmt(dur)}</span></div>`);
  const cv = $("canvas", el), btn = $(".play", el);
  el._url = url;
  let p = null;
  const dl = $(".dur", el);
  const draw = () => {
    const on = playingKey === url && AUD.duration;
    drawWave(cv, p, on ? AUD.currentTime / AUD.duration : 0, opts.marks || [], dur);
    if (opts.elapsed) dl.textContent = on && AUD.currentTime > 0 ? `${fmt(AUD.currentTime)} / ${fmt(dur)}` : fmt(dur);
  };
  draw.isConnected = () => el.isConnected;
  draw.ro = new ResizeObserver(draw); draw.ro.observe(cv);
  // a frame later, so players built in the same batch but not yet attached are not taken for detached ones
  requestAnimationFrame(() => { pruneDrawers(); drawers.add(draw); peaks(url).then(x => { p = x; draw(); }).catch(() => {}); });
  el._draw = draw;
  el._seek = t => seekTo(url, el, t);
  btn.onclick = e => { e.stopPropagation(); toggle(url, el); };
  cv.onclick = e => {
    e.stopPropagation();
    const f = e.offsetX / cv.clientWidth;
    if (playingKey !== url) toggle(url, el, f); else if (AUD.duration) AUD.currentTime = f * AUD.duration;
  };
  return el;
}
let activePlayer = null;
function setIcon(el, playing) { if (el) $(".play i", el).className = `ph-light ${playing ? "ph-pause" : "ph-play"}`; }
function toggle(url, el, frac) {
  if (playingKey === url && !AUD.paused && frac == null) { AUD.pause(); return; }
  if (playingKey !== url) { setIcon(activePlayer, false); activePlayer?._draw?.(); AUD.src = url; playingKey = url; }
  activePlayer = el;
  AUD.play().then(() => { if (frac != null && AUD.duration) AUD.currentTime = frac * AUD.duration; }).catch(e => toast("Playback failed: " + e.message, true));
}
function seekTo(url, el, t) {
  if (playingKey !== url) { setIcon(activePlayer, false); activePlayer?._draw?.(); AUD.src = url; playingKey = url; }
  activePlayer = el;
  const go = () => { AUD.currentTime = t; AUD.play().catch(e => toast("Playback failed: " + e.message, true)); };
  if (AUD.readyState >= 1) go(); else AUD.addEventListener("loadedmetadata", go, { once: true });
}
AUD.addEventListener("play", () => { setIcon(activePlayer, true); (function loop() { activePlayer?._draw?.(); if (!AUD.paused) requestAnimationFrame(loop); })(); });
AUD.addEventListener("pause", () => { setIcon(activePlayer, false); activePlayer?._draw?.(); });
AUD.addEventListener("ended", () => { setIcon(activePlayer, false); activePlayer?._draw?.(); });
/* ---------------- shared widgets ---------------- */
const INSTRUCT = [
  ["Gender", ["female", "male"]],
  ["Age", ["child", "teenager", "young adult", "middle-aged", "elderly"]],
  ["Pitch", ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]],
  ["Style", ["whisper"]],
  ["English accent", ["american accent", "british accent", "australian accent", "canadian accent", "indian accent", "chinese accent", "korean accent", "japanese accent", "portuguese accent", "russian accent"]],
  ["Chinese dialect", ["河南话", "陕西话", "四川话", "贵州话", "云南话", "桂林话", "济南话", "石家庄话", "甘肃话", "宁夏话", "青岛话", "东北话"]],
];
function instructBuilder(el, value, onChange) {
  const sel = new Set((value || "").split(/[,，]/).map(s => s.trim().toLowerCase()).filter(Boolean));
  const render = () => {
    const out = INSTRUCT.flatMap(([, opts]) => opts.filter(o => sel.has(o.toLowerCase()))).join(", ");
    el.innerHTML = INSTRUCT.map(([cat, opts]) => `<span class="lbl">${cat}</span><div class="chips">${opts.map(o =>
      `<button type="button" class="chip" data-o="${esc(o)}" aria-pressed="${sel.has(o.toLowerCase())}">${esc(o.replace(/ (pitch|accent)$/, ""))}</button>`).join("")}</div>`).join("")
      + `<div class="instruct-out" aria-live="polite">${esc(out || "auto, the model picks")}</div>`;
    $$(".chip", el).forEach(b => b.onclick = () => {
      const o = b.dataset.o.toLowerCase(), group = INSTRUCT.find(([, os]) => os.map(x => x.toLowerCase()).includes(o))[1];
      const had = sel.has(o);
      group.forEach(g => sel.delete(g.toLowerCase()));
      if (!had) sel.add(o);
      render();
      onChange(INSTRUCT.flatMap(([, opts]) => opts.filter(x => sel.has(x.toLowerCase()))).join(", "));
    });
  };
  render();
}
function seg(el, value, onChange) {
  $$("button", el).forEach(b => { b.setAttribute("aria-pressed", b.dataset.v === value); b.onclick = () => { $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b)); onChange(b.dataset.v); }; });
}
function voiceOptions(selected, allowNone = false) {
  const g = sex => S.voices.filter(v => (v.gender || "female") === sex && v.ready).map(v => `<option value="${esc(v.id)}" ${v.id === selected ? "selected" : ""}>${esc(v.name)}</option>`).join("");
  return (allowNone ? `<option value="">none</option>` : "") + `<optgroup label="Female">${g("female")}</optgroup><optgroup label="Male">${g("male")}</optgroup>`;
}
const voiceName = id => S.voices.find(v => v.id === id)?.name || "n/a";

function refInput(el, onUploaded, what = "reference") {
  el.innerHTML = `<div class="row gap wrap">
    <label class="btn ghost"><i class="ph-light ph-upload-simple"></i>Upload audio<input type="file" accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm" hidden></label>
    <button type="button" class="btn ghost rec-btn"><i class="ph-light ph-microphone"></i>Record</button>
    <span class="small muted status"></span></div><div class="ref-player" style="margin-top:10px"></div>`;
  const status = $(".status", el), pl = $(".ref-player", el);
  const send = async (blob, name) => {
    status.textContent = "Uploading…";
    const fd = new FormData(); fd.append("file", blob, name);
    try {
      const r = await api("/api/uploads", { method: "POST", body: fd });
      status.textContent = `${r.duration.toFixed(1)} s ${what}`;
      pl.replaceChildren(player(r.url, r.duration, what));
      onUploaded(r);
    } catch (e) { status.textContent = ""; toast(e.message, true); }
  };
  $("input[type=file]", el).onchange = e => { const f = e.target.files[0]; if (f) send(f, f.name); };
  let rec = null;
  $(".rec-btn", el).onclick = async e => {
    const b = e.currentTarget;
    if (rec) { rec.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = []; rec = new MediaRecorder(stream);
      rec.ondataavailable = ev => chunks.push(ev.data);
      rec.onstop = () => { stream.getTracks().forEach(t => t.stop()); rec = null; b.innerHTML = `<i class="ph-light ph-microphone"></i>Record`; send(new Blob(chunks, { type: chunks[0]?.type || "audio/webm" }), "recording.webm"); };
      rec.start(); b.innerHTML = `<span class="rec"><span class="live"></span>Stop</span>`; status.textContent = "Recording… aim for 5 to 15 s";
    } catch (err) { toast("Microphone unavailable: " + err.message, true); }
  };
}

function paramsEditor(el, params, onChange) {
  const D = S.meta.gen_defaults, norm = S.status?.normalize_available;
  const num = (k, step = "any") => `<label>${k}<input class="field num" type="number" step="${step}" data-k="${k}" value="${esc(params[k] ?? D[k])}"></label>`;
  const chk = (k, dis = false, title = "") => `<label class="check" title="${esc(title)}"><input type="checkbox" data-k="${k}" ${(params[k] ?? D[k]) ? "checked" : ""} ${dis ? "disabled" : ""}>${k}</label>`;
  el.innerHTML = `<div class="params">
    <label>language<select class="select full" data-k="language"><option value="auto">auto-detect</option>${S.meta.languages.map(l => `<option ${l === (params.language || "English") ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></label>
    <label>seed<input class="field num" type="number" step="1" data-k="seed" placeholder="random" value="${esc(params.seed ?? "")}"></label>
    <label>duration (s)<input class="field num" type="number" step="0.1" min="0" data-k="duration" placeholder="auto" value="${esc(params.duration ?? "")}"></label>
    ${num("num_step", 1)}${num("guidance_scale")}${num("t_shift")}${num("position_temperature")}${num("class_temperature")}${num("layer_penalty_factor")}
    ${num("pad_duration")}${num("fade_duration")}${num("audio_chunk_duration")}${num("audio_chunk_threshold")}
    ${chk("denoise")}${chk("preprocess_prompt")}${chk("postprocess_output")}
    ${chk("normalize_text", !norm, norm ? "Spell out numbers/dates" : "Needs WeTextProcessing (pynini), no macOS wheel, so it is disabled")}
  </div><button type="button" class="btn ghost small" style="margin-top:12px">Reset to defaults</button>`;
  $$("[data-k]", el).forEach(i => i.onchange = () => {
    const k = i.dataset.k;
    const v = i.type === "checkbox" ? i.checked : i.value;
    if (v === "" || v === D[k] || (i.type === "number" && D[k] !== undefined && Number(v) === D[k])) delete params[k]; else params[k] = i.type === "number" ? Number(v) : v;
    onChange();
  });
  $("button", el).onclick = () => { Object.keys(params).forEach(k => delete params[k]); paramsEditor(el, params, onChange); onChange(); };
}

function insertAtCursor(ta, txt) {
  if (!ta) return;
  const s = ta.selectionStart ?? ta.value.length, e = ta.selectionEnd ?? s;
  const pre = ta.value.slice(0, s), sp = pre && !/\s$/.test(pre) ? " " : "";
  ta.value = pre + sp + txt + " " + ta.value.slice(e).replace(/^\s/, "");
  const pos = (pre + sp + txt + " ").length;
  ta.focus(); ta.setSelectionRange(pos, pos);
  ta.dispatchEvent(new Event("input", { bubbles: true }));
}

/* Qwen3 description chips (appended to the description textarea). */
const DESC_CHIPS = ["breathy", "husky", "airy", "slow, unhurried", "natural breaths", "soft pauses", "playful", "warm smile in the voice", "little laughs and sighs", "whispering ASMR", "young adult", "early twenties", "American", "not like a narrator"];
function descEditor(el, value, onChange, rows = 4) {
  el.innerHTML = `<textarea class="field qd" rows="${rows}" placeholder="e.g. A 22-year-old American woman with a warm, slightly husky voice, relaxed unhurried pace with natural breaths, little laughs and sighs, not like a narrator."></textarea>
    <div class="chips" style="margin-top:8px">${DESC_CHIPS.map(c => `<button type="button" class="chip" data-c="${esc(c)}">+ ${esc(c)}</button>`).join("")}</div>`;
  const ta = $("textarea", el); ta.value = value || "";
  ta.oninput = () => onChange(ta.value);
  $$("[data-c]", el).forEach(b => b.onclick = () => { const v = ta.value.trim().replace(/[.,]$/, ""); ta.value = (v ? v + ", " : "") + b.dataset.c; onChange(ta.value); });
}
/* Numeric params from a server spec {k: {min,max,default,int}} into obj; empty = default. */
function specParams(el, spec, obj, onChange) {
  el.innerHTML = `<div class="params">${Object.entries(spec).map(([k, s]) => `<label>${k}<input class="field num" type="number" step="${s.int ? 1 : "any"}" min="${s.min}" max="${s.max}" data-k="${k}" placeholder="${s.default ?? "random"}" value="${esc(obj[k] ?? "")}"></label>`).join("")}</div>
    <button type="button" class="btn ghost small rst" style="margin-top:12px">Reset to defaults</button>`;
  $$("[data-k]", el).forEach(i => i.onchange = () => { if (i.value === "") delete obj[i.dataset.k]; else obj[i.dataset.k] = Number(i.value); onChange(); });
  $(".rst", el).onclick = () => { Object.keys(obj).forEach(k => delete obj[k]); specParams(el, spec, obj, onChange); onChange(); };
}
const ENGINES = { qwen3: "Qwen3", dramabox: "DramaBox", omnivoice: "OmniVoice" };

/* Source editor: engine + voice + delivery for a clip or the Quick panel. */
function sourceEditor(el, o, onChange, { getTextArea, getText, getDur = () => null }) {
  o.params ||= {}; o.db ||= {}; o.qwen ||= {};
  o.engine ||= S.meta.default_engine;
  const render = () => {
    const db = S.status?.dramabox?.online;
    el.innerHTML = `
      <span class="lbl">Engine</span>
      <div class="seg eng"><button data-v="qwen3" title="Natural, breathy narration">Qwen3</button><button data-v="dramabox" title="Acted emotion: laughs, sighs, whispers">DramaBox</button><button data-v="omnivoice" title="Fast fallback">OmniVoice</button></div>
      <span class="lbl">Language <span class="faint">: Auto detects Chinese characters${S.project && o !== S.quick ? `; Project uses the project default (${LANG_NAMES[S.project.lang || "auto"]})` : ""}</span></span>
      <div class="seg lng" role="radiogroup" aria-label="Language">${S.project && o !== S.quick ? `<button data-v="">Project</button>` : ""}<button data-v="auto">Auto</button><button data-v="en">English</button><button data-v="zh" lang="zh">中文</button></div>
      ${o.engine === "dramabox" && !db ? `<p class="hint">DramaBox worker is offline, it starts automatically on generate and loads ~35 GB (first take ~2 min).</p>` : ""}
      <div class="body"></div><div class="stylesec"></div>`;
    seg($(".lng", el), o.lang || (S.project && o !== S.quick ? "" : "auto"), v => { o.lang = v || null; onChange(); });
    seg($(".eng", el), o.engine, v => { o.engine = v; if (v !== "omnivoice" && !["voice", "design"].includes(o.mode)) o.mode = "voice"; if (v === "dramabox") o.mode = "voice"; onChange(); render(); });
    const body = $(".body", el);
    if (o.engine === "qwen3") qwenBody(body); else if (o.engine === "dramabox") dbBody(body); else omniBody(body);
    styleSection($(".stylesec", el), o, onChange, getText, getDur, render);
  };
  const libraryPicker = (src, allowNone = false) => {
    if (!o.voice_id && !allowNone && S.voices.length) { o.voice_id = S.voices.find(v => v.ready)?.id; onChange(); }
    src.innerHTML = `<select class="select full vs" style="margin-top:10px" aria-label="Library voice">${voiceOptions(o.voice_id, allowNone)}</select><div class="vp" style="margin-top:10px"></div>`;
    const showPrev = () => { const v = S.voices.find(x => x.id === o.voice_id); $(".vp", src).replaceChildren(v?.preview_url ? player(v.preview_url, v.preview_duration, v.name) : ""); };
    $(".vs", src).onchange = e => { o.voice_id = e.target.value || null; onChange(); render(); };
    showPrev();
  };
  function qwenBody(body) {
    body.innerHTML = `
      <span class="lbl">Voice</span>
      <div class="seg mode"><button data-v="voice">Library</button><button data-v="design">Describe a voice</button></div>
      <div class="src"></div>
      <div class="row gap" style="margin-top:14px"><button type="button" class="btn ghost small ai"><i class="ph-light ph-sparkle"></i>Direct with AI, delivery description</button></div><div class="ai-out"></div>
      <p class="hint">Qwen3 has no speed knob: pace comes from punctuation (… , .) and, in Describe mode, from the description. Library voices keep the delivery of their reference.</p>
      <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Advanced, Qwen3 sampling</summary><div class="pe"></div></details>`;
    if (!["voice", "design"].includes(o.mode)) o.mode = "voice";
    seg($(".mode", body), o.mode, v => { o.mode = v; onChange(); render(); });
    const src = $(".src", body);
    if (o.mode === "voice") libraryPicker(src);
    else { if (!o.instruct || /^(female|male),/.test(o.instruct)) o.instruct = S.voices.find(v => v.id === o.voice_id)?.qwen3_description || o.instruct || ""; descEditor(src, o.instruct, v => { o.instruct = v; onChange(); }); src.append(html(`<p class="hint">A description designs a new voice on every take, keep one as a library voice in Create Voice for consistency.</p>`)); }
    specParams($(".pe", body), S.meta.qwen_params, o.qwen, onChange);
    $(".ai", body).onclick = guard(async e => directAI(e.currentTarget, $(".ai-out", body), "qwen3", r => { o.mode = "design"; o.instruct = r; onChange(); qwenBody(body); }));
  }
  function dbBody(body) {
    if (o.voice_id === undefined) o.voice_id = S.voices.find(v => v.ready)?.id;
    const D = S.meta.db_defaults, draft = Number(o.db.steps) === 16;
    body.innerHTML = `
      <span class="lbl">Voice <span class="faint">: description + reference come from the library voice</span></span><div class="src"></div>
      <span class="lbl">Emotion / delivery</span>
      <div class="chips emo">${S.meta.emotions.map(m => `<button type="button" class="chip em" data-e="${m}" aria-pressed="${(o.emotion || "warm") === m}">${m}</button>`).join("")}</div>
      <span class="lbl">Scene <span class="faint">: optional; subtle: adds a little room tone between phrases, not a real ambience bed</span></span>
      <input class="field scene" placeholder="e.g. in a quiet café, rain tapping on the window">
      <span class="lbl">Quality</span>
      <div class="row gap wrap"><div class="seg steps"><button data-v="30">Final, 30 steps</button><button data-v="16">Draft, 16 steps</button></div>
        <label class="inline mono small">steps <input class="field num stp" type="number" min="8" max="50" step="1" placeholder="30"></label></div>
      <span class="lbl">Scene prompt <span class="faint">: description, "dialogue" stage direction "dialogue"</span></span>
      <textarea class="field dbp" rows="5" placeholder="Empty = built from the voice description + emotion + clip text"></textarea>
      <div class="row gap wrap" style="margin-top:8px"><button type="button" class="btn ghost small build"><i class="ph-light ph-magic-wand"></i>Build from voice + emotion</button>
        <button type="button" class="btn ghost small ai"><i class="ph-light ph-sparkle"></i>Direct with AI</button></div>
      <input class="field arc" style="margin-top:8px" placeholder="Optional arc, e.g. starts calm, breaks down at the end" aria-label="Emotional arc">
      <div class="ai-out"></div>
      <p class="hint">Inside quotes: real sounds like "Hahaha", "Hmm", "Ugh". Outside: directions like She sighs deeply. / A long pause. Avoid Ahem, Pfft, Sigh, Gasp inside quotes. English only.</p>
      <details class="adv"><summary><i class="ph-light ph-caret-right"></i>DramaBox parameters</summary><div class="params">
        ${["cfg_scale", "stg_scale", "duration_multiplier", "seed", "gen_duration"].map(k => `<label>${k}<input class="field num" type="number" step="any" data-k="${k}" placeholder="${D[k] ?? "auto"}" value="${esc(o.db[k] ?? "")}"></label>`).join("")}
      </div></details>`;
    libraryPicker($(".src", body), true);
    $$(".emo .chip", body).forEach(b => b.onclick = () => { o.emotion = b.dataset.e; $$(".emo .chip", body).forEach(x => x.setAttribute("aria-pressed", x === b)); onChange(); });
    const sc = $(".scene", body); sc.value = o.scene || ""; sc.oninput = () => { o.scene = sc.value; onChange(); };
    const stp = $(".stp", body); stp.value = o.db.steps ?? "";
    const setSteps = v => { if (!v || Number(v) === 30) delete o.db.steps; else o.db.steps = Number(v); stp.value = o.db.steps ?? ""; seg($(".steps", body), String(o.db.steps || 30), setSteps); onChange(); };
    seg($(".steps", body), draft ? "16" : String(o.db.steps || 30), setSteps);
    stp.onchange = () => setSteps(stp.value);
    const dbp = $(".dbp", body); dbp.value = o.db_prompt || ""; dbp.oninput = () => { o.db_prompt = dbp.value; onChange(); };
    $(".build", body).onclick = guard(async () => { const r = await api("/api/dbprompt", { method: "POST", body: { voice_id: o.voice_id, emotion: o.emotion, text: getText(), scene: o.scene } }); dbp.value = o.db_prompt = r.prompt; onChange(); });
    $(".ai", body).onclick = guard(async e => directAI(e.currentTarget, $(".ai-out", body), "dramabox", r => { dbp.value = o.db_prompt = r; onChange(); }, $(".arc", body).value));
    $$(".params [data-k]", body).forEach(i => i.onchange = () => { if (i.value === "") delete o.db[i.dataset.k]; else o.db[i.dataset.k] = Number(i.value); onChange(); });
  }
  function omniBody(body) {
    body.innerHTML = `
      <span class="lbl">Voice source</span>
      <div class="seg mode"><button data-v="voice">Library</button><button data-v="design">Design</button><button data-v="auto">Auto</button><button data-v="clone">Clone</button></div>
      <div class="src"></div>
      <span class="lbl">Speed <span class="mono faint spv">${o.speed ? o.speed.toFixed(2) + "×" : "voice default (library 0.90×)"}</span></span>
      <div class="row gap"><input type="range" min="0.5" max="2" step="0.05" value="${o.speed || 0.9}" aria-label="Speed"><button type="button" class="btn ghost small rs">Default</button></div>
      <span class="lbl">Non-verbal tags <span class="faint">: inserted at the cursor</span></span>
      <div class="chips tagp">${S.meta.tags.map(t => `<button type="button" class="chip mono" data-t="[${t}]">[${t}]</button>`).join("")}
        <button type="button" class="chip pron" aria-expanded="false"><i class="ph-light ph-question"></i> pronunciation</button></div>
      <div class="popover" hidden>Override pronunciation with CMU phonemes in square brackets, e.g. <code>[B EY1 S]</code> for “bass” (the fish is <code>[B AE1 S]</code>). Digits mark stress: 0 none, 1 primary, 2 secondary. Chinese accepts pinyin with tone numbers, e.g. <code>ZHI4</code>.</div>
      <div class="row gap" style="margin-top:14px"><button type="button" class="btn ghost small ai"><i class="ph-light ph-sparkle"></i>Direct with AI, add tags</button></div><div class="ai-out"></div>
      <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Advanced generation</summary><div class="pe"></div></details>`;
    seg($(".mode", body), o.mode || "voice", v => { o.mode = v; onChange(); render(); });
    const src = $(".src", body);
    if ((o.mode || "voice") === "voice") libraryPicker(src);
    else if (o.mode === "design") {
      src.innerHTML = `<div class="ib"></div><p class="hint">Voice design is random per call, keep a take as a library voice for a stable voice.</p>`;
      instructBuilder($(".ib", src), o.instruct, v => { o.instruct = v; onChange(); });
    } else if (o.mode === "clone") {
      src.innerHTML = `<div class="ri" style="margin-top:12px"></div><label class="lbl" for="rt">Transcript of the reference (optional)</label><textarea id="rt" class="field" rows="2" placeholder="Leave empty to auto-transcribe with Whisper"></textarea>`;
      refInput($(".ri", src), r => { o.upload_id = r.id; onChange(); });
      if (o.upload_id) $(".ri .status", src).textContent = "Reference uploaded";
      const rt = $("textarea", src); rt.value = o.ref_text || ""; rt.oninput = () => { o.ref_text = rt.value; onChange(); };
    } else src.innerHTML = `<p class="hint">The model picks a voice on its own, different every time.</p>`;
    const rng = $("input[type=range]", body);
    rng.oninput = () => { o.speed = Number(rng.value); $(".spv", body).textContent = o.speed.toFixed(2) + "×"; onChange(); };
    $(".rs", body).onclick = () => { o.speed = null; rng.value = 0.9; $(".spv", body).textContent = "voice default (library 0.90×)"; onChange(); };
    $$(".tagp [data-t]", body).forEach(b => b.onclick = () => insertAtCursor(getTextArea(), b.dataset.t));
    $(".pron", body).onclick = e => { const p = $(".popover", body); p.hidden = !p.hidden; e.currentTarget.setAttribute("aria-expanded", !p.hidden); };
    paramsEditor($(".pe", body), o.params, onChange);
    $(".ai", body).onclick = guard(async e => directAI(e.currentTarget, $(".ai-out", body), "omnivoice", r => { const ta = getTextArea(); if (ta) { ta.value = r; ta.dispatchEvent(new Event("input", { bubbles: true })); } }));
  }
  async function directAI(btn, out, engine, apply, arc = "") {
    const text = getText();
    if (!text.trim()) throw new Error("Write some text first");
    btn.disabled = true; const old = btn.innerHTML; btn.innerHTML = `<i class="ph-light ph-spinner"></i>Directing… (Gemma may need to load)`;
    try {
      const r = await api("/api/direct", { method: "POST", body: { text, engine, emotion: o.emotion, arc, voice_id: o.voice_id, scene: o.scene } });
      const note = r.fallback ? `, director output failed the word check, used the rule-based splitter` : r.checked ? ", dialogue words verified" : "";
      out.innerHTML = `<label class="lbl">Suggestion from ${esc(r.source)}${esc(note)}, edit, then apply</label><textarea class="field" rows="5"></textarea><div class="row gap" style="margin-top:8px"><button type="button" class="btn ghost small ap">Apply</button><button type="button" class="btn ghost small dis">Discard</button></div>`;
      $("textarea", out).value = r.result;
      $(".ap", out).onclick = () => { apply($("textarea", out).value); out.innerHTML = ""; };
      $(".dis", out).onclick = () => out.innerHTML = "";
    } finally { btn.disabled = false; btn.innerHTML = old; }
  }
  render();
}

/* ---------------- Studio ---------------- */
const PSET = ["lufs", "room_tone", "room_tone_db", "tighten_edges", "fit_place", "normalize", "bed_db", "keep_original", "original_db", "lang", "notes"];
const LANG_NAMES = { auto: "Auto", en: "English", zh: "中文" };
const lineLang = c => c.lang || S.project?.lang || "auto";
let saveTimer = null, saveFor = null;  // saveFor: the project a pending (debounced or failed) save belongs to
const cur = () => S.project?.clips.find(x => x.id === S.sel);
const lineTA = c => $(`#lineList [data-id="${c.id}"] textarea`);
let saveQ = Promise.resolve(), saving = 0;  // one save in flight at a time, so this tab never 409s against itself
const conflicted = new Set(), failedSave = new Set();
const CONFLICT = "Changed in another tab. Reload to see the latest version.";
function scheduleSave() {
  if (!S.project || conflicted.has(S.project.id)) return;
  if (saveFor && saveFor.id !== S.project.id) queueSave(saveFor, false).catch(() => {});  // another project's pending save goes first
  saveFor = S.project; clearTimeout(saveTimer);
  saveTimer = setTimeout(() => saveNow(false, saveFor).catch(() => {}), 600);
}
/* Runs any pending save, then this one. over: body fields to send instead of the project's own (undo). */
function saveNow(replace = true, p = S.project, over = null, now = false) {
  const pend = saveFor; clearTimeout(saveTimer); saveTimer = null; saveFor = null;
  if (pend && pend.id !== p?.id) queueSave(pend, false, null, now).catch(() => {});
  return queueSave(p, replace, over, now);
}
function queueSave(p, replace, over, now) {
  // resolved when it runs: a replace save swaps S.project for the server's copy (with the newer rev)
  const go = () => doSave(p && S.project?.id === p.id ? S.project : p, replace, over, now && saving);
  if (now && saving) return go();  // the page is going away: a queued save would never start
  const run = saveQ.then(go, go);
  saveQ = run.catch(() => {});
  return run;
}
/* Pending saves first (opening or creating another project, leaving the page). */
const dropSave = pid => { if (saveFor?.id === pid) { clearTimeout(saveTimer); saveFor = null; } failedSave.delete(pid); saveState(); };
const flushSave = (now = false) => saveFor ? saveNow(false, saveFor, null, now) : saveQ;
addEventListener("pagehide", () => flushSave(true).catch(() => {}));
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") flushSave().catch(() => {}); });
/* skipRev: an unload flush that could not wait for the save in flight. */
async function doSave(p, replace, over, skipRev) {
  if (!p) return;
  if (conflicted.has(p.id)) throw new Error(CONFLICT);
  const body = { name: p.name, passage: p.passage, split_mode: p.split_mode, gap_ms: p.gap_ms, speakers: p.speakers || {},
    ...Object.fromEntries(PSET.filter(k => k in p).map(k => [k, p[k]])), ...over, rev: p.rev ?? 0 };
  body.clips = (body.clips || p.clips).map(({ takes, ...c }) => c);  // the server owns takes and ignores them
  // shortcut: an unload flush while a save is in flight goes out without rev (it cannot wait), so it skips the tab check
  if (skipRev) delete body.rev;
  // keepalive (the save survives the page closing) bodies are capped at 64 KiB; a bigger project saves normally
  const ka = new Blob([JSON.stringify(body)]).size < 65536;
  let r;
  saving++;
  try { r = await api(`/api/projects/${p.id}`, { method: "PUT", body, keepalive: ka }); }
  catch (e) {
    if (e.status === 409) { conflicted.add(p.id); failedSave.delete(p.id); saveState(); throw new Error(CONFLICT); }
    if (e.status === 404) failedSave.delete(p.id);  // project deleted: nothing to retry
    else { failedSave.add(p.id); if (!saveFor) { saveFor = p; saveTimer = setTimeout(() => saveNow(false, p).catch(() => {}), 5000); } }  // retried on the next edit or in 5 s
    saveState(); throw e;
  } finally { saving--; }
  const pr = r.project || r;
  p.rev = r.rev ?? pr.rev ?? p.rev;
  failedSave.delete(p.id); saveState();
  if (S.project !== p) return pr;
  if (replace) { pr.rev = p.rev; S.project = pr; }
  else {  // keep the client's clip objects (being edited); take server ids, takes, stale flags
    pr.clips.forEach((n, i) => { const c = p.clips[i]; if (!c) return; c.id ||= n.id; if (c.id === n.id) Object.assign(c, { takes: n.takes, active: n.active, fp: n.fp }); });
    refreshChrome();
  }
  return pr;
}
/* Persistent banner: a failed save (retrying) or a save refused because another tab changed the project. */
function saveState() {
  const el = $("#saveState"), id = S.project?.id; if (!el) return;
  const k = conflicted.has(id) ? "conflict" : failedSave.has(id) ? "failed" : "";
  el.hidden = !k;
  if (el.dataset.k === k) return;
  el.dataset.k = k;
  el.innerHTML = k === "conflict" ? `<i class="ph-light ph-warning-circle"></i><span>${CONFLICT}</span><button class="btn ghost small">Reload</button>`
    : k ? `<i class="ph-light ph-warning-circle"></i><span>Not saved. Retrying; keep this tab open.</span>` : "";
  const b = $("button", el); if (b) b.onclick = () => location.reload();
}
async function refreshTakes() {
  const r = await api(`/api/projects/${S.project.id}`);
  for (const c of S.project.clips) { const n = r.clips.find(x => x.id === c.id); if (n) Object.assign(c, { takes: n.takes, active: n.active, fp: n.fp }); }
}
async function loadProjects(openId) {
  const id = openId ?? localStorage.lastProject;
  if (id) { try { await openProject(id); return; } catch { localStorage.removeItem("lastProject"); } }
  showComposer(null);
}
async function openProject(id) {
  await flushSave().catch(() => {});  // a failed save stays pending and retries
  const pr = await api(`/api/projects/${id}`);
  S.project = pr; S.fit = {}; S.est = {}; S.marks = {}; S.notes = {}; S.timeline = null;
  localStorage.lastProject = id;
  const keep = localStorage["sel_" + id];
  S.sel = pr.clips.some(c => c.id === keep) ? keep : pr.clips[0]?.id || null;
  renderStudio();
}

/* Guided start: paste -> voices -> generate (with a plan). */
let splitT = null;
function showComposer(project) {
  $("#composer").hidden = false; $("#studio").hidden = true;
  if (!project) { S.project = null; $("#passage").value = ""; }
  else $("#passage").value = project.passage || "";
  S.composerVoice = project?.clips?.[0]?.voice_id || S.composerVoice || S.voices.find(v => v.ready)?.id;
  S.splitMode = project?.split_mode || "paragraph";
  S.composerSpeakers = { ...(project?.speakers || {}) };
  seg($("#splitMode"), S.splitMode, v => { S.splitMode = v; previewSplit(); });
  $("#doSplit").textContent = project ? "Replace lines" : "Create lines only";
  $("#doSplitGen span").textContent = project ? "Replace and generate" : "Create and generate";
  previewSplit();
}
function previewSplit() {
  clearTimeout(splitT);
  splitT = setTimeout(guard(async () => {
    const text = $("#passage").value, r = text.trim() ? await api("/api/split", { method: "POST", body: { text, mode: S.splitMode } }) : { parts: [] };
    const names = [...new Set(r.speakers || [])].filter(Boolean);
    $$(".step-pill").forEach(x => x.classList.toggle("done", x.dataset.step !== "3" && !!r.parts.length));
    const ch = (r.chapters || []).filter(Boolean).length, slots = (r.targets || []).filter(Boolean).length;
    $("#splitInfo").textContent = r.parts.length ? [`${r.parts.length} line${r.parts.length === 1 ? "" : "s"}`, names.length ? `${names.length} speakers: ${names.join(", ")}` : "",
      ch ? `${ch} chapter${ch === 1 ? "" : "s"}` : "", slots ? `${slots} timed cues (SRT)` : ""].filter(Boolean).join(", ") : "";
    $("#voiceStepTitle").textContent = names.length ? "Give each speaker a voice" : "Pick a voice";
    const ready = S.voices.filter(v => v.ready);
    names.forEach((n, i) => S.composerSpeakers[n] ||= (i === 0 ? S.composerVoice : ready.find(v => !Object.values(S.composerSpeakers).includes(v.id))?.id) || ready[0]?.id);
    $("#speakerSetup").innerHTML = names.length ? names.map((n, i) => `<label class="spk"><span class="tag cat-${i % 4 + 1}">${esc(n)}</span><select class="select" data-spk="${esc(n)}">${voiceOptions(S.composerSpeakers[n])}</select></label>`).join("")
      : `<label class="inline">Voice <select id="composerVoice" class="select">${voiceOptions(S.composerVoice)}</select></label>`;
    $$("[data-spk]").forEach(x => x.onchange = () => S.composerSpeakers[x.dataset.spk] = x.value);
    const cv = $("#composerVoice"); if (cv) cv.onchange = () => S.composerVoice = cv.value;
  }), 300);
}

/* Script cleaner: shows what changed before applying. */
async function cleanDialog() {
  const before = $("#passage").value;
  if (!before.trim()) throw new Error("Paste a script first");
  const r = await api("/api/clean", { method: "POST", body: { text: before } });
  const b = openModal(`<div class="modal-head"><h2>Clean for speech</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    ${r.changes.length ? `<ul class="hint">${r.changes.map(c => `<li>${esc(c.what)}: ${c.count}${c.examples.length ? `, e.g. <code>${c.examples.map(esc).join("</code> <code>")}</code>` : ""}</li>`).join("")}</ul>` : `<p class="hint">Nothing to clean. The script is already plain text.</p>`}
    <span class="lbl">Result (removed in red, added in green)</span><div class="diffbox diff">${wordDiff(before, r.text)}</div>
    <p class="hint">Numbers, times and currency are spoken as words when Project settings, Normalize numbers is on. That never changes the text.</p>
    <div class="row gap" style="margin-top:14px"><button class="btn primary ap" ${r.changes.length ? "" : "disabled"}><i class="ph-light ph-check"></i>Apply</button><button class="btn ghost close2">Cancel</button></div>`);
  $(".ap", b).onclick = () => { $("#passage").value = r.text; previewSplit(); closeModal(); toast("Script cleaned"); };
}
/* Word-level diff (LCS) for the cleaner and Shorten to fit. */
function wordDiff(a, b) {
  const A = a.split(/(\s+)/), B = b.split(/(\s+)/), n = A.length, m = B.length;
  if (n * m > 4e6) return esc(b);
  const L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = A[i] === B[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  let i = 0, j = 0, out = "";
  while (i < n || j < m) {
    if (i < n && j < m && A[i] === B[j]) { out += esc(A[i]); i++; j++; }
    else if (j < m && (i >= n || L[i][j + 1] >= L[i + 1][j])) { out += /^\s+$/.test(B[j]) ? esc(B[j]) : `<ins>${esc(B[j])}</ins>`; j++; }
    else { out += /^\s+$/.test(A[i]) ? "" : `<del>${esc(A[i])}</del>`; i++; }
  }
  return out;
}

function renderStudio() {
  const p = S.project;
  $("#composer").hidden = true; $("#studio").hidden = false;
  $("#projName").value = p.name; document.title = `${p.name} | Hush`;
  renderSpeakerMap(); updateStaleBtn(); renderVideoPanel(); undoBtn(); saveState();
  S.multi = new Set([...S.multi].filter(id => p.clips.some(c => c.id === id))); bulkBar();
  const pn = $("#projNotes"); if (pn && document.activeElement !== pn) { pn.value = p.notes || ""; $("#notesSum").textContent = p.notes ? `Notes, ${p.notes.trim().split(/\s+/).length} words` : "Notes"; notesCount(); }
  const list = $("#lineList"); list.innerHTML = "";
  p.clips.forEach((c, i) => list.append(lineEl(c, i)));
  if (!p.clips.length) list.innerHTML = `<li class="empty"><i class="ph-light ph-text-align-left"></i>No lines yet. Add one, or replace the script from the menu.</li>`;
  renderInspector();
  loadMarks();
}
const spkCat = n => (Object.keys(S.project?.speakers || {}).indexOf(n) % 4 + 4) % 4 + 1;
function lineEl(c, i) {
  const li = html(`<li class="line ${c.id === S.sel ? "sel" : ""} ${S.multi.has(c.id) ? "picked" : ""}" data-id="${c.id || ""}">
    <span class="ln-num"><span class="grip" draggable="true" title="Drag to reorder" aria-hidden="true"><i class="ph-light ph-dots-six-vertical"></i></span><label class="pick"><input type="checkbox" aria-label="Select line ${i + 1}" ${S.multi.has(c.id) ? "checked" : ""}></label>${pad2(i + 1)}</span>
    <div><div class="ln-top"></div><div class="ed"><div class="hl" aria-hidden="true"></div><textarea rows="1" aria-label="Line ${i + 1} text"></textarea></div></div></li>`);
  const ta = $("textarea", li); ta.value = c.text || "";
  ta.oninput = () => { c.text = ta.value; paintHL(li, c); scheduleSave(); clearTimeout(ta._t); ta._t = setTimeout(() => loadMark(c), 300); };
  ta.onfocus = () => select(c.id);
  $(".pick input", li).onchange = e => { e.target.checked ? S.multi.add(c.id) : S.multi.delete(c.id); li.classList.toggle("picked", e.target.checked); bulkBar(); };
  const grip = $(".grip", li);
  grip.ondragstart = e => { S.dragId = c.id; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", c.id); li.classList.add("dragging"); };
  grip.ondragend = () => { li.classList.remove("dragging"); $$("#lineList .drop").forEach(x => x.classList.remove("drop")); };
  li.ondragover = e => { if (!S.dragId || S.dragId === c.id) return; e.preventDefault(); li.classList.add("drop"); };
  li.ondragleave = () => li.classList.remove("drop");
  li.ondrop = guard(async e => {
    e.preventDefault(); li.classList.remove("drop");
    const a = S.project.clips, from = a.findIndex(x => x.id === S.dragId); S.dragId = null;
    await moveLine(from, a.indexOf(c));
  });
  li.onclick = e => { if (!e.target.closest("button,select,a,canvas,textarea")) select(c.id); };
  paintHL(li, c); lineChrome(c, li);
  return li;
}
/* Markup highlight under the transparent textarea; tokens always come from the server (/api/markup). */
function paintHL(li, c) {
  const t = c.text || "", m = S.marks[c.id], hl = $(".hl", li);
  if (!hl) return;
  if (!m || m.text !== t) { hl.textContent = t + "\n"; return; }
  const cs = [...t], sl = (a, b) => cs.slice(a, b).join("");  // server offsets count code points, not UTF-16 units
  let out = "", pos = 0;
  for (const k of m.tokens) { out += esc(sl(pos, k.start)) + `<mark class="m-${k.kind}">${esc(sl(k.start, k.end))}</mark>`; pos = k.end; }
  hl.innerHTML = out + esc(sl(pos)) + "\n";
}
async function loadMarks() {
  const p = S.project; if (!p?.clips.length) return;
  const items = p.clips.map(c => ({ text: c.text, engine: c.engine, voice_id: c.voice_id, mode: c.mode, target: c.target, lang: lineLang(c) }));
  const r = await api("/api/markup", { method: "POST", body: { items } }).catch(() => null);
  if (!r || S.project !== p) return;
  r.forEach((x, i) => { const c = p.clips[i]; if (!c?.id) return; S.marks[c.id] = { text: items[i].text, tokens: x.tokens }; S.est[c.id] = x.estimate; S.notes[c.id] = x.note; });
  refreshChrome(true);
}
async function loadMark(c) {
  const r = await api("/api/markup", { method: "POST", body: { text: c.text, engine: c.engine, voice_id: c.voice_id, mode: c.mode, target: c.target, lang: lineLang(c) } }).catch(() => null);
  if (!r) return;
  S.marks[c.id] = { text: c.text, tokens: r.tokens }; S.est[c.id] = r.estimate; S.notes[c.id] = r.note;
  const li = $(`#lineList [data-id="${c.id}"]`); if (li) { paintHL(li, c); lineChrome(c, li); }
  if (S.sel === c.id) { inspNote(c); const tb = $("#inspector .fitout"); if (tb) fitOut(tb, c); }
}
function refreshChrome(hl = false) {
  S.project?.clips.forEach(c => { const li = $(`#lineList [data-id="${c.id}"]`); if (li) { if (hl) paintHL(li, c); lineChrome(c, li); } });
  updateStaleBtn();
}
function lineState(c) {
  const j = S.clipJobs[c.id], t = activeTake(c);
  if (j?.status === "queued") return ["queued", "queued"];
  if (j?.status === "running") return ["generating", /^loading|^starting/.test(j.phase || "") ? "loading model" : "generating"];
  if (j?.status === "error") return ["error", "failed"];
  if (!t) return ["", "draft"];
  if (t.stale) return ["stale", "stale"];
  if (S.fit[c.id]?.class === "overflow") return ["toolong", "too long"];
  if (t.warnings?.length || t.qc?.flag) return ["warn", "warning"];
  return ["done", "done"];
}
const FIT_WORD = { fits: "fits", tight: "tight", wont_fit: "won't fit" };
function lineChrome(c, li = $(`#lineList [data-id="${c.id}"]`)) {
  if (!li) return;
  const [k, label] = lineState(c), t = activeTake(c), e = S.est[c.id], j = S.clipJobs[c.id];
  const dot = c.target && e?.fit ? `<span class="dot ${e.fit}" role="img" aria-label="Estimate ${FIT_WORD[e.fit]}" title="Estimate ${e.est} s for a ${c.target} s slot: ${FIT_WORD[e.fit]}"></span>` : "";
  const dur = t ? `<span class="ln-dur">${secs1(t.duration)}${c.target ? ` / ${c.target} s` : ""}</span>` : e ? `<span class="ln-dur est" title="Estimated from this voice's pace">~${secs1(e.est)}${c.target ? ` / ${c.target} s` : ""}</span>` : "";
  $(".ln-top", li).innerHTML = `${c.chapter ? `<span class="chap"><i class="ph-light ph-bookmark-simple"></i>${esc(c.chapter)}</span>` : ""}${c.speaker ? `<span class="tag cat-${spkCat(c.speaker)}">${esc(c.speaker)}</span>` : ""}
    <span class="badge ${k}" title="${esc(j?.error || "")}">${label}</span>${dot}${dur}`;
}
function renderSpeakerMap() {
  const p = S.project, el = $("#speakerMap"), names = Object.keys(p.speakers || {});
  el.hidden = !names.length;
  if (!names.length) return;
  el.innerHTML = `<span>Speakers</span>${names.map(n => `<label class="spk"><span class="tag cat-${spkCat(n)}">${esc(n)}</span><select class="select" data-spk="${esc(n)}" aria-label="Voice for ${esc(n)}">${voiceOptions(p.speakers[n])}</select></label>`).join("")}`;
  $$("[data-spk]", el).forEach(x => x.onchange = guard(async () => {
    p.speakers[x.dataset.spk] = x.value;
    p.clips.filter(c => c.speaker === x.dataset.spk).forEach(c => c.voice_id = x.value);
    await saveNow(); renderStudio(); toast(`${x.dataset.spk} now uses ${voiceName(x.value)} (all their lines)`);
  }));
}
function updateStaleBtn() {
  if (!S.project) return;
  const n = S.project.clips.filter(c => activeTake(c)?.stale).length;
  $("#genStale").hidden = !n; $("#genStale span").textContent = `Regenerate stale (${n})`;
}
function select(id, { scroll = false } = {}) {
  if (S.sel === id) return;
  S.sel = id; if (S.project) localStorage["sel_" + S.project.id] = id;
  $$("#lineList .line").forEach(x => x.classList.toggle("sel", x.dataset.id === id));
  if (scroll) $(`#lineList [data-id="${id}"]`)?.scrollIntoView({ block: "nearest" });
  renderInspector();
  videoFollow(id);
}
async function moveLine(from, to) {
  const a = S.project.clips;
  if (from < 0 || to < 0 || to >= a.length || from === to) return;
  const slots = a.some(x => x.start != null || x.target != null) ? a.map(x => [x.start, x.target]) : null;
  pushUndo("Move line", () => {
    a.splice(to, 0, a.splice(from, 1)[0]);
    if (slots) a.forEach((x, i) => [x.start, x.target] = slots[i]);  // timing slots stay in timeline order: text and voice move
  });
  await saveNow(); renderStudio(); toast(`Moved line ${from + 1} to ${to + 1}${slots ? ". Timing slots stay in place; the line took the slot at its new position" : ""}. Undo with Cmd Z`);
}
function trackClip(job) {
  track(job, async j => {
    S.clipJobs[j.clip] = j;
    const c = S.project?.clips.find(x => x.id === j.clip);
    if (!c || S.project.id !== j.project) return;
    if (j.status === "done") {
      delete S.clipJobs[j.clip];
      await refreshTakes(); updateStaleBtn(); S.timeline = null;
      if (j.result?.qc?.flag) toast(`Line ${S.project.clips.indexOf(c) + 1}: transcript differs ${Math.round(j.result.qc.wer * 100)}%. Try a new seed`, true);
      if (S.sel === c.id) takeRefresh(c);
    }
    if (j.status === "error") toast(`Line failed: ${j.error}`, true);
    lineChrome(c);
  });
}
async function generateClip(c, reseed = false) {
  await saveNow(false);
  trackClip(await api(`/api/projects/${S.project.id}/clips/${c.id}/generate`, { method: "POST", body: { reseed } }));
  refreshQueueSoon();
}
function retrySeed(c) { toast("Retrying with a new seed"); return generateClip(c, true); }

/* Plan before run: every bulk generate shows what will happen first. */
async function planDialog(scope = "all", ids = null) {
  await saveNow(false);
  const pid = S.project.id;
  let force = ids ? true : false, draft = false;
  const b = openModal(`<div class="modal-head"><h2>Plan before run${ids ? `, ${ids.length} selected lines` : ""}</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div><div class="plan"><div class="skel" style="height:160px"></div></div>`);
  const draw = async () => {
    const r = await api(`/api/projects/${pid}/plan`, { method: "POST", body: { scope, force, ids, draft } });
    const el = $(".plan", b);
    el.innerHTML = `<p class="plan-sum"><span><b>${r.generate}</b>generate</span><span><b>${r.reuse}</b>reuse${r.switch ? ` (${r.switch} switch to a matching take)` : ""}</span><span><b>${r.wont_fit}</b>won't fit</span><span><b>${dur(r.eta_s)}</b>estimated time</span></p>
      <p class="hint">Generate ${r.generate}, reuse ${r.reuse}, ${r.wont_fit} won't fit, estimated time ${dur(r.eta_s)} (from each engine's measured real-time factor: ${Object.entries(r.rtf).map(([k, v]) => `${esc(ENGINES[k] || k)} ${v}`).join(", ")}).</p>
      <label class="check"><input type="checkbox" class="force" ${force ? "checked" : ""}> Also regenerate lines whose take is still current</label>
      ${r.draft_offer ? `<div class="draft-offer"><label class="check"><input type="checkbox" class="draft" ${draft ? "checked" : ""}> ${esc(r.draft_offer.label)}</label><p class="hint">${esc(r.draft_offer.detail)}</p></div>` : ""}
      <div class="plan-list">${r.items.map(x => `<div class="plan-row"><span class="mono small faint">${pad2(x.n)}</span><span class="badge ${x.action === "generate" ? "queued" : "done"}">${x.action === "switch" ? "reuse take" : x.action}</span>
        ${x.fit ? `<span class="dot ${x.fit}" title="${FIT_WORD[x.fit]} (~${x.est} s for ${x.target} s)"></span>` : ""}<span class="t" title="${esc(x.text)}">${esc(x.text)}</span><span class="small faint">${esc(x.reason)}</span></div>`).join("") || `<p class="empty">No lines with text.</p>`}</div>
      <div class="row gap"><button class="btn primary go" ${r.generate + r.switch ? "" : "disabled"}><i class="ph-light ph-play"></i>${r.generate ? `Generate ${r.generate}` : "Apply"}</button><button class="btn ghost close2">Cancel</button></div>`;
    $(".force", el).onchange = e => { force = e.target.checked; draw().catch(err => toast(err.message, true)); };
    const dr = $(".draft", el); if (dr) dr.onchange = e => { draft = e.target.checked; draw().catch(err => toast(err.message, true)); };
    $(".close2", el).onclick = closeModal;
    $(".go", el).onclick = guard(async () => {
      const g = await api(`/api/projects/${pid}/generate_all`, { method: "POST", body: { scope, force, ids, draft } });
      g.jobs.forEach(trackClip); g.errors.forEach(e => toast(e.error, true));
      if (g.switched.length) await refreshTakes();
      closeModal(); refreshChrome(); refreshQueueSoon();
      toast(`${g.jobs.length} queued${g.switched.length ? `, ${g.switched.length} switched to a matching take` : ""}`);
    });
  };
  await draw();
}
/* Fit all: per-line trim / pause / speed factors and classification. */
async function fitAll() {
  await saveNow(false);
  const r = await api(`/api/projects/${S.project.id}/fit`, { method: "POST" });
  S.fit = Object.fromEntries(r.clips.map(x => [x.id, x]));
  refreshChrome(); if (cur()) renderInspector();
  if (!r.clips.length) { toast("No line has a slot yet. Set one under Timing, or import an SRT file", true); return; }
  openModal(`<div class="modal-head"><h2>Fit to time slots</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <p class="hint">Trim edges, shorten pauses over 0.3 s, then speed up (pitch kept) up to ${r.max_factor}x. Consecutive lines of one speaker share one factor. Never slowed down; slack is room tone placed ${r.place === "centre" ? "around" : r.place} the line. Applied at export.</p>
    <table class="diff"><tbody><tr class="small faint"><td>Line</td><td>Slot</td><td>Take</td><td>Trimmed</td><td>Pauses cut</td><td>Factor</td><td>Result</td><td></td></tr>
    ${r.clips.map(x => `<tr><td class="mono">${pad2(x.i + 1)}</td><td class="mono">${x.target_s} s</td><td class="mono">${x.raw_s} s</td><td class="mono">${(x.trim_lead_s + x.trim_tail_s).toFixed(2)} s</td><td class="mono">${x.pauses_cut_s} s</td>
      <td class="mono">${x.tempo}x${x.group_size > 1 ? ` <span class="faint">(shared by ${x.group_size})</span>` : ""}</td><td class="mono">${x.out_s} s</td><td><span class="badge ${x.class === "overflow" ? "overflow" : x.class === "tight" ? "warn" : "done"}">${x.class}</span></td></tr>`).join("")}</tbody></table>`);
}

/* ---------------- inspector ---------------- */
function finishFor(el, c, tk) {
  if (tk) finishSection(el, c, tk, () => { scheduleSave(); lineChrome(c); }, (S.voices.find(v => v.id === c.voice_id) || {}).finish);
  else el.innerHTML = `<p class="hint">Generate a take first. Tempo, pitch, EQ and loudness then apply to it in place, without regenerating.</p>`;
}
/* A new take for the selected line: redraw only what shows the take, so notes typed elsewhere in the inspector stay. */
function takeRefresh(c) {
  const el = $("#inspector"), tk = activeTake(c), t = $(".take", el);
  if (!t) return;
  takeSection(t, c, tk, S.project.clips.indexOf(c));
  $(".gen1", el).innerHTML = `<i class="ph-light ph-play"></i>${tk ? "Regenerate" : "Generate"}`;
  finishFor($(".fsec", el), c, tk);
  // Tune with AI follows the new take unless it is in use (focus or a suggestion showing); typed feedback stays
  const tune = $(".tune", el), fb = $(".fb", tune);
  if (!fb || !tune.contains(document.activeElement) && !$(".tout", tune).childElementCount) { const v = fb?.value; tuneBox(tune, c); if (v) $(".fb", tune).value = v; }
}
function renderInspector() {
  const el = $("#inspector"), c = cur();
  if (!c) { el.innerHTML = `<div class="empty"><i class="ph-light ph-cursor-click"></i>Select a line to set its voice, timing and finish.</div>`; return; }
  const i = S.project.clips.indexOf(c), tk = activeTake(c), eng = c.engine || S.meta.default_engine;
  const nFin = Object.keys(finishOut(c.finish || {})).length;
  el.innerHTML = `<div class="insp-head"><h2>Line ${pad2(i + 1)}</h2>${c.speaker ? `<span class="tag cat-${spkCat(c.speaker)}">${esc(c.speaker)}</span>` : ""}<span class="grow"></span>
      <button class="iconbtn up" aria-label="Move line up" ${i === 0 ? "disabled" : ""}><i class="ph-light ph-arrow-up"></i></button>
      <button class="iconbtn down" aria-label="Move line down" ${i === S.project.clips.length - 1 ? "disabled" : ""}><i class="ph-light ph-arrow-down"></i></button>
      <button class="iconbtn danger del" aria-label="Delete line"><i class="ph-light ph-trash"></i></button>
      <button class="btn primary small gen1" title="Cmd Enter"><i class="ph-light ph-play"></i>${tk ? "Regenerate" : "Generate"}</button></div>
    <div class="take" style="margin-top:12px"></div>
    <div class="mk-bar" role="toolbar" aria-label="Insert markup">
      <button class="btn ghost small" data-ins="pause" title="Insert a pause at the cursor"><i class="ph-light ph-pause"></i>Pause</button>
      <select class="select emo" aria-label="Insert an emotion"><option value="">Emotion</option>${S.meta.emotions.map(m => `<option>${m}</option>`).join("")}</select>
      <button class="btn ghost small" data-ins="slow" title="Wrap the selection">Slow</button>
      <button class="btn ghost small" data-ins="fast" title="Wrap the selection">Fast</button>
      <button class="btn ghost small" data-ins="say" title="Say the selected word a certain way (this line only)"><i class="ph-light ph-ear"></i>Say as</button>
      <button class="btn ghost small" data-ins="teach" title="Teach the selected word everywhere"><i class="ph-light ph-microphone"></i>Teach word</button>
    </div><p class="hint" id="inspNote"></p>
    <details class="sec" open><summary><i class="ph-light ph-caret-right"></i>Voice and engine<span class="sum-note">${ENGINES[eng]}, ${esc(c.mode === "design" ? "described" : voiceName(c.voice_id))}</span></summary><div class="sec-body">
      <div class="pre"></div><div class="se"></div><div class="actbox"></div><div class="row gap wrap" style="margin-top:12px"><button class="btn ghost small all">Use this voice for all lines</button></div></div></details>
    <details class="sec" ${c.target || c.start != null ? "open" : ""}><summary><i class="ph-light ph-caret-right"></i>Timing<span class="sum-note">${c.target ? `slot ${c.target} s` : "no slot"}</span></summary><div class="sec-body tim"></div></details>
    <details class="sec"><summary><i class="ph-light ph-caret-right"></i>Finish<span class="sum-note">${nFin ? `${nFin} set` : "off"}</span></summary><div class="sec-body fsec"></div></details>
    <details class="sec"><summary><i class="ph-light ph-caret-right"></i>Mirror my delivery</summary><div class="sec-body mirror"></div></details>
    <details class="sec"><summary><i class="ph-light ph-caret-right"></i>Tune with AI</summary><div class="sec-body tune"></div></details>`;
  takeSection($(".take", el), c, tk, i);
  inspNote(c);
  const at = () => S.project.clips.indexOf(c);
  $(".up", el).onclick = guard(() => moveLine(at(), at() - 1));
  $(".down", el).onclick = guard(() => moveLine(at(), at() + 1));
  $(".del", el).onclick = guard(async () => {
    const k = S.project.clips.indexOf(c);
    pushUndo(`Delete line ${pad2(k + 1)}`, () => S.project.clips = S.project.clips.filter(x => x !== c));
    S.sel = S.project.clips[Math.min(k, S.project.clips.length - 1)]?.id || null;
    await saveNow(); renderStudio(); toast("Line deleted. Undo (Cmd Z) brings it back with its takes");
  });
  $(".gen1", el).onclick = guard(() => generateClip(c));
  $$("[data-ins]", el).forEach(b => b.onclick = guard(() => markupAction(c, b.dataset.ins)));
  $(".emo", el).onchange = e => { if (!e.target.value) return; const ta = lineTA(c); ta.value = `[emotion: ${e.target.value}] ` + ta.value.replace(/^\s*\[emotion:[^\]]*\]\s*/i, ""); ta.dispatchEvent(new Event("input", { bubbles: true })); e.target.value = ""; };
  const onSrc = () => { scheduleSave(); clearTimeout(onSrc._t); onSrc._t = setTimeout(() => loadMark(c), 400); };
  presetRow($(".pre", el), c, () => { scheduleSave(); renderInspector(); });
  sourceEditor($(".se", el), c, onSrc, { getTextArea: () => lineTA(c), getText: () => c.text, getDur: () => tk?.duration });
  timingSection($(".tim", el), c);
  actBox($(".actbox", el), c);
  finishFor($(".fsec", el), c, tk);
  tuneBox($(".tune", el), c);
  mirrorBox($(".mirror", el), c);
  $(".all", el).onclick = guard(async () => {
    const keys = ["engine", "mode", "voice_id", "instruct", "upload_id", "ref_text", "emotion", "scene", "speed"];
    pushUndo("Use this voice for all lines", () => S.project.clips.forEach(x => keys.forEach(k => x[k] = c[k])));
    await saveNow(); renderStudio(); toast("Applied to all lines. Undo with Cmd Z");
  });
}
/* Undo (this session). A step records only what it changed: removed lines (with their positions), per-line old
   values, the old order and old project fields, so undoing it keeps everything edited since. Deleted takes are
   soft-deleted on the server and restored. pushUndo(label, mutate) runs mutate and diffs before/after. */
const PUNDO = ["passage", "split_mode", "speakers"];
function pushUndo(label, mutate) {
  const p = S.project, snap = () => ({ clips: JSON.parse(JSON.stringify(p.clips.filter(c => c.id).map(({ takes, ...c }) => c))), proj: JSON.parse(JSON.stringify(Object.fromEntries(PUNDO.map(k => [k, p[k] ?? null])))) });
  const a = snap(); mutate(); const b = snap();
  const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  const after = new Map(b.clips.map(c => [c.id, c])), common = a.clips.filter(c => after.has(c.id));
  const u = { label, pid: p.id, pname: p.name, sel: S.sel,
    removed: a.clips.map((c, i) => ({ i, c })).filter(x => !after.has(x.c.id)),
    changed: common.map(c => { const n = after.get(c.id), old = {};
      for (const k of new Set([...Object.keys(c), ...Object.keys(n)])) if (!same(c[k], n[k])) old[k] = c[k];
      return Object.keys(old).length ? { id: c.id, old } : null; }).filter(Boolean),
    order: same(common.map(c => c.id), b.clips.filter(c => common.some(x => x.id === c.id)).map(c => c.id)) ? null : common.map(c => c.id),
    proj: Object.fromEntries(PUNDO.filter(k => !same(a.proj[k], b.proj[k])).map(k => [k, a.proj[k]])) };
  S.undo.push(u);
  if (S.undo.length > 50) S.undo.shift();
  undoBtn();
  return u;
}
function undoBtn() { const b = $("#undoBtn"); if (!b) return; const u = S.undo.at(-1); b.disabled = !u; b.title = !u ? "Nothing to undo" : u.pid !== S.project?.id ? `Undo: ${u.label}, in project “${u.pname || u.pid}”` : `Undo: ${u.label} (Cmd Z)`; b.setAttribute("aria-label", b.title); }
async function undo() {
  const u = S.undo.at(-1);
  if (!u || !S.project) return;
  if (u.pid !== S.project.id) { toast(`The last undo step (${u.label}) belongs to project “${u.pname || u.pid}”. Open it to undo.`, true); return; }
  try {
    if (u.take) {
      await api(`/api/projects/${u.pid}/clips/${u.take.cid}/takes/${u.take.tid}/delete`, { method: "POST", body: { restore: true, active: u.take.was } });
      S.undo.pop();
      await refreshTakes();
    } else {  // built on copies: S.project changes only once the save succeeds
      const clips = S.project.clips.filter(c => !u.added?.includes(c.id)).map(c => ({ ...c }));
      for (const { id, old } of u.changed) { const c = clips.find(x => x.id === id); if (c) for (const k in old) c[k] = old[k] ?? null; }
      if (u.order) {  // the lines of the step that still exist go back to their old order, in the slots they hold now
        const pos = new Map(u.order.map((id, i) => [id, i])), slots = clips.flatMap((c, i) => pos.has(c.id) ? [i] : []);
        const back = slots.map(i => clips[i]).sort((x, y) => pos.get(x.id) - pos.get(y.id));
        slots.forEach((s, k) => clips[s] = back[k]);
      }
      for (const { i, c } of u.removed) if (!clips.some(x => x.id === c.id)) clips.splice(Math.min(i, clips.length), 0, c);
      await saveNow(true, S.project, { ...u.proj, clips }); S.undo.pop(); S.sel = u.sel;
    }
  } catch (e) { undoBtn(); toast(`Undo failed (${u.label}): ${e.message}. The step is kept; try again.`, true); return; }
  S.timeline = null; renderStudio(); toast(`Undone: ${u.label}`);
}
/* Bulk edit: voice, engine, regenerate, delete for the ticked lines. */
function bulkBar() {
  const el = $("#bulkBar"); if (!el) return;
  const n = S.multi.size; el.hidden = !n;
  if (!n) return;
  el.innerHTML = `<span><b>${n}</b> selected</span>
    <label class="sr" for="bulkVoice">Voice for selected lines</label><select id="bulkVoice" class="select"><option value="">Set voice…</option>${S.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")}</select>
    <label class="sr" for="bulkEngine">Engine for selected lines</label><select id="bulkEngine" class="select"><option value="">Set engine…</option>${Object.entries(ENGINES).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
    <button class="btn ghost small regen"><i class="ph-light ph-arrows-clockwise"></i>Regenerate</button>
    <button class="btn ghost small danger bdel"><i class="ph-light ph-trash"></i>Delete</button>
    <button class="btn ghost small all">Select all</button><button class="btn ghost small none">Clear</button>`;
  const picked = () => S.project.clips.filter(c => S.multi.has(c.id));
  const apply = guard(async (label, fn) => { pushUndo(label, () => picked().forEach(fn)); await saveNow(false); renderStudio(); toast(`${label}: ${n} lines. Undo with Cmd Z`); });
  $("#bulkVoice").onchange = e => { const v = e.target.value; if (v) apply(`Voice ${voiceName(v)}`, c => { c.voice_id = v; c.mode = "voice"; }); };
  $("#bulkEngine").onchange = e => { const v = e.target.value; if (v) apply(`Engine ${ENGINES[v]}`, c => { c.engine = v; if (v !== "omnivoice" && !["voice", "design"].includes(c.mode)) c.mode = "voice"; if (v === "dramabox") c.mode = "voice"; }); };
  $(".regen", el).onclick = guard(() => planDialog("all", [...S.multi]));
  $(".bdel", el).onclick = guard(async () => { pushUndo(`Delete ${n} lines`, () => S.project.clips = S.project.clips.filter(c => !S.multi.has(c.id))); S.multi.clear(); await saveNow(); renderStudio(); toast(`${n} lines deleted. Undo with Cmd Z`); });
  $(".all", el).onclick = () => { S.project.clips.forEach(c => S.multi.add(c.id)); renderStudio(); };
  $(".none", el).onclick = () => { S.multi.clear(); renderStudio(); };
}
/* Mirror my delivery: record or upload a rough read; it is only measured (pace, pauses, pitch, loudness), never
   cloned. Suggestions become inline markup (one click) and a director note for Tune with AI. */
function mirrorBox(el, c) {
  el.innerHTML = `<p class="hint">Read the line the way you hear it. Your recording is only measured, never used as a voice.</p><div class="mi-in" style="margin-top:8px"></div><div class="mi-out"></div>`;
  refInput($(".mi-in", el), guard(async up => {
    const out = $(".mi-out", el); out.innerHTML = `<p class="hint" role="status">Measuring your read…</p>`;
    const r = await api("/api/mirror", { method: "POST", body: { project: S.project.id, clip: c.id, upload_id: up.id, take_id: activeTake(c)?.id } });
    const R_ = r.recording, T = r.take || {}, u = R_.unit === "chars" ? "chars/s" : "words/s";
    const row = (k, a, b) => `<tr><td>${k}</td><td class="mono">${esc(a ?? "n/a")}</td><td class="mono">${esc(b ?? "n/a")}</td></tr>`;
    const pz = m => (m?.pauses || []).map(p => `${p.len_s} s after ${R_.unit === "chars" ? "char" : "word"} ${p.after}`).join(", ") || "none";
    const sl = x => x == null ? null : `${x > 0 ? "+" : ""}${x} st/s`;
    const ld = m => (m?.loudness_db || []).join(" ");
    out.innerHTML = `<table class="mirror-t"><thead><tr class="small faint"><td></td><td>Your read</td><td>Current take</td></tr></thead><tbody>
      ${row(`Pace (${u}, pauses excluded)`, R_.rate, T.rate)}${row("Overall pace", R_.overall_rate, T.overall_rate)}${row("Pauses", pz(R_), r.take ? pz(T) : null)}
      ${row("Median pitch", R_.pitch.median_hz && R_.pitch.median_hz + " Hz", T.pitch?.median_hz && T.pitch.median_hz + " Hz")}${row("Pitch range", R_.pitch.range_st && R_.pitch.range_st + " st", T.pitch?.range_st && T.pitch.range_st + " st")}
      ${row("Pitch by quarter", (R_.pitch.quarters_st || []).join(" "), (T.pitch?.quarters_st || []).join(" "))}${row("Opening / ending", `${sl(R_.pitch.opening_st_s) ?? "n/a"} / ${sl(R_.pitch.ending_st_s) ?? "n/a"}`, T.pitch ? `${sl(T.pitch.opening_st_s) ?? "n/a"} / ${sl(T.pitch.ending_st_s) ?? "n/a"}` : null)}
      ${row("Loudness contour (dB)", ld(R_), ld(T))}</tbody></table>
      <p class="hint">Pauses placed by ${esc(r.placed_by)}. Pitch by quarter and loudness are relative to the read's own median and peak.</p>
      ${r.suggestion.changes.length ? `<span class="lbl">Suggested markup</span><div class="instruct-out">${esc(r.suggestion.text)}</div><p class="hint">${esc(r.suggestion.changes.join("; "))}</p>
        ${r.suggestion.blocked ? `<p class="hint"><i class="ph-light ph-warning"></i> Not applied automatically: ${esc(r.suggestion.blocked)}.</p>` : `<button class="btn primary small ap" style="margin-top:8px"><i class="ph-light ph-check"></i>Apply markup</button>`}` : `<p class="hint">No pause or pace change to suggest.</p>`}
      ${r.note ? `<span class="lbl">Director note</span><div class="instruct-out">${esc(r.note)}</div><button class="btn ghost small tn" style="margin-top:8px"><i class="ph-light ph-sparkle"></i>Use in Tune with AI</button>` : ""}`;
    const ap = $(".ap", out); if (ap) ap.onclick = () => { pushUndo("Apply mirror markup", () => c.text = r.suggestion.text); const ta = lineTA(c); if (ta) { ta.value = c.text; ta.dispatchEvent(new Event("input", { bubbles: true })); } toast("Markup applied. Generate to hear it (Undo restores the line)"); };
    const tn = $(".tn", out); if (tn) tn.onclick = () => { const d = $("#inspector .tune")?.closest("details"); if (d) d.open = true; const fb = $("#inspector .tune .fb"); if (fb) { fb.value = r.note; fb.focus(); } };
  }), "recording");
}
/* Act this line (DramaBox): 2 or 3 directed readings from the director, stage directions outside the quotes. */
function actBox(el, c) {
  if ((c.engine || S.meta.default_engine) !== "dramabox") { el.innerHTML = ""; return; }
  el.innerHTML = `<div class="section"><span class="lbl">Act this line</span>
    <div class="row gap wrap"><label class="sr" for="actNote">Note for the director</label><input id="actNote" class="field grow" placeholder="Optional note, e.g. more threat in the last sentence"><button class="btn ghost small go"><i class="ph-light ph-mask-happy"></i>Act this line</button></div>
    <p class="hint">Two or three directed readings for this voice's character. Directions stay outside the quotes; sounds such as Mm may sit inside.</p><div class="acts"></div></div>`;
  const run = async (allow) => {
    const out = $(".acts", el); out.innerHTML = `<p class="hint" role="status">Directing${allow ? ", loading Gemma first (about a minute)" : ""}…</p>`;
    const r = await api("/api/act", { method: "POST", body: { text: c.text, voice_id: c.voice_id, note: $("#actNote", el).value, scene: c.scene, allow_load: allow } });
    out.innerHTML = (r.gemma ? `<p class="hint">via ${esc(r.source)}</p>` : `<p class="hint">Gemma is not loaded, so these are rule-based readings. <button class="btn ghost small load">Ask Gemma (loads about 24 GB)</button></p>`) +
      r.takes.map((t, k) => `<div class="cand-card"><div class="row gap"><b>${esc(t.label)}</b>${t.fallback ? `<span class="badge">rule-based</span>` : ""}</div>
        <label class="sr" for="actP${k}">Prompt ${k + 1}</label><textarea id="actP${k}" class="field" rows="3">${esc(t.prompt)}</textarea>
        <button class="btn ghost small use" data-k="${k}" style="margin-top:6px"><i class="ph-light ph-check"></i>Use this reading</button></div>`).join("");
    const ld = $(".load", out); if (ld) ld.onclick = guard(() => run(true));
    $$(".use", out).forEach(b => b.onclick = () => {
      const np = $(`#actP${b.dataset.k}`, out).value.trim(), old = (c.db_prompt || "").trim();
      if (old && old !== np && !r.takes.some(t => t.prompt.trim() === old) && !confirm("Replace the scene prompt you wrote by hand with this reading? Undo (Cmd Z) restores it.")) return;
      pushUndo("Use this reading", () => c.db_prompt = np); scheduleSave(); renderInspector(); toast("Scene prompt set. Generate to hear it (Undo restores the previous prompt)");
    });
  };
  $(".go", el).onclick = guard(async e => { const b = e.currentTarget; b.disabled = true; try { await run(false); } finally { b.disabled = false; } });
}
function inspNote(c) {
  const n = $("#inspNote"); if (!n) return;
  const lx = lexHits(c.text), parts = [];
  if (S.notes[c.id]) parts.push(S.notes[c.id] + ".");
  if (lx.length) parts.push(`Taught pronunciation applies: ${lx.join(", ")}.`);
  n.textContent = parts.join(" ");
}
function markupAction(c, kind) {
  const ta = lineTA(c); if (!ta) return;
  const s = ta.selectionStart ?? ta.value.length, e = ta.selectionEnd ?? s, sel = ta.value.slice(s, e).trim();
  const put = (txt, caret) => { ta.value = ta.value.slice(0, s) + txt + ta.value.slice(e); ta.focus(); ta.setSelectionRange(caret ?? s + txt.length, caret ?? s + txt.length); ta.dispatchEvent(new Event("input", { bubbles: true })); };
  if (kind === "pause") { insertAtCursor(ta, "[pause 500ms]"); return; }
  if (kind === "slow" || kind === "fast") { put(`[${kind}]${sel || "text"}[/${kind}]`); return; }
  if (!sel) throw new Error("Select a word in the line first");
  if (kind === "teach") { teachWizard({ word: sel }); return; }
  const say = prompt(`Say “${sel}” like this (only in this line):`, sel);
  if (say) put(`[[${sel}|${say.replace(/[[\]|]/g, "")}]]`);
}
function takeSection(el, c, tk, i) {
  if (!tk) { el.innerHTML = `<p class="hint">Not generated yet. Press Generate or Cmd Enter.</p>`; return; }
  const ws = tk.warnings;
  el.innerHTML = `<div class="take-player row gap"></div><div class="meta qcrow" style="margin-top:8px"></div><ul class="warnlist"></ul>
    <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Takes (${c.takes.length})</summary><ul class="takes"></ul></details>`;
  const lv = (c.mode || "voice") === "voice" && S.voices.find(v => v.id === c.voice_id);
  if (lv) {
    const a = html(`<button class="btn ghost small asprev" title="Becomes ${esc(lv.name)}'s locked persona preview, with this line as its script"><i class="ph-light ph-push-pin"></i>Use as ${esc(lv.name)}'s preview</button>`);
    a.onclick = guard(async () => {
      if (!confirm(`Use this take (${secs1(tk.duration)}) as ${lv.name}'s persona preview? ${lv.preview_locked ? "It replaces the current locked preview." : "It replaces the current preview."} The preview is then locked.`)) return;
      await api(`/api/voices/${lv.id}/preview_from`, { method: "POST", body: { source: { take: { project: S.project.id, clip: c.id, take_id: tk.id } } } });
      await loadVoices(); toast(`${lv.name}'s preview is now this take (locked)`);
    });
    el.append(a);
  }
  const pl = player(tk.url, tk.duration, `line ${i + 1}`, { marks: (ws || []).map(w => w.t) });
  $(".take-player", el).append(pl, dlButtons(tk.url, clipName(c, i)));
  const q = tk.qc;
  $(".qcrow", el).innerHTML = (tk.stale ? `<span class="badge stale">stale, settings changed</span>` : "") +
    (q?.wer != null ? (q.flag ? `<span class="badge warn" title="Heard: ${esc(q.transcript)}">${Math.round(q.wer * 100)}% words off</span><button class="btn ghost small reseed">Retry, new seed</button>` : `<span class="badge done" title="Heard: ${esc(q.transcript)}">words match</span>`) : "") +
    (tk.lexicon?.length ? `<span class="badge lex"><i class="ph-light ph-ear"></i>${esc(tk.lexicon.join(", "))}</span>` : "") +
    (tk.notes || []).map(n => `<span class="hint">${esc(n)}</span>`).join("") + (tk.lexicon?.length ? `<button class="btn ghost small pc">Pronunciation check</button>` : "");
  const rs = $(".reseed", el); if (rs) rs.onclick = guard(() => retrySeed(c));
  const pc = $(".pc", el); if (pc) pc.onclick = guard(async e => {
    const btn_ = e.currentTarget; btn_.disabled = true;
    const out = html(`<p class="hint">Listening (loads the phoneme recognizer once, about 1.3 GB)</p>`); el.append(out);
    const r = await waitJob(await api("/api/pron_check", { method: "POST", body: { project: S.project.id, clip: c.id, take_id: tk.id } }));
    out.innerHTML = r.words.map(w => `${esc(w.word)}: <b>${Math.round(w.score * 100)}%</b> match, expected <span class="mono">/${esc(w.expected)}/</span>, heard <span class="mono">/${esc(w.heard)}/</span>`).join("<br>") + "<br>Approximate. Below about 60%, listen and re-roll the take.";
  });
  const paintW = list => {
    $(".warnlist", el).innerHTML = (list || []).map((w, k) => `<li><button data-k="${k}"><i class="ph-light ph-warning"></i>${esc(w.msg)}</button></li>`).join("");
    $$(".warnlist button", el).forEach(b => b.onclick = () => pl._seek(list[b.dataset.k].t));
  };
  if (ws) paintW(ws); else api("/api/quality", { method: "POST", body: { src: tk.url } }).then(r => { tk.warnings = r.warnings; paintW(r.warnings); lineChrome(c); }).catch(() => {});
  $(".takes", el).innerHTML = c.takes.map((x, k) => `<li class="${x.id === tk.id ? "on" : ""}"><label class="row gap grow"><input type="radio" name="tk-${c.id}" value="${x.id}" ${x.id === tk.id ? "checked" : ""}>
    Take ${k + 1}<span class="faint mono">${secs1(x.duration)}</span><span class="faint">${ENGINES[x.engine] || ""}</span>${x.draft ? `<span class="badge">draft</span>` : ""}${x.stale ? `<span class="badge stale">stale</span>` : ""}${x.qc?.flag ? `<span class="badge warn">words off</span>` : ""}</label>
    <button class="iconbtn danger tdel" data-t="${x.id}" aria-label="Delete take ${k + 1}"><i class="ph-light ph-trash"></i></button></li>`).join("");
  $$(".tdel", el).forEach(b => b.onclick = guard(async () => {
    const tid = b.dataset.t, was = c.active === tid;
    await api(`/api/projects/${S.project.id}/clips/${c.id}/takes/${tid}/delete`, { method: "POST", body: {} });
    S.undo.push({ label: "Delete take", pid: S.project.id, pname: S.project.name, take: { cid: c.id, tid, was } }); undoBtn();
    await refreshTakes(); S.timeline = null; lineChrome(c); renderInspector(); toast("Take deleted. Undo (Cmd Z) restores it");
  }));
  $$(".takes input", el).forEach(r => r.onchange = guard(async () => {
    await api(`/api/projects/${S.project.id}/clips/${c.id}/active`, { method: "POST", body: { take_id: r.value } });
    c.active = r.value; S.timeline = null; lineChrome(c); renderInspector();
  }));
}
const tcParse = s => { s = String(s || "").trim(); if (!s) return null; const p = s.split(":").map(Number); if (p.some(isNaN)) return NaN; return p.reduce((a, x) => a * 60 + x, 0); };
const tcFmt = t => t == null ? "" : `${pad2(Math.floor(t / 3600))}:${pad2(Math.floor(t / 60) % 60)}:${(t % 60).toFixed(3).padStart(6, "0")}`;
function timingSection(el, c) {
  el.innerHTML = `<div class="timing">
      <label>Slot length (s)<input class="field" type="number" min="0.2" step="0.1" data-t="target" placeholder="none"></label>
      <label>Gap after (ms)<input class="field" type="number" min="0" max="10000" step="50" data-t="gap_after" placeholder="project ${S.project.gap_ms ?? 400}"></label>
      <label>Start timecode<input class="field mono" data-t="start" placeholder="00:00:00.000"></label>
      <label>End timecode<input class="field mono" data-t="end" placeholder="sets the slot"></label>
      <label style="grid-column:1/-1">Chapter title (starts a chapter at this line)<input class="field" data-t="chapter" placeholder="none"></label></div>
    <div class="fitout"></div>`;
  const f = k => $(`[data-t="${k}"]`, el);
  f("target").value = c.target ?? ""; f("gap_after").value = c.gap_after ?? ""; f("chapter").value = c.chapter || "";
  f("start").value = tcFmt(c.start); f("end").value = c.start != null && c.target ? tcFmt(c.start + c.target) : "";
  const changed = () => { scheduleSave(); lineChrome(c); clearTimeout(changed._t); changed._t = setTimeout(() => loadMark(c), 300); S.timeline = null; };
  f("target").onchange = e => { c.target = e.target.value === "" ? null : Math.max(0.2, Number(e.target.value)); f("end").value = c.start != null && c.target ? tcFmt(c.start + c.target) : ""; changed(); };
  f("gap_after").onchange = e => { c.gap_after = e.target.value === "" ? null : Number(e.target.value); changed(); };
  f("chapter").onchange = e => { c.chapter = e.target.value.trim() || null; changed(); };
  f("start").onchange = e => { const t = tcParse(e.target.value); if (Number.isNaN(t)) { toast("Timecode like 00:01:02.500 or seconds", true); return; } c.start = t; e.target.value = tcFmt(t); changed(); };
  f("end").onchange = e => { const t = tcParse(e.target.value); if (!t || c.start == null || t <= c.start) { toast("Set a start first; end must be after it", true); return; } c.target = Math.round((t - c.start) * 1000) / 1000; f("target").value = c.target; changed(); };
  fitOut($(".fitout", el), c);
}
function fitOut(el, c) {
  const e = S.est[c.id], r = S.fit[c.id];
  const rows = [];
  if (e) rows.push(["Estimate", `~${e.est} s at ${e.cps} ${e.lang === "zh" ? "Chinese chars/s" : "chars/s"} (${e.basis === "voice" ? `this voice, ${e.n_takes} takes` : e.basis === "engine" ? "engine average" : "engine default"})`]);
  if (c.target && e?.fit) rows.push(["Before generating", `<span class="dot ${e.fit}"></span> ${FIT_WORD[e.fit]}`]);
  if (r) rows.push(["Trim", `${(r.trim_lead_s + r.trim_tail_s).toFixed(2)} s`], ["Pauses cut", `${r.pauses_cut_s} s (${r.pauses_cut})`], ["Speed factor", `${r.tempo}x${r.group_size > 1 ? `, shared by ${r.group_size} lines of ${esc(r.speaker)}` : ""}`], ["Result", `${r.out_s} s of ${r.target_s} s, ${r.class}`]);
  const red = c.target && (e?.fit === "wont_fit" || r?.class === "overflow");
  el.innerHTML = (rows.length ? `<dl class="fitbox">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>` : `<p class="hint">Set a slot to see whether the line fits.</p>`) +
    (red ? `<button class="btn ghost small shorten" style="margin-top:10px"><i class="ph-light ph-sparkle"></i>Shorten to fit</button><p class="hint">Gemma rewrites the line to fit; you review the change first.</p>` : "");
  const sb = $(".shorten", el); if (sb) sb.onclick = guard(e2 => shortenToFit(c, e2.currentTarget));
}
async function shortenToFit(c, btn) {
  const e = S.est[c.id]; if (!e || !c.target) return;
  const n = Math.max(8, Math.floor(e.chars * c.target / e.est * 0.92));
  btn.disabled = true; const old = btn.innerHTML; btn.innerHTML = `<i class="ph-light ph-spinner"></i>Rewriting`;
  try {
    const body = { text: c.text, target_chars: n };
    let r = await api("/api/shorten", { method: "POST", body }).catch(async err => {
      if (err.status !== 409 || !confirm(`${err.message}. Load Gemma now?`)) throw err;
      btn.innerHTML = `<i class="ph-light ph-spinner"></i>Loading Gemma, about a minute`;
      return api("/api/shorten", { method: "POST", body: { ...body, allow_load: true } });
    });
    const b = openModal(`<div class="modal-head"><h2>Shorten to fit</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
      <p class="hint">${c.text.length} to ${r.chars} characters (target ${n}) by ${esc(r.source)}. Review before accepting.</p>
      <div class="diffbox diff">${wordDiff(c.text, r.text)}</div><label class="lbl" for="shText">Edit if needed</label><textarea id="shText" class="field" rows="3"></textarea>
      <div class="row gap" style="margin-top:12px"><button class="btn primary ok"><i class="ph-light ph-check"></i>Accept</button><button class="btn ghost close2">Keep original</button></div>`);
    $("#shText", b).value = r.text;
    $(".ok", b).onclick = () => { c.text = $("#shText", b).value; const ta = lineTA(c); if (ta) { ta.value = c.text; ta.dispatchEvent(new Event("input", { bubbles: true })); } closeModal(); toast("Line shortened. Generate it again to hear it"); };
  } finally { btn.disabled = false; btn.innerHTML = old; }
}

/* Tune with AI: feedback on the active take -> validated parameter diff -> apply and regenerate (new take). */
function tuneBox(el, c) {
  const t = activeTake(c);
  if (!t) { el.innerHTML = `<p class="hint">Generate a take first.</p>`; return; }
  const seed = t.seed ?? t.params?.seed, pk = { qwen3: "qwen", dramabox: "db", omnivoice: "params" }[t.engine];
  el.innerHTML = `${seed != null && pk ? `<div class="row gap wrap" style="margin-bottom:10px"><span class="small faint">Take ${c.takes.indexOf(t) + 1} seed <span class="mono">${seed}</span></span><button class="btn ghost small pin">Use this take's seed</button></div>` : ""}
    <textarea class="field fb" rows="2" aria-label="What should change" placeholder="e.g. too fast, needs more breath, sounds robotic at the end, more sad"></textarea>
    <div class="row gap wrap" style="margin-top:8px"><button class="btn ghost small go"><i class="ph-light ph-sparkle"></i>Suggest changes</button><button class="btn ghost small an"><i class="ph-light ph-chart-line"></i>Analyze take</button></div>
    <div class="tout"></div>`;
  const out = $(".tout", el);
  const pin = $(".pin", el); if (pin) pin.onclick = guard(async () => { c[pk] = { ...(c[pk] || {}), seed }; await saveNow(false); renderInspector(); toast(`Seed ${seed} pinned. Clear the seed field to go back to random`); });
  const metrics = m => `<dl class="kv">${[["duration", m.duration + " s"], ["words/min", m.wpm], ["pauses", `${m.pauses} (${m.pause_total_s} s, longest ${m.longest_pause_s} s)`], ["pitch", m.median_pitch_hz ? m.median_pitch_hz + " Hz" : "n/a"], ["WER", m.wer != null ? Math.round(m.wer * 100) + "%" : "n/a"]].map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>${m.transcript ? `<p class="hint">Heard: “${esc(m.transcript)}”</p>` : ""}`;
  $(".an", el).onclick = guard(async e => { const btn_ = e.currentTarget; btn_.disabled = true; try { out.innerHTML = metrics(await api("/api/analyze", { method: "POST", body: { project: S.project.id, clip: c.id, take_id: t.id } })); } finally { btn_.disabled = false; } });
  $(".go", el).onclick = guard(async e => {
    const fb = $(".fb", el).value.trim(); if (!fb) throw new Error("Write what should change");
    const btn = e.currentTarget; btn.disabled = true; btn.innerHTML = `<i class="ph-light ph-spinner"></i>Thinking`;
    try {
      await saveNow(false);
      const r = await api(`/api/projects/${S.project.id}/clips/${c.id}/tune`, { method: "POST", body: { feedback: fb, take_id: t.id } });
      const rows = Object.entries(r.changes).map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="faint">${esc(r.current[k] ?? "default")}</td><td>to ${esc(v)}</td></tr>`).join("");
      const rev = ["revised_prompt", "revised_description", "revised_text"].filter(k => r[k]).map(k => `<span class="lbl">${k.replace("_", " ")}</span><div class="instruct-out">${esc(r[k])}</div>`).join("");
      out.innerHTML = `${metrics(r.metrics)}<p class="small">${esc(r.explanation)}</p>
        ${rows ? `<table class="diff"><tbody>${rows}</tbody></table>` : `<p class="hint">No parameter changes proposed.</p>`}${rev}
        ${r.rejected.length ? `<p class="hint">Rejected: ${esc(r.rejected.join("; "))}</p>` : ""}<p class="hint">via ${esc(r.source)}</p>
        <div class="row gap" style="margin-top:10px"><button class="btn primary small ap"><i class="ph-light ph-arrow-clockwise"></i>Apply and regenerate</button></div>`;
      $(".ap", out).onclick = guard(async () => {
        const k = { qwen3: "qwen", dramabox: "db", omnivoice: "params" }[r.engine];
        c.engine = r.engine; c[k] = { ...(c[k] || {}) };
        for (const [p, v] of Object.entries(r.changes)) { if (p === "emotion") c.emotion = v; else if (p === "speed") c.speed = v; else c[k][p] = v; }
        if (r.revised_prompt) c.db_prompt = r.revised_prompt;
        if (r.revised_description) c.instruct = r.revised_description;
        if (r.revised_text) { c.text = r.revised_text; const ta = lineTA(c); if (ta) ta.value = c.text; }
        await generateClip(c); renderInspector(); toast("Applied. Generating a new take (the old one stays for A/B)");
      });
    } finally { btn.disabled = false; btn.innerHTML = `<i class="ph-light ph-sparkle"></i>Suggest changes`; }
  });
}
async function directAll() {
  const b = openModal(`<div class="modal-head"><h2>Direct all lines</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <label class="lbl" for="daIntent">Intent or scene</label><input id="daIntent" class="field" placeholder="e.g. nostalgic, quiet at first, a tearful moment in the middle, hopeful ending">
    <div class="row gap" style="margin-top:12px"><button class="btn primary go"><i class="ph-light ph-sparkle"></i>Propose</button></div><div class="props" style="margin-top:14px"></div>`);
  $(".go", b).onclick = guard(async e => {
    const btn = e.currentTarget; btn.disabled = true; $(".props", b).innerHTML = `<p class="hint">Directing ${S.project.clips.length} lines (Gemma, about 8 tokens/s, may need to load first)</p>`;
    try {
      await saveNow(false);
      const r = await api(`/api/projects/${S.project.id}/direct_all`, { method: "POST", body: { intent: $("#daIntent", b).value } });
      $(".props", b).innerHTML = `<p class="hint">via ${esc(r.source)}. Review, untick what you don't want, then apply.</p>` + r.proposals.map(p => `<label class="prop"><input type="checkbox" checked data-c="${p.clip}"><span><b>${pad2(p.n)}</b> <span class="badge">${ENGINES[p.engine]}</span> <span class="tag">${esc(p.emotion)}</span>${p.fallback ? ` <span class="badge warn">rule-based</span>` : ""}<br><span class="small muted">${esc(p.prompt || p.note || "")}</span></span></label>`).join("") +
        `<div class="row gap" style="margin-top:12px"><button class="btn primary ap"><i class="ph-light ph-check"></i>Apply selected</button></div>`;
      $(".ap", b).onclick = guard(async () => {
        const on = new Set($$("input:checked", b).map(x => x.dataset.c));
        for (const p of r.proposals) {
          const c = S.project.clips.find(x => x.id === p.clip); if (!c || !on.has(p.clip)) continue;
          c.engine = p.engine; c.emotion = p.emotion;
          if (p.engine === "dramabox") { c.db_prompt = p.prompt; c.mode = "voice"; }
          if (p.engine === "qwen3" && !["voice", "design"].includes(c.mode)) c.mode = "voice";
        }
        await saveNow(); renderStudio(); closeModal(); toast(`Applied to ${on.size} lines`);
      });
    } finally { btn.disabled = false; }
  });
}

/* ---------------- export, project settings, video ---------------- */
const clipName = (c, i) => `${pad2(i + 1)}_${c.speaker || voiceName(c.voice_id)}_${(c.text || "").split(/\s+/).slice(0, 6).join(" ")}`;
function dlButtons(url, name) {
  const src = encodeURIComponent(url.split("?")[0]), n = encodeURIComponent(name || "");
  return html(`<span class="dl"><a class="iconbtn" href="/api/download?src=${src}&fmt=wav&name=${n}" download aria-label="Download WAV" title="Download WAV"><i class="ph-light ph-download-simple"></i></a><a class="chip mono" href="/api/download?src=${src}&fmt=mp3&kbps=192&name=${n}" download title="Download MP3 192 kbps">mp3</a></span>`);
}
async function download(url) {
  await saveNow(false);
  if (!S.project.clips.some(c => c.takes?.length)) throw new Error("Generate some lines first");
  toast("Preparing the export");
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  const skipped = r.headers.get("X-Skipped-Clips");
  if (skipped) toast(`Not in the export (no take yet): line ${skipped.split(",").join(", ")}`, true);
  const note = r.headers.get("X-Export-Note"); if (note) toast(note);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await r.blob());
  a.download = (r.headers.get("Content-Disposition") || "").match(/filename="?([^";]+)/)?.[1] || "export";
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
const EXPORTS = [
  ["wav", "Joined WAV", "ph-waveform"], ["mp3", "Joined MP3, with chapters", "ph-music-note"], ["m4a", "Joined M4A, with chapters", "ph-music-notes"],
  ["zip", "Lines as WAV files (ZIP)", "ph-file-zip"], ["zipmp3", "Lines as MP3 files (ZIP)", "ph-file-zip"], ["-"],
  ["srt", "Subtitles SRT", "ph-subtitles"], ["vtt", "Subtitles VTT", "ph-subtitles"], ["mp4", "Video MP4 with this voice-over", "ph-film-strip"], ["-"],
  ["loud", "Loudness report", "ph-gauge"]];
function exportMenu() {
  const m = $("#expMenu"), p = S.project, base = `/api/projects/${p.id}`;
  m.innerHTML = EXPORTS.map(([k, label, ic]) => k === "-" ? "<hr>" : `<button role="menuitem" data-x="${k}" ${k === "mp4" && !p.video ? "disabled" : ""}><i class="ph-light ${ic}"></i>${label}${k === "mp4" && !p.video ? `<span class="why">attach a video first</span>` : ""}</button>`).join("");
  $$("[data-x]", m).forEach(b => b.onclick = guard(async () => {
    closeMenus(); const k = b.dataset.x;
    if (k === "loud") return loudnessReport();
    const url = { wav: `${base}/export.wav`, mp3: `${base}/export.mp3`, m4a: `${base}/export.m4a`, zip: `${base}/export.zip?fmt=wav`, zipmp3: `${base}/export.zip?fmt=mp3`,
      srt: `${base}/export.srt`, vtt: `${base}/export.vtt`, mp4: `${base}/export.mp4` }[k];
    await download(url);
  }));
}
async function loudnessReport() {
  await saveNow(false);
  const b = openModal(`<div class="modal-head"><h2>Loudness</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div><div class="lr"><div class="skel" style="height:140px"></div></div>`);
  const r = await api(`/api/projects/${S.project.id}/loudness`);
  $(".lr", b).innerHTML = `<p class="hint">Target ${r.target} LUFS, true peak ceiling ${r.tp_ceiling} dBTP (two-pass loudnorm). The joined file is normalized again as a whole.</p>
    <table class="diff"><tbody><tr class="small faint"><td>Line</td><td>Engine</td><td>Before</td><td>After</td></tr>${r.clips.map(x => `<tr><td class="mono">${pad2(x.n)}</td><td>${ENGINES[x.engine] || ""}</td>
    <td class="mono">${x.before.lufs ?? "n/a"} LUFS, ${x.before.tp ?? "n/a"} dBTP</td><td class="mono">${x.after.lufs ?? "n/a"} LUFS, ${x.after.tp ?? "n/a"} dBTP</td></tr>`).join("")}</tbody></table>`;
}
function projectSettings() {
  const p = S.project;
  const b = openModal(`<div class="modal-head"><h2>Project settings</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <span class="lbl">Loudness target (applied to every take and the joined file, true peak -1 dBTP)</span>
    <div class="seg lufs"><button data-v="-14">-14 LUFS, streaming</button><button data-v="-16">-16, web video</button><button data-v="-19">-19, podcast</button><button data-v="-23">-23, broadcast</button></div>
    <div class="timing" style="margin-top:14px"><label>Default gap between lines (ms)<input class="field gap-ms" type="number" min="0" max="10000" step="50"></label>
      <label>Fit: slack in the slot goes<select class="select full place"><option value="after">after the line</option><option value="before">before the line</option><option value="centre">around the line</option></select></label></div>
    <label class="check"><input type="checkbox" class="rt"> Fill gaps with room tone (noise shaped like the quietest moments of the takes) instead of digital silence</label>
    <label class="lbl" for="rtDb">Room tone level trim <span class="mono rtv"></span></label><input id="rtDb" type="range" min="-20" max="12" step="1">
    <label class="check"><input type="checkbox" class="te"> Tighten edges at export (trim leading and trailing silence of every line)</label>
    <span class="lbl">Default language of lines (a line can override it)</span>
    <div class="seg plang" role="radiogroup" aria-label="Default language"><button data-v="auto">Auto, detect Chinese</button><button data-v="en">English</button><button data-v="zh" lang="zh">中文</button></div>
    <label class="check"><input type="checkbox" class="nm"> Normalize numbers, times, currency and abbreviations to words when generating (English lines only)</label><p class="hint nmex"></p>
    <div class="section"><span class="lbl">Background bed for the joined export (ducked about 15 dB under the voice)</span><div class="bedrow row gap wrap"></div>
      <label class="lbl" for="bedDb">Bed level, relative to the voice <span class="mono bdv"></span></label><input id="bedDb" type="range" min="-40" max="0" step="1"></div>
    <div class="section"><span class="lbl">Video</span><div class="vidrow row gap wrap"></div>
      <label class="check"><input type="checkbox" class="ko"> Keep the video's original audio, ducked under the voice</label></div>
    <div class="row gap" style="margin-top:16px"><button class="btn primary sv"><i class="ph-light ph-check"></i>Save</button><button class="btn ghost close2">Cancel</button></div>`);
  const st = Object.fromEntries(PSET.map(k => [k, p[k]]));
  st.lufs ??= -16; st.room_tone ??= true; st.room_tone_db ??= 0; st.fit_place ??= "after"; st.bed_db ??= -10;
  let gap = p.gap_ms ?? 400;
  seg($(".lufs", b), String(st.lufs), v => st.lufs = Number(v));
  seg($(".plang", b), st.lang || "auto", v => st.lang = v);
  $(".gap-ms", b).value = gap; $(".gap-ms", b).onchange = e => gap = Number(e.target.value) || 0;
  $(".place", b).value = st.fit_place; $(".place", b).onchange = e => st.fit_place = e.target.value;
  const chk = (sel, k) => { $(sel, b).checked = !!st[k]; $(sel, b).onchange = e => st[k] = e.target.checked; };
  chk(".rt", "room_tone"); chk(".te", "tighten_edges"); chk(".nm", "normalize"); chk(".ko", "keep_original");
  const rng = (sel, k, out, f) => { const r = $(sel, b); r.value = st[k]; const show = () => $(out, b).textContent = f(Number(r.value)); show(); r.oninput = () => { st[k] = Number(r.value); show(); }; };
  rng("#rtDb", "room_tone_db", ".rtv", v => `${v > 0 ? "+" : ""}${v} dB`); rng("#bedDb", "bed_db", ".bdv", v => `${v} dB`);
  api("/api/normalize", { method: "POST", body: { text: "It's $5.99 at 3:30 pm on the 21st, Dr. Lee said, in 1984." } }).then(r => $(".nmex", b).textContent = `Example: “It's $5.99 at 3:30 pm on the 21st, Dr. Lee said, in 1984.” is spoken as “${r.text}”`).catch(() => {});
  const bedRow = () => { const bd = S.project.bed; $(".bedrow", b).innerHTML = bd ? `<span class="tag"><i class="ph-light ph-music-notes"></i>${esc(bd.name)}, ${secs1(bd.duration)}, ${bd.lufs ?? "?"} LUFS</span><button class="btn ghost small danger rm">Remove</button>` : `<label class="btn ghost small"><i class="ph-light ph-upload-simple"></i>Upload music<input type="file" accept="audio/*" hidden></label><span class="hint">None. The bed loops and fades out at the end.</span>`;
    const inp = $("input[type=file]", $(".bedrow", b)); if (inp) inp.onchange = guard(async e => { const f = e.target.files[0]; if (!f) return; const fd = new FormData(); fd.append("file", f, f.name); toast("Uploading"); S.project.bed = await api(`/api/projects/${p.id}/bed`, { method: "POST", body: fd }); bedRow(); });
    const rm = $(".rm", $(".bedrow", b)); if (rm) rm.onclick = guard(async () => { if (!confirm(`Remove the music bed “${bd.name}”? Hush's copy of the file is deleted.`)) return; await api(`/api/projects/${p.id}/bed`, { method: "DELETE" }); delete S.project.bed; bedRow(); }); };
  const vidRow = () => { const v = S.project.video; $(".vidrow", b).innerHTML = v ? `<span class="tag"><i class="ph-light ph-film-strip"></i>${esc(v.name)}, ${secs1(v.duration)}, ${v.width}x${v.height} ${esc(v.codec)}</span><button class="btn ghost small danger rm">Detach</button>` : `<span class="hint">No video. Attach one from the Video button.</span>`;
    const rm = $(".rm", $(".vidrow", b)); if (rm) rm.onclick = guard(async () => { if (!confirm(`Detach the video “${v.name}”? Hush's copy of the file is deleted.`)) return; await api(`/api/projects/${p.id}/video`, { method: "DELETE" }); delete S.project.video; vidRow(); renderVideoPanel(); }); };
  bedRow(); vidRow();
  $(".sv", b).onclick = guard(async () => { Object.assign(S.project, st, { gap_ms: gap }); await saveNow(false); S.timeline = null; closeModal(); toast("Project settings saved"); refreshChrome(); loadMarks(); });
}
/* Video preview: muted video + the joined voice-over in sync; clip markers on a strip; selecting a line seeks. */
const VA = new Audio();
let videoOpen = false, vSync = null;
function renderVideoPanel() {
  const el = $("#videoPanel"), p = S.project;
  $("#videoBtn").setAttribute("aria-pressed", videoOpen);
  el.hidden = !videoOpen;
  if (!videoOpen) { VA.pause(); return; }
  if (!p.video) {
    el.innerHTML = `<div class="empty" style="grid-column:1/-1"><i class="ph-light ph-film-strip"></i>Attach a video to preview the voice-over against it (MP4, MOV, M4V or WebM, up to 1 GB). It stays on this Mac.
      <br><label class="btn primary small" style="margin-top:12px"><i class="ph-light ph-upload-simple"></i>Attach video<input type="file" accept=".mp4,.mov,.m4v,.webm,video/*" hidden></label><p class="err vErr"></p></div>`;
    $("input", el).onchange = guard(async e => {
      const f = e.target.files[0]; if (!f) return; const fd = new FormData(); fd.append("file", f, f.name);
      el.querySelector(".empty").insertAdjacentHTML("beforeend", `<p class="hint">Uploading ${esc(f.name)}</p>`);
      try { p.video = await api(`/api/projects/${p.id}/video`, { method: "POST", body: fd }); renderVideoPanel(); }
      catch (err) { $(".vErr", el).outerHTML = `<div class="err-inline">${esc(err.message)}</div>`; }
    });
    return;
  }
  el.innerHTML = `<div><video muted playsinline preload="metadata" src="/media/video/${encodeURIComponent(p.video.file)}"></video></div>
    <div><div class="row gap wrap"><button class="btn primary small vplay"><i class="ph-light ph-play"></i>Play with voice-over</button><span class="mono small vtime">0:00</span><span class="grow"></span>
      <button class="btn ghost small vbuild"><i class="ph-light ph-arrows-clockwise"></i>Rebuild voice-over</button></div>
      <div class="vstrip" aria-label="Timeline: click to seek"><span class="ph"></span></div>
      <p class="hint vstat">${esc(p.video.name)}, ${secs1(p.video.duration)}. The video plays muted; the voice-over is the joined export.</p></div>`;
  const v = $("video", el), strip = $(".vstrip", el), ph = $(".ph", strip);
  const total = () => Math.max(p.video.duration, S.timeline?.duration || 0);
  const drawStrip = () => {
    $$(".seg-clip", strip).forEach(x => x.remove());
    (S.timeline?.clips || []).forEach(x => strip.append(html(`<span class="seg-clip ${x.id === S.sel ? "sel" : ""}" data-id="${x.id}" style="left:${x.start / total() * 100}%;width:${Math.max(0.5, (x.end - x.start) / total() * 100)}%">${pad2(x.n)}</span>`)));
  };
  const build = async () => {
    $(".vstat", el).textContent = "Building the voice-over";
    const r = await api(`/api/projects/${p.id}/preview`);
    S.timeline = r.timeline; VA.src = r.url; drawStrip();
    $(".vstat", el).textContent = `${p.video.name}: video ${secs1(p.video.duration)}, voice-over ${secs1(r.timeline.duration)}, ${r.timeline.clips.length} lines.`;
  };
  const seekV = t => { v.currentTime = t; VA.currentTime = t; ph.style.transform = `translateX(${t / total() * strip.clientWidth}px)`; };
  el._seek = seekV;
  strip.onclick = e => { const id = e.target.closest(".seg-clip")?.dataset.id; if (id) { select(id, { scroll: true }); return; } seekV(e.offsetX / strip.clientWidth * total()); };
  $(".vbuild", el).onclick = guard(build);
  $(".vplay", el).onclick = guard(async () => {
    if (!S.timeline) await build();
    if (!v.paused) { v.pause(); VA.pause(); return; }
    VA.currentTime = v.currentTime; await v.play(); await VA.play();
  });
  v.onplay = () => { $(".vplay", el).innerHTML = `<i class="ph-light ph-pause"></i>Pause`; cancelAnimationFrame(vSync); (function loop() {
    if (Math.abs(VA.currentTime - v.currentTime) > 0.08 && !VA.paused) VA.currentTime = v.currentTime;
    $(".vtime", el).textContent = fmt(v.currentTime); ph.style.transform = `translateX(${v.currentTime / total() * strip.clientWidth}px)`;
    if (!v.paused) vSync = requestAnimationFrame(loop); })(); };
  v.onpause = () => { VA.pause(); $(".vplay", el).innerHTML = `<i class="ph-light ph-play"></i>Play with voice-over`; };
  v.onended = () => VA.pause();
  if (S.timeline) { VA.src || build(); drawStrip(); } else build().catch(e => $(".vstat", el).textContent = e.message);
}
function videoFollow(id) {
  const el = $("#videoPanel"); if (el.hidden || !S.timeline) return;
  const x = S.timeline.clips.find(c => c.id === id); if (x && el._seek) el._seek(x.slot_start);
  $$(".seg-clip", el).forEach(s => s.classList.toggle("sel", s.dataset.id === id));
}

function initStudio() {
  $("#passage").oninput = previewSplit;
  $("#cleanBtn").onclick = guard(cleanDialog);
  $("#scriptFile").onchange = guard(async e => {
    const f = e.target.files[0]; if (!f) return; e.target.value = "";
    let text;
    if (/\.docx$/i.test(f.name)) { const fd = new FormData(); fd.append("file", f, f.name); text = (await api("/api/script/docx", { method: "POST", body: fd })).text; }
    else { if (f.size > 5e6) throw new Error("Script too large (max 5 MB)"); text = await f.text(); }
    $("#passage").value = text; S.newName = f.name.replace(/\.[^.]+$/, "");
    previewSplit(); toast(`Loaded ${f.name}`);
  });
  $("#projName").oninput = e => { if (S.project) { S.project.name = e.target.value; scheduleSave(); } };
  const create = gen => guard(async () => {
    const passage = $("#passage").value;
    if (!passage.trim()) throw new Error("Paste a script first");
    const voice_id = $("#composerVoice")?.value || S.composerVoice, speakers = S.composerSpeakers || {};
    if (!S.project) {
      const p = await api("/api/projects", { method: "POST", body: { name: S.newName || passage.trim().split(/\s+/).slice(0, 5).join(" ").replace(/^#\s*/, "").slice(0, 60) || "Untitled project", passage, split_mode: S.splitMode, voice_id, speakers } });
      S.newName = null;
      await openProject(p.id);
    } else {
      const r = await api("/api/split", { method: "POST", body: { text: passage, mode: S.splitMode } });
      if (S.project.clips.some(c => c.text?.trim()) && !confirm(`Replace all ${S.project.clips.length} lines with the new script? Existing takes stay in History. Undo (Cmd Z) brings the old lines back.`)) return;
      const names = [...new Set(r.speakers || [])].filter(Boolean);
      const u = pushUndo("Replace lines", () => {
        S.project.speakers = Object.fromEntries(names.map(n => [n, speakers[n] || voice_id]));
        Object.assign(S.project, { passage, split_mode: S.splitMode, clips: r.parts.map((text, i) => { const sp = r.speakers?.[i] || null;
          return { text, speaker: sp, voice_id: sp ? S.project.speakers[sp] : voice_id, engine: S.meta.default_engine, mode: "voice", chapter: r.chapters?.[i] || null, start: r.starts?.[i] ?? null, target: r.targets?.[i] ?? null }; }) });
      });
      await saveNow(); u.added = S.project.clips.map(c => c.id);  // new lines get their ids from the server; undo removes them
      S.sel = S.project.clips[0]?.id; renderStudio();
    }
    if (gen) await planDialog("all");
  });
  $("#doSplit").onclick = create(false); $("#doSplitGen").onclick = create(true);
  $("#addClip").onclick = guard(async () => {
    const last = S.project.clips.at(-1) || {};
    S.project.clips.push({ text: "", engine: last.engine || S.meta.default_engine, mode: last.mode || "voice", voice_id: last.voice_id, speaker: last.speaker || null });
    await saveNow(); S.sel = S.project.clips.at(-1).id; renderStudio();
    lineTA(S.project.clips.at(-1))?.focus();
  });
  $("#genAll").onclick = guard(() => planDialog("all"));
  $("#undoBtn").onclick = guard(undo);
  $("#projNotes").oninput = e => { notesCount(); if (S.project) { S.project.notes = e.target.value; scheduleSave(); } };
  $("#genStale").onclick = guard(() => planDialog("stale"));
  $("#fitAll").onclick = guard(fitAll);
  $("#expBtn").onclick = e => { e.stopPropagation(); exportMenu(); toggleMenu("#expMenu", e.currentTarget); };
  $("#moreBtn").onclick = e => { e.stopPropagation(); toggleMenu("#moreMenu", e.currentTarget); };
  $("#videoBtn").onclick = () => { videoOpen = !videoOpen; renderVideoPanel(); };
  $$("#moreMenu [data-act]").forEach(b => b.onclick = guard(async () => {
    closeMenus(); const a = b.dataset.act;
    if (a === "settings") projectSettings();
    if (a === "direct") await directAll();
    if (a === "resplit") showComposer(S.project);
    if (a === "new") { await flushSave(); localStorage.removeItem("lastProject"); showComposer(null); $("#passage").focus(); }
    if (a === "delete") {
      if (!confirm(`Delete project “${S.project.name}”? Its takes stay in outputs; its video, music bed and joined exports are removed.`)) return;
      dropSave(S.project.id); await api(`/api/projects/${S.project.id}`, { method: "DELETE" }); localStorage.removeItem("lastProject"); showComposer(null);
    }
  }));
}
function toggleMenu(sel, btn) {
  const m = $(sel), open = m.hidden;
  closeMenus();
  m.hidden = !open; btn.setAttribute("aria-expanded", open);
  if (open) m.querySelector("button:not([disabled])")?.focus();
}
function closeMenus() { $$(".menu").forEach(m => m.hidden = true); $$("[aria-haspopup]").forEach(b => b.setAttribute("aria-expanded", "false")); }
document.addEventListener("click", e => { if (!e.target.closest(".menu")) closeMenus(); });
/* ---------------- Voices ---------------- */
async function loadVoices() { S.voices = await api("/api/voices"); }
const hue = s => [...s].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7) % 360;
function renderVoices() {
  const f = S.voiceFilter || "all", grid = $("#voiceGrid"), vf = S.vf ||= { q: "", engine: "", persona: new Set(), tags: new Set() };
  const bar = $("#voiceBar");
  const allTags = [...new Set(S.voices.flatMap(v => v.tags || []))].sort((a, b) => S.voices.filter(v => v.tags?.includes(b)).length - S.voices.filter(v => v.tags?.includes(a)).length).slice(0, 14);
  if (bar && !bar.dataset.ready) {
    bar.dataset.ready = "1";
    bar.innerHTML = `<label class="sr" for="voiceSearch">Search voices</label><input id="voiceSearch" class="field search" placeholder="Search name, description, tags">
      <label class="sr" for="voiceEngine">Engine</label><select id="voiceEngine" class="select"><option value="">All engines</option>${Object.entries(ENGINES).map(([k, n]) => `<option value="${k}">${n}</option>`).join("")}</select>
      <div class="chips" role="group" aria-label="Persona">${PERSONAS.map(p => `<button type="button" class="chip" data-pf="${p.id}" aria-pressed="false"><span lang="zh">${p.zh}</span> ${p.label}</button>`).join("")}</div>
      <div class="chips tagf" role="group" aria-label="Tags"></div>`;
    $("#voiceSearch").oninput = e => { vf.q = e.target.value.trim().toLowerCase(); renderVoices(); };
    $("#voiceEngine").onchange = e => { vf.engine = e.target.value; renderVoices(); };
    $$("[data-pf]", bar).forEach(b => b.onclick = () => { vf.persona.has(b.dataset.pf) ? vf.persona.delete(b.dataset.pf) : vf.persona.add(b.dataset.pf); b.setAttribute("aria-pressed", vf.persona.has(b.dataset.pf)); renderVoices(); });
  }
  if (bar) {
    $(".tagf", bar).innerHTML = allTags.map(t => `<button type="button" class="chip" data-tf="${esc(t)}" aria-pressed="${vf.tags.has(t)}">${esc(t)}</button>`).join("");
    $$("[data-tf]", bar).forEach(b => b.onclick = () => { const t = b.dataset.tf; vf.tags.has(t) ? vf.tags.delete(t) : vf.tags.add(t); renderVoices(); });
  }
  const vs = S.voices.filter(v => (f === "all" || (v.gender || "female") === f)
    && (!vf.engine || (v.default_engine || "omnivoice") === vf.engine)
    && [...vf.persona].every(p => personaOf(v).includes(p))
    && [...vf.tags].every(t => (v.tags || []).includes(t))
    && (!vf.q || [v.name, v.description, v.qwen3_description, ...(v.tags || [])].join(" ").toLowerCase().includes(vf.q)))
    .sort((a, b) => (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0));
  grid.innerHTML = vs.length ? "" : `<div class="empty" style="grid-column:1/-1"><i class="ph-light ph-user-sound"></i>${S.voices.length ? "No voice matches these filters." : "No voices yet. Design one, or upload 5 to 15 seconds of speech."}<br><a class="btn primary small" href="#voices/create"><i class="ph-light ph-plus"></i>Create voice</a></div>`;
  vs.forEach(v => {
    const h = hue(v.id), long = (v.preview_duration || 0) > 6, ps = personaOf(v);
    const card = html(`<article class="vcard card ${long ? "wide" : ""}" tabindex="0" aria-label="${esc(v.name)} voice, press space to play preview">
      <div class="top"><span class="avatar tag cat-${h % 4 + 1}" aria-hidden="true">${esc((v.name || "?")[0].toUpperCase())}</span>
        <div class="grow"><div class="name">${esc(v.name)}${ps.map(p => ` <span class="tag persona" title="${esc(PERSONAS.find(x => x.id === p)?.label)}"><span lang="zh">${PERSONAS.find(x => x.id === p)?.zh}</span></span>`).join("")}</div><div class="small faint mono">${esc(v.origin || "")}, ${esc(ENGINES[v.default_engine] || "OmniVoice")}, ${v.ref_duration?.toFixed(1) ?? "?"} s ref</div></div>
        <button class="iconbtn fav" aria-pressed="${!!v.favorite}" aria-label="${v.favorite ? "Unpin" : "Pin"} ${esc(v.name)} as favourite" title="Favourite, pinned first"><i class="ph-light ph-star${v.favorite ? " on" : ""}"></i></button></div>
      ${v.persona ? `<div class="persona-line">${esc(v.persona)}</div>` : ""}
      <div class="desc">${esc(v.description || v.instruct || "")}</div>
      ${v.backstory ? `<details class="pv-script"><summary><i class="ph-light ph-caret-right"></i>Backstory</summary><p>${esc(v.backstory)}</p></details>` : ""}
      <div class="pv"></div>
      <div class="foot"><div class="tags grow">${(v.tags || []).map(t => `<span class="tag">${esc(t)}</span>`).join("")}</div>
        <button class="iconbtn var" aria-label="Make a variant of ${esc(v.name)}" title="Make a variant (opens the designer)"><i class="ph-light ph-git-fork"></i></button>
        <button class="iconbtn edit" aria-label="Edit ${esc(v.name)}"><i class="ph-light ph-sliders-horizontal"></i></button>
        <button class="iconbtn dup" aria-label="Duplicate ${esc(v.name)}"><i class="ph-light ph-copy"></i></button>
        <button class="iconbtn danger del" aria-label="Delete ${esc(v.name)}"><i class="ph-light ph-trash"></i></button></div></article>`);
    const pv = $(".pv", card);
    if (v.preview_url) {
      pv.append(player(v.preview_url, v.preview_duration, v.name + " preview", { elapsed: true }));
      if (v.preview_locked || long) pv.append(html(`<div class="pv-meta"><span class="badge lex">${v.preview_locked ? `<i class="ph-light ph-lock-simple"></i>Persona preview` : "Long preview"}, ${secs1(v.preview_duration)}</span></div>`));
      const script = v.preview_text || (long ? v.ref_text : "");
      if (script) pv.append(html(`<details class="pv-script"><summary><i class="ph-light ph-caret-right"></i>Script</summary><p>${esc(script)}</p></details>`));
    } else pv.innerHTML = `<span class="small faint">${v.ready ? "No preview" : "Building…"}</span>`;
    card.onkeydown = e => { if (e.target === card && (e.key === " " || e.key === "Enter")) { e.preventDefault(); v.preview_url && toggle(v.preview_url, $(".player", card)); } };
    $(".fav", card).onclick = guard(async () => { await api(`/api/voices/${v.id}`, { method: "PATCH", body: { favorite: !v.favorite } }); await loadVoices(); renderVoices(); });
    $(".var", card).onclick = () => variantDesigner(v);
    $(".edit", card).onclick = () => editVoice(v.id);
    $(".dup", card).onclick = guard(async () => { const n = await api(`/api/voices/${v.id}/duplicate`, { method: "POST", body: {} }); await loadVoices(); renderVoices(); editVoice(n.id); toast("Copy created, change its attributes and re-roll the reference"); });
    $(".del", card).onclick = guard(async () => { if (!confirm(`Delete voice “${v.name}”? This removes its reference and clone prompt.`)) return; await api(`/api/voices/${v.id}`, { method: "DELETE" }); await loadVoices(); renderVoices(); });
    grid.append(card);
  });
}
/* Persona archetypes of a voice: its saved designer selection, else its tags. */
const PERSONAS = [{ id: "mature", label: "Mature", zh: "成熟" }, { id: "noble", label: "Noble lady", zh: "贵妇" }, { id: "onee", label: "Onee-san", zh: "御姐" }];
const PTAG = { mature: "mature", "成熟": "mature", noble: "noble", "noble lady": "noble", "贵妇": "noble", onee: "onee", "onee-san": "onee", "御姐": "onee" };
const personaOf = v => v.persona_attrs?.archetypes?.length ? v.persona_attrs.archetypes : [...new Set((v.tags || []).map(t => PTAG[t.toLowerCase()]).filter(Boolean))];

/* ---------------- Voice designer (Qwen3 /design with persona chips) ---------------- */
const DZ = { age: "Age", pitch: "Pitch", pace: "Pace", texture: "Texture", attitude: "Attitude", accent: "Accent" };
const MULTI = new Set(["archetypes", "texture", "attitude"]);
function variantDesigner(v) {
  const sel = { archetypes: personaOf(v), texture: [], attitude: [], ...(v.persona_attrs || {}) };
  S.dz = { sel, persona: v.persona || "", backstory: v.backstory || "", dlang: /[一-鿿]/.test(v.qwen3_description || "") ? "zh" : "en", desc: v.qwen3_description || v.description || "", edited: true,
    script: v.preview_text || v.ref_text || "", name: `${v.name} variant`, tags: (v.tags || []).join(", "), from: v.id, n: 3 };
  S.createMode = "describe"; location.hash = "voices/create"; renderCreate();
  toast(`Designer opened from ${v.name}. Change chips or the description, then audition`);
}
function renderDesigner(L, R) {
  const st = S.dz ||= { sel: { archetypes: [], texture: [], attitude: [] }, dlang: "en", desc: "", edited: false, script: "", name: "", tags: "", n: 3 };
  const O = S.designOpts;
  if (!O) { L.innerHTML = skel(1, 400); api("/api/designer/options").then(o => { S.designOpts = o; renderDesigner(L, R); }).catch(e => toast(e.message, true)); return; }
  const chip = (g, id, label) => `<button type="button" class="chip" data-g="${g}" data-v="${esc(id)}" aria-pressed="${MULTI.has(g) ? (st.sel[g] || []).includes(id) : st.sel[g] === id}">${label}</button>`;
  L.innerHTML = `<h2>Design a persona${st.from ? ` <span class="small faint">variant of ${esc(voiceName(st.from))}</span>` : ""}</h2>
    <span class="lbl" id="dzA">Persona <span class="faint">: combine freely</span></span><div class="chips persona-chips" role="group" aria-labelledby="dzA">${O.archetypes.map(a => chip("archetypes", a.id, `<span lang="zh" class="zh">${a.zh}</span>${esc(a.label)}`)).join("")}</div>
    ${Object.entries(DZ).map(([g, t]) => `<span class="lbl" id="dz-${g}">${t}${MULTI.has(g) ? ` <span class="faint">: pick any</span>` : ""}</span><div class="chips" role="group" aria-labelledby="dz-${g}">${O[g].map(x => chip(g, x, esc(x))).join("")}</div>`).join("")}
    <p class="hint">All personas are adults. A chip left empty uses the persona's own default.</p>
    <ul class="dz-warn" role="status" aria-live="polite"></ul>
    <div class="row gap wrap" style="margin-top:14px;align-items:center"><span class="lbl" style="margin:0">Description</span><div class="seg dl" role="radiogroup" aria-label="Description language"><button data-v="en">English</button><button data-v="zh">中文</button></div><span class="grow"></span><button class="btn ghost small reset" ${st.edited ? "" : "hidden"}><i class="ph-light ph-arrow-counter-clockwise"></i>Back to chips</button></div>
    <label class="sr" for="dzDesc">Voice description</label><textarea id="dzDesc" class="field" rows="5"></textarea>
    <p class="hint dz-ed"></p>
    <div class="row gap wrap" style="margin-top:14px;align-items:center"><label class="lbl" for="dzScript" style="margin:0">Audition script</label><span class="grow"></span><div class="seg sl" role="radiogroup" aria-label="Script language"><button data-v="en">English</button><button data-v="zh">中文</button></div><button class="btn ghost small starter"><i class="ph-light ph-text-aa"></i>Persona starter</button></div>
    <textarea id="dzScript" class="field" rows="3"></textarea>
    <label class="lbl" for="dzPersona">Persona <span class="faint">: one-line role</span></label><input id="dzPersona" class="field" maxlength="120" placeholder="e.g. CEO in full control">
    <div class="row gap wrap" style="margin-top:14px;align-items:center"><label class="lbl" for="dzBack" style="margin:0">Backstory <span class="faint">: context for the AI director</span></label><span class="grow"></span><button class="btn ghost small wb"><i class="ph-light ph-sparkle"></i>Write backstory</button></div>
    <textarea id="dzBack" class="field" rows="3" maxlength="2000" placeholder="Age, job, where she is from, temperament, how she talks, quirks"></textarea>
    <div class="timing" style="margin-top:6px"><label>Name<input id="cName" class="field" placeholder="e.g. Vivienne"></label><label>Tags<input id="cTags" class="field" placeholder="mature, commanding"></label>
      <label>Candidates<input id="dzN" class="field num" type="number" min="1" max="4"></label><label>Seed <span class="faint">(optional)</span><input id="cSeed" class="field num" type="number"></label></div>
    <div class="row" style="margin-top:18px"><button class="btn primary go">Audition <span class="ic"><i class="ph-light ph-dice-five"></i></span></button></div>`;
  const desc = $("#dzDesc"), script = $("#dzScript");
  desc.value = st.desc; script.value = st.script; $("#cName").value = st.name; $("#cTags").value = st.tags; $("#dzN").value = st.n || 3;
  $("#cName").oninput = e => st.name = e.target.value; $("#cTags").oninput = e => st.tags = e.target.value; $("#dzN").oninput = e => st.n = Number(e.target.value) || 3;
  $("#dzPersona").value = st.persona || ""; $("#dzBack").value = st.backstory || "";
  $("#dzPersona").oninput = e => st.persona = e.target.value; $("#dzBack").oninput = e => st.backstory = e.target.value;
  $(".wb", L).onclick = guard(async e => {
    const btn = e.currentTarget, body = { selection: st.sel, name: st.name, persona: st.persona };
    btn.disabled = true;
    try {
      const r = await api("/api/director/backstory", { method: "POST", body }).catch(async err => {
        if (err.status !== 409 || !confirm(`${err.message}. Load Gemma now?`)) throw err;
        toast("Loading Gemma, about a minute"); return api("/api/director/backstory", { method: "POST", body: { ...body, allow_load: true } });
      });
      st.backstory = $("#dzBack").value = r.backstory; if (!st.persona && r.persona) st.persona = $("#dzPersona").value = r.persona;
      toast(`Backstory by ${r.source}. Edit freely`);
    } finally { btn.disabled = false; }
  });
  const edNote = () => { $(".dz-ed", L).textContent = st.edited ? "Edited by hand: chips no longer rewrite it (Back to chips restores the composed text)." : "Composed from the chips. Edit freely."; $(".reset", L).hidden = !st.edited; };
  let composeT = null;
  const compose = (starter = false) => { clearTimeout(composeT); composeT = setTimeout(guard(async () => {
    const r = await api("/api/designer/compose", { method: "POST", body: { selection: st.sel, lang: st.dlang, script_lang: st.slang || "en" } });
    st.composed = r; $(".dz-warn", L).innerHTML = r.warnings.map(w => `<li><i class="ph-light ph-warning"></i>${esc(w)}</li>`).join("");
    if (!st.edited) { st.desc = desc.value = r.text; }
    if (starter || !st.script) { st.script = script.value = r.starter.text; }
    edNote();
  }), 120); };
  $$("[data-g]", L).forEach(b => b.onclick = () => {
    const g = b.dataset.g, v = b.dataset.v;
    if (MULTI.has(g)) { const a = st.sel[g] ||= []; a.includes(v) ? a.splice(a.indexOf(v), 1) : a.push(v); }
    else st.sel[g] = st.sel[g] === v ? null : v;
    $$(`[data-g="${g}"]`, L).forEach(x => x.setAttribute("aria-pressed", MULTI.has(g) ? st.sel[g].includes(x.dataset.v) : st.sel[g] === x.dataset.v));
    compose();
  });
  seg($(".dl", L), st.dlang, v => { st.dlang = v; compose(); });
  seg($(".sl", L), st.slang || "en", v => { st.slang = v; compose(true); });
  desc.oninput = () => { st.desc = desc.value; st.edited = true; edNote(); };
  script.oninput = () => st.script = script.value;
  $(".reset", L).onclick = () => { st.edited = false; compose(); };
  $(".starter", L).onclick = () => compose(true);
  edNote(); compose();
  if (!st.result) R.innerHTML = `<h2>Candidates appear here</h2><p class="empty">Each candidate is a new voice from your description, reading the audition script, with its measured pitch, range, pace and opening.</p>`;
  else designerResults(R, st);
  $(".go", L).onclick = guard(async e => {
    if (!st.desc.trim()) throw new Error("Pick a persona chip or write a description first");
    if (!st.script.trim()) throw new Error("Write an audition script first");
    const btn = e.currentTarget; btn.disabled = true;
    try {
      R.innerHTML = `<h2>Auditioning ${st.n || 3} candidates…</h2><p class="hint status" role="status"></p>`;
      const job = await api("/api/designer/audition", { method: "POST", body: { instruct: st.desc, text: st.script, n: st.n || 3, seed: $("#cSeed").value || null } });
      track(job, j => { const h = $(".status", R); if (h && j.status !== "done") h.textContent = j.phase || j.status; });
      st.result = await waitJob(job); st.result.selection = JSON.parse(JSON.stringify(st.sel));
      designerResults(R, st);
    } finally { btn.disabled = false; }
  });
}
const mRow = m => m ? [["Median pitch", m.median_hz ? `${m.median_hz} Hz` : "n/a"], ["Pitch range", m.range_st != null ? `${m.range_st} st (${m.p10_hz} to ${m.p90_hz} Hz)` : "n/a"],
  ["Speaking rate", m.rate ? `${m.rate} ${m.rate_unit}` : "n/a"], ["Opening slope", m.slope_st_s != null ? `${m.slope_st_s > 0 ? "+" : ""}${m.slope_st_s} st/s` : "n/a"]] : [];
function designerResults(R, st) {
  const r = st.result;
  R.innerHTML = `<div class="row gap wrap" style="align-items:center"><h2 style="margin:0">Candidates</h2><span class="grow"></span>
      <label class="sr" for="dzCmp">Compare with a library voice</label><select id="dzCmp" class="select"><option value="">Compare with…</option>${S.voices.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")}</select></div>
    <div class="cmp"></div><div class="dz-cands"></div>
    <p class="hint">Opening slope = pitch movement over the first two seconds; a falling opening reads as a command. Save keeps the whole take as the voice's persona preview; a take over ${r.ref_max_s || 20} s is cut at a pause for the reference.</p>`;
  const cmp = $(".cmp", R);
  $("#dzCmp").value = st.cmp || "";
  const drawCmp = async () => { if (!st.cmp) { cmp.innerHTML = ""; return; } const m = await api(`/api/voices/${st.cmp}/metrics`); cmp.innerHTML = `<div class="cand-card ref"><div class="row gap"><b>${esc(m.name)}</b><span class="small faint">library voice, ${esc(m.source)}</span></div>${metricsTable(m)}<p class="small">${esc(m.reading)}</p></div>`; };
  $("#dzCmp").onchange = guard(async e => { st.cmp = e.target.value; await drawCmp(); });
  drawCmp().catch(() => {});
  const list = $(".dz-cands", R);
  r.candidates.forEach((c, i) => {
    const el = html(`<div class="cand-card"><div class="row gap" style="align-items:center"><b>Candidate ${i + 1}</b>${c.semitones ? `<span class="badge">${c.semitones} st</span>` : ""}<span class="small faint mono">${c.seed != null ? `seed ${c.seed}` : ""}</span>${c.duration > (r.ref_max_s || 20) ? `<span class="badge warn">${secs1(c.duration)}, reference will be cut</span>` : ""}</div>
      <div class="pl"></div>${metricsTable(c.metrics)}<p class="small reading">${esc(c.metrics?.reading || "")}</p>
      <div class="row gap wrap" style="margin-top:8px"><button class="btn primary small save"><i class="ph-light ph-floppy-disk"></i>Save as voice</button>
        <label class="sr" for="pz${i}">Lower pitch by</label><select id="pz${i}" class="select st"><option value="0.5">0.5 st</option><option value="1" selected>1 st</option><option value="1.5">1.5 st</option><option value="2">2 st</option></select><button class="btn ghost small low"><i class="ph-light ph-arrow-down"></i>Lower pitch</button></div>
      <p class="hint">Lowering moves the formants too: past 2 semitones it sounds artificial.</p></div>`);
    $(".pl", el).append(player(c.url, c.duration, `candidate ${i + 1}`, { elapsed: true }));
    $(".low", el).onclick = guard(async e => {
      const btn_ = e.currentTarget; btn_.disabled = true;
      try { const n = await api("/api/designer/pitch", { method: "POST", body: { token: c.token, semitones: Number($(".st", el).value), text: r.text } });
        r.candidates.splice(i + 1, 0, { ...n, seed: c.seed }); designerResults(R, st); toast(`Added a copy ${Math.abs(n.semitones)} st lower`); }
      finally { btn_.disabled = false; }
    });
    $(".save", el).onclick = () => saveDesigned(st, c);
    list.append(el);
  });
}
const metricsTable = m => `<dl class="kv mx">${mRow(m).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
function saveDesigned(st, c) {
  const r = st.result, long = c.duration > (r.ref_max_s || 20);
  const b = openModal(`<div class="modal-head"><h2>Save as voice</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <label class="lbl" for="svName">Name</label><input id="svName" class="field">
    <label class="check"><input type="checkbox" class="pp" checked> Keep this whole take as the locked persona preview (${secs1(c.duration)})</label>
    <p class="hint">${long ? `The take is longer than ${r.ref_max_s || 20} s: the reference is cut at a pause below that, with a matching transcript. ` : ""}The preview is never regenerated automatically; only Replace preview, with a confirm, overwrites it.</p>
    <div class="row gap" style="margin-top:14px"><button class="btn primary ok"><i class="ph-light ph-check"></i>Save</button><button class="btn ghost close2">Cancel</button></div><div class="out"></div>`);
  $("#svName", b).value = st.name || "New voice";
  $(".close2", b).onclick = closeModal;
  $(".ok", b).onclick = guard(async e => {
    const btn_ = e.currentTarget; btn_.disabled = true;
    try {
    const en = await api("/api/designer/compose", { method: "POST", body: { selection: r.selection, lang: "en" } });
    const job = await api("/api/voices", { method: "POST", body: { name: $("#svName", b).value || "New voice", gender: "female", tags: st.tags,
      description: r.selection.archetypes?.length || Object.values(r.selection).some(x => x?.length) ? en.text : (st.dlang === "en" ? r.instruct : ""), qwen3_description: r.instruct,
      default_engine: "qwen3", persona_attrs: r.selection, persona: st.persona || "", backstory: st.backstory || "", persona_preview: $(".pp", b).checked, preview_line: r.text, ref_text: r.text, lang: /[一-鿿]/.test(r.text) ? "zh" : "en",
      origin: "designed", source: { candidate: c.token } } });
    $(".out", b).innerHTML = `<p class="hint" role="status">Building the voice (clone prompt${long ? ", trimming the reference" : ""})…</p>`;
    const v = await waitJob(job);
    await loadVoices(); closeModal(); toast(`${v.name} joined your library${v.trimmed ? `, reference cut at ${v.trimmed.cut_s} s of ${v.trimmed.full_s} s` : ""}`);
    location.hash = "voices";
    } catch (err) { btn_.disabled = false; $(".out", b).innerHTML = ""; throw err; }
  });
}
async function editVoice(id) {
  const v = await api(`/api/voices/${id}`);
  const m = $("#modal"), b = $("#modalBody");
  b.innerHTML = `<div class="row"><span class="eyebrow">Customize voice</span><span class="grow"></span><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <h2>${esc(v.name)}</h2>
    <label class="lbl" for="vName">Name</label><input id="vName" class="field">
    <span class="lbl">Gender</span><div class="seg g"><button data-v="female">Female</button><button data-v="male">Male</button></div>
    <label class="lbl" for="vDesc">Description <span class="faint">: used as the DramaBox speaker description</span></label><textarea id="vDesc" class="field" rows="2"></textarea>
    <label class="lbl" for="vQd">Qwen3 description <span class="faint">: used to re-roll the reference</span></label><textarea id="vQd" class="field" rows="3"></textarea>
    <label class="lbl" for="vPersona">Persona <span class="faint">: one-line role, added to the DramaBox speaker description</span></label><input id="vPersona" class="field" maxlength="120">
    <label class="lbl" for="vBack">Backstory <span class="faint">: context for the AI director, never spoken</span></label><textarea id="vBack" class="field" rows="4" maxlength="2000"></textarea>
    <label class="lbl" for="vPt">Preview script <span class="faint">: the exact words of the preview</span></label><textarea id="vPt" class="field" rows="2" maxlength="2000"></textarea>${v.preview_locked ? `<p class="hint">The preview is locked: editing this script does not change its audio, which stays the same unless you Replace preview.</p>` : ""}
    <label class="lbl" for="vTags">Tags (comma separated)</label><input id="vTags" class="field">
    <span class="lbl">Default engine <span class="faint">: renders the preview</span></span><div class="seg de"><button data-v="qwen3">Qwen3</button><button data-v="omnivoice">OmniVoice</button></div>
    <label class="lbl" for="vSpeed">OmniVoice default speed <span class="mono faint sv"></span></label><input id="vSpeed" type="range" min="0.5" max="2" step="0.05">
    <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Default style + finish <span class="faint">: clips with this voice inherit these, and can override</span></summary>
      <span class="lbl">Style</span><div class="vst"></div><span class="lbl">Finish</span><div class="vfi"></div></details>
    <div class="row gap" style="margin-top:16px"><button class="btn primary save">Save <span class="ic"><i class="ph-light ph-check"></i></span></button><button class="btn ghost prev"><i class="ph-light ph-arrows-clockwise"></i>${v.preview_locked ? "Replace preview" : "Regenerate preview"}</button></div>
    ${v.preview_locked ? `<p class="hint"><i class="ph-light ph-lock-simple"></i> Locked persona preview (${secs1(v.preview_duration)}). It is never regenerated automatically; Replace preview overwrites it with a short generated line.</p>` : ""}
    <div class="section"><span class="lbl">Preview</span><div class="pp"></div>${v.preview_text ? `<details class="pv-script"><summary><i class="ph-light ph-caret-right"></i>Script</summary><p>${esc(v.preview_text)}</p></details>` : ""}<span class="lbl">Reference (${v.ref_duration?.toFixed(1) ?? "?"} s)</span><div class="rp"></div><p class="hint">“${esc(v.ref_text || "")}”</p></div>
    <div class="section"><span class="lbl">Re-roll the reference with Qwen3 from the description above</span>
      <div class="row gap" style="margin-top:12px"><button class="btn ghost roll"><i class="ph-light ph-dice-five"></i>Generate 3 takes</button></div><div class="cands" style="margin-top:12px"></div></div>
    <div class="section"><span class="lbl">Replace reference with your own audio (3 to 20 s)</span><div class="ri"></div>
      <label class="lbl" for="vRt">Transcript (optional, else Whisper)</label><textarea id="vRt" class="field" rows="2"></textarea>
      <button class="btn ghost useref" style="margin-top:10px" disabled>Use this reference</button></div>`;
  $("#vName", b).value = v.name; $("#vDesc", b).value = v.description || ""; $("#vTags", b).value = (v.tags || []).join(", ");
  $("#vPersona", b).value = v.persona || ""; $("#vBack", b).value = v.backstory || ""; $("#vPt", b).value = v.preview_text || "";
  $("#vQd", b).value = v.qwen3_description || ""; let dEngine = v.default_engine || "omnivoice"; seg($(".de", b), dEngine, x => dEngine = x);
  const sp = $("#vSpeed", b); sp.value = v.default_speed || 0.9; const sv = () => $(".sv", b).textContent = Number(sp.value).toFixed(2) + "×"; sv(); sp.oninput = sv;
  let gender = v.gender || "female", instruct = v.instruct || "", upload = null;
  seg($(".g", b), gender, x => gender = x);
  if (v.preview_url) $(".pp", b).append(player(v.preview_url, v.preview_duration, "preview", { elapsed: true }));
  if (v.ref_url) $(".rp", b).append(player(v.ref_url, v.ref_duration, "reference"));
  const after = async res => { await loadVoices(); renderVoices(); m.open && editVoice(id); toast(`${res?.name || "Voice"} updated`); };
  const vstyle = { ...(v.style || {}) }, vfin = { ...(v.finish || {}) };
  const vctx = () => ({ engine: v.default_engine || "qwen3", mode: "voice", dur: v.preview_duration, disabled: {} });
  sliders($(".vst", b), STYLE_DEFS, vstyle, vctx, () => {});
  sliders($(".vfi", b), FINISH_DEFS, vfin, vctx, () => {});
  const fields = () => ({ style: vstyle, finish: finishOut(vfin), name: $("#vName", b).value, gender, description: $("#vDesc", b).value, tags: $("#vTags", b).value, default_speed: Number(sp.value) === 0.9 ? null : Number(sp.value), instruct, qwen3_description: $("#vQd", b).value, default_engine: dEngine, persona: $("#vPersona", b).value, backstory: $("#vBack", b).value, ...($("#vPt", b).value !== (v.preview_text || "") ? { preview_text: $("#vPt", b).value } : {}) });
  $(".close", b).onclick = () => m.close();
  $(".save", b).onclick = guard(async () => { await api(`/api/voices/${id}`, { method: "PATCH", body: fields() }); await after({ name: $("#vName", b).value }); });
  $(".prev", b).onclick = guard(async e => {
    if (v.preview_locked && !confirm(`Replace ${v.name}'s persona preview (${secs1(v.preview_duration)})? The current preview is overwritten by a short generated line and cannot be restored.`)) return;
    const btn_ = e.currentTarget; btn_.disabled = true; await api(`/api/voices/${id}`, { method: "PATCH", body: fields() });
    await after(await waitJob(await api(`/api/voices/${id}/preview`, { method: "POST", body: { replace: !!v.preview_locked } })));
  });
  $(".roll", b).onclick = guard(async e => {
    const btn = e.currentTarget; btn.disabled = true; btn.lastChild.textContent = "Generating…";
    try {
      const qd = $("#vQd", b).value.trim(); if (!qd) throw new Error("Write a Qwen3 description first");
      await api(`/api/voices/${id}`, { method: "PATCH", body: { qwen3_description: qd } });
      const r = await waitJob(await api("/api/design", { method: "POST", body: { engine: "qwen3", instruct: qd, text: v.ref_text || S.meta.ref_sentence, n: 3 } }));
      candidates($(".cands", b), r.candidates, guard(async tok => { await after(await waitJob(await api(`/api/voices/${id}/reference`, { method: "POST", body: { source: { candidate: tok }, ref_text: r.text } }))); }));
    } finally { btn.disabled = false; btn.lastChild.textContent = "Generate 3 takes"; }
  });
  refInput($(".ri", b), r => { upload = r; $(".useref", b).disabled = false; });
  $(".useref", b).onclick = guard(async e => { const btn_ = e.currentTarget; btn_.disabled = true; e.currentTarget.textContent = "Building clone…"; await after(await waitJob(await api(`/api/voices/${id}/reference`, { method: "POST", body: { source: { upload_id: upload.id }, ref_text: $("#vRt", b).value } }))); });
  if (!m.open) m.showModal();
}
function candidates(el, list, onKeep) {
  el.innerHTML = "";
  list.forEach((c, i) => {
    const row = html(`<div class="cand"><span class="mono small faint">T${i + 1}</span><div class="grow pl"></div><button class="btn ghost small keep">Keep</button></div>`);
    $(".pl", row).append(player(c.url, c.duration, `take ${i + 1}`));
    $(".keep", row).onclick = e => { $$(".keep", el).forEach(x => x.disabled = true); e.currentTarget.textContent = "Building…"; onKeep(c.token); };
    el.append(row);
  });
}

/* ---------------- Create voice ---------------- */
function describe(instruct, gender) {
  const s = instruct.split(", ");
  const age = s.find(x => ["child", "teenager", "young adult", "middle-aged", "elderly"].includes(x));
  const acc = s.find(x => x.endsWith(" accent"))?.replace(" accent", "");
  const noun = gender === "male" ? (age === "child" ? "boy" : age === "teenager" ? "teenage boy" : "man") : (age === "child" ? "girl" : age === "teenager" ? "teenage girl" : "woman");
  const adj = [age && !["child", "teenager"].includes(age) ? age.replace("young adult", "young") : "", acc ? acc[0].toUpperCase() + acc.slice(1) : ""].filter(Boolean).join(" ");
  const pitch = s.find(x => x.endsWith("pitch"));
  return `A ${adj ? adj + " " : ""}${noun} with a ${s.includes("whisper") ? "soft, whispering" : pitch ? pitch.replace(" pitch", "").replace("moderate", "natural") + "-pitched" : "clear"} voice`.replace(/^A ([aeiouAEIOU])/, "An $1");
}
function renderCreate() {
  const mode = S.createMode || "describe", L = $("#createLeft"), R = $("#createRight");
  const st = S.create ||= { instruct: "female, young adult, moderate pitch, american accent", gender: "female", name: "", desc: "", tags: "", descEdited: false, qdesc: "", script: "", preview_line: "", idea: "" };
  const common = `<label class="lbl" for="cName">Name</label><input id="cName" class="field" placeholder="e.g. Nova">
    <label class="lbl" for="cDesc">Description <span class="faint">: DramaBox speaker description</span></label><textarea id="cDesc" class="field" rows="2"></textarea>
    <label class="lbl" for="cTags">Tags</label><input id="cTags" class="field" placeholder="warm, narrator">`;
  const bindCommon = () => {
    $("#cName").value = st.name; $("#cDesc").value = st.desc || (mode === "attributes" ? describe(st.instruct, st.gender) : ""); $("#cTags").value = st.tags;
    $("#cName").oninput = e => st.name = e.target.value; $("#cTags").oninput = e => st.tags = e.target.value;
    $("#cDesc").oninput = e => { st.desc = e.target.value; st.descEdited = true; };
  };
  const body = (source, extra = {}) => ({ name: st.name || "New voice", gender: st.gender, description: $("#cDesc").value, tags: st.tags, instruct: mode === "attributes" ? st.instruct : "", default_engine: "qwen3", source, ...extra });
  const created = async job => {
    R.innerHTML = `<h2>Encoding the clone prompt and rendering a preview…</h2><p class="hint">First upload may download Whisper for auto-transcription.</p>`;
    const v = await waitJob(job);
    await loadVoices();
    R.innerHTML = `<h2>${esc(v.name)} joined your library</h2><div class="pv"></div><p class="hint">“${esc(v.ref_text)}”</p><div class="row gap" style="margin-top:16px"><a class="btn primary" href="#voices">Open library <span class="ic"><i class="ph-light ph-arrow-up-right"></i></span></a><button class="btn ghost again">Create another</button></div>`;
    $(".pv", R).append(player(v.preview_url, v.preview_duration, v.name));
    $(".again", R).onclick = () => { S.create = null; renderCreate(); };
  };
  const audition = async (req, keepExtra) => {
    R.innerHTML = `<h2>Designing three takes…</h2><p class="hint status"></p>`;
    const job = await api("/api/design", { method: "POST", body: req });
    track(job, j => { const h = $(".status", R); if (h && j.status !== "done") h.textContent = j.phase || j.status; });
    const r = await waitJob(job);
    R.innerHTML = `<h2>Pick the take you like</h2><div class="cands"></div><p class="hint">Keep = this take becomes the voice's reference (Qwen3 clones it; an OmniVoice clone prompt is built too).</p>`;
    candidates($(".cands", R), r.candidates, guard(async tok => created(await api("/api/voices", { method: "POST", body: body({ candidate: tok }, { origin: "designed", ref_text: r.text, ...keepExtra() }) }))));
  };
  if (mode === "describe") {
    renderDesigner(L, R);
  } else if (mode === "attributes") {
    L.innerHTML = `<h2>Pick voice attributes</h2><div class="ib"></div>${common}
      <label class="lbl" for="cText">Reference sentence (~10 s)</label><textarea id="cText" class="field" rows="3"></textarea>
      <label class="lbl" for="cSeed">Seed <span class="faint">(optional)</span></label><input id="cSeed" class="field num" type="number">
      <div class="row" style="margin-top:20px"><button class="btn primary go">Generate 3 takes <span class="ic"><i class="ph-light ph-dice-five"></i></span></button></div>`;
    instructBuilder($(".ib", L), st.instruct, v => {
      st.instruct = v; st.gender = v.includes("male") && !v.includes("female") ? "male" : "female";
      if (!st.descEdited) $("#cDesc").value = describe(v, st.gender);
    });
    bindCommon();
    $("#cText").value = st.script || S.meta.ref_sentence; $("#cText").oninput = e => st.script = e.target.value;
    R.innerHTML = `<h2>Takes appear here</h2><p class="empty">OmniVoice attribute design, faster, less natural than Qwen3 descriptions.</p>`;
    $(".go", L).onclick = guard(async e => { const btn = e.currentTarget; btn.disabled = true; try { await audition({ engine: "omnivoice", instruct: st.instruct, text: $("#cText").value, n: 3, seed: $("#cSeed").value || null }, () => ({})); } finally { btn.disabled = false; } });
  } else {
    let upload = null;
    L.innerHTML = `<h2>Upload or record 3 to 20 s</h2><div class="ri"></div>
      <label class="lbl" for="cRt">Transcript <span class="faint">(optional, Whisper transcribes if empty; Qwen3 needs the exact words)</span></label><textarea id="cRt" class="field" rows="3"></textarea>
      <span class="lbl">Gender</span><div class="seg g"><button data-v="female">Female</button><button data-v="male">Male</button></div>${common}
      <div class="row" style="margin-top:20px"><button class="btn primary go" disabled>Create voice <span class="ic"><i class="ph-light ph-arrow-up-right"></i></span></button></div>`;
    refInput($(".ri", L), r => { upload = r; $(".go", L).disabled = false; });
    seg($(".g", L), st.gender, v => st.gender = v);
    bindCommon();
    R.innerHTML = `<h2>Clean audio, one speaker</h2><p class="hint">A quiet room and 5 to 15 s of natural speech works best. Recording uses your browser microphone. The clip is resampled to 24 kHz mono.</p>`;
    $(".go", L).onclick = guard(async e => { const btn_ = e.currentTarget; btn_.disabled = true; await created(await api("/api/voices", { method: "POST", body: body({ upload_id: upload.id }, { origin: upload.recorded ? "recorded" : "uploaded", ref_text: $("#cRt").value }) })); });
  }
}

/* ---------------- sliders with live explanations ---------------- */
const pct = x => Math.round(Math.abs(x) * 100);
const sgn = (v, neg, pos) => v < 0 ? neg : pos;
/* Style: generation-side, -1..+1. dyn(v, ctx) gets ctx = {engine, mode, plan, dur}. */
const STYLE_DEFS = [
  { k: "pace", label: "Pace", what: "How quickly the words come.", rec: [-0.5, 0.5], warn: v => Math.abs(v) > 0.75,
    dyn: (v, c) => { if (!v) return "Neutral, the voice's natural pace.";
      if (c.engine === "qwen3" && c.mode !== "design") { const t = 1 + 0.2 * v; return `About ${pct(t - 1)}% ${sgn(v, "slower", "faster")} by pitch-preserving time-stretch after generation (Qwen3 has no speed control).${c.dur ? ` This ${secs1(c.dur)} take would become ~${secs1(c.dur / t)}.` : ""}${Math.abs(v) > 0.75 ? " Beyond ±15% stretching artefacts become audible." : ""}`; }
      if (c.engine === "dramabox") return `duration_multiplier ${(1.1 - 0.25 * v).toFixed(2)} (default 1.10): ${v < 0 ? "more time per word, longer breaths" : "tighter, quicker delivery"}.`;
      if (c.engine === "omnivoice") return `Speed × ${(1 + 0.25 * v).toFixed(2)} on top of the voice speed${c.dur ? `, this ${secs1(c.dur)} take would land near ${secs1(c.dur / (1 + 0.25 * v))}` : ""}.`;
      return `Adds “${Math.abs(v) < .5 ? "slightly " : ""}${v < 0 ? "a slow, unhurried pace" : "a brisk, quick pace"}” to the voice description, the model decides how much.`; } },
  { k: "energy", label: "Energy", what: "How much drive and projection the delivery has.", rec: [-0.6, 0.6], warn: v => v > 0.85,
    dyn: (v) => !v ? "Neutral." : `Asks for ${Math.abs(v) < .5 ? "slightly " : ""}${v < 0 ? "calm, low-key energy, softer, intimate" : "lively, high energy, brighter, more projected"}${v > .85 ? "; at the very top some voices start to shout" : ""}.` },
  { k: "warmth", label: "Warmth", what: "Friendly and close versus cool and neutral (in the description; for EQ warmth use Finish).", rec: [-0.5, 0.8],
    dyn: v => !v ? "Neutral." : `Describes ${v < 0 ? "a cool, neutral tone, more matter-of-fact" : "a warm, friendly tone, smiles come through"}.` },
  { k: "breathiness", label: "Breathiness", what: "Airy, audible breaths versus a clean, crisp tone.", rec: [-0.5, 0.7], warn: v => v > 0.85,
    dyn: (v, c) => !v ? "Neutral." : c.engine === "omnivoice" ? (v >= .6 ? "Switches the design to the whisper style." : "Only the far right (≥ 0.6) does something: whisper style.") : `${v < 0 ? "Clear, crisp voice with no breathiness" : "Breathy, airy voice with audible breaths"}${v > .85 ? ", near the top words can get lost in air; check the transcript badge" : ""}.` },
  { k: "pitch", label: "Pitch", what: "Lower or higher voice (designed voices only; Finish can shift any take).", rec: [-0.5, 0.5], warn: v => Math.abs(v) > 0.8,
    dyn: (v, c) => !v ? "Neutral." : c.engine === "omnivoice" ? `Design attribute “${v <= -.75 ? "very low" : v < 0 ? "low" : v >= .75 ? "very high" : "high"} pitch”.` : `Asks for ${v < 0 ? "a lower" : "a higher"}-pitched voice${Math.abs(v) > .8 ? "; extremes can change the apparent age" : ""}.` },
  { k: "expressiveness", label: "Expressiveness", what: "Even and steady versus animated intonation.", rec: [-0.5, 0.6], warn: v => v > 0.7,
    dyn: (v, c) => { if (!v) return "Neutral.";
      if (c.engine === "qwen3") return `Sampling temperature ${(0.9 + 0.25 * v).toFixed(2)} (default 0.90)${v < 0 ? `, top_p ${(1 - 0.15 * -v).toFixed(2)}: steadier, more predictable` : ": more varied melody"}${v > .7 ? ". Above ~1.08 words can get garbled, watch the transcript badge." : "."}`;
      if (c.engine === "dramabox") { const cfg = 2.5 - 0.8 * v; return `cfg ${cfg.toFixed(1)}, stg ${(1.5 + 0.6 * v).toFixed(1)}: ${cfg > 3 ? "sticks closer to the script but sounds stiffer; above 3 expect less natural emotion" : v > 0 ? "looser, more acted; below cfg 2 the words may drift" : "steadier"}.`; }
      return `position_temperature ${(5 + 3 * v).toFixed(1)}, class_temperature ${Math.max(0, 0.4 * v).toFixed(2)}: ${v > 0 ? "more varied prosody" : "flatter, more stable"}.`; } },
  { k: "pauses", label: "Pause length", what: "How long the gaps between phrases are.", rec: [-0.5, 0.7], warn: v => v > 0.85,
    dyn: (v, c) => { if (!v) return "Neutral, punctuation as written.";
      if (c.engine === "dramabox") return v > .25 ? `Inserts “${v >= .6 ? "A long pause." : "A short pause."}” stage directions between dialogue parts (only when no custom scene prompt).` : "DramaBox has nothing to remove below 0.";
      const pv = c.plan?.text_preview; return `${v > 0 ? (v >= .6 ? "Commas and full stops become ellipses" : "Commas become ellipses") : "Ellipses become commas"} in the text sent to the engine${pv ? ` → “${pv.slice(0, 90)}${pv.length > 90 ? "…" : ""}”` : ""}.`; } },
].map(d => ({ min: -1, max: 1, step: 0.05, def: 0, fmt: v => (v > 0 ? "+" : "") + v.toFixed(2), ...d }));

const FINISH_DEFS = [
  { k: "tempo", label: "Tempo", min: 0.8, max: 1.2, step: 0.01, def: 1, rec: [0.92, 1.08], warn: v => v < 0.85 || v > 1.15, fmt: v => v.toFixed(2) + "×",
    what: "Speeds the take up or down without changing pitch.",
    dyn: (v, c) => v === 1 ? "Original speed." : `About ${pct(v - 1)}% ${v < 1 ? "slower, more room for breaths; good for calm narration" : "faster, tighter, more energetic"}.${c.dur ? ` This ${secs1(c.dur)} clip becomes ~${secs1(c.dur / v)}.` : ""}${v < .85 || v > 1.15 ? " Beyond ±15% you'll hear stretching artefacts." : ""}` },
  { k: "pitch", label: "Pitch", min: -3, max: 3, step: 0.1, def: 0, rec: [-1.5, 1.5], warn: v => Math.abs(v) > 2, fmt: v => (v > 0 ? "+" : "") + v.toFixed(1) + " st",
    what: "Shifts the voice up or down in semitones (resample method: formants move too).",
    dyn: (v, c) => !v ? "Original pitch." : `${v > 0 ? "Brighter, younger-sounding" : "Deeper, heavier"}${c.pitch ? `, median ${Math.round(c.pitch)} Hz → ~${Math.round(c.pitch * 2 ** (v / 12))} Hz` : ""}. ${Math.abs(v) > 2 ? "Beyond ±2 st it starts to sound artificial (no formant-preserving shifter in this ffmpeg build)." : "Up to ±2 st stays natural."}` },
  { k: "warmth", label: "Warmth", min: -6, max: 6, step: 0.5, def: 0, rec: [-3, 4], warn: v => v > 4.5, fmt: v => (v > 0 ? "+" : "") + v.toFixed(1) + " dB",
    what: "Low-shelf EQ below 220 Hz: body and closeness.",
    dyn: v => !v ? "Flat." : v > 0 ? `+${v} dB of low end: fuller, closer to the mic${v > 4.5 ? ", getting boomy/muddy" : ""}.` : `${v} dB: thinner, lighter, cuts room rumble.` },
  { k: "air", label: "Brightness / air", min: -6, max: 6, step: 0.5, def: 0, rec: [-3, 4], warn: v => v > 4.5, fmt: v => (v > 0 ? "+" : "") + v.toFixed(1) + " dB",
    what: "High-shelf EQ above 6.5 kHz: presence and breath detail.",
    dyn: v => !v ? "Flat." : v > 0 ? `+${v} dB: more presence and crisp detail${v > 4.5 ? ", harsh, exaggerated s-sounds (add de-ess)" : ""}.` : `${v} dB: softer, darker, less hiss.` },
  { k: "deess", label: "De-ess", min: 0, max: 1, step: 0.05, def: 0, rec: [0, 0.6], warn: v => v > 0.7, fmt: v => v.toFixed(2),
    what: "Tames harsh s / sh / t sounds.",
    dyn: v => !v ? "Off." : `Intensity ${v.toFixed(2)}: ${v > .7 ? "strong, can make the voice sound lispy" : "smooths sibilance"}.` },
  { k: "loudness", label: "Loudness", min: -31, max: -12, step: 0.5, def: -31, rec: [-19, -14], warn: v => v > -13 && v !== -31, fmt: v => v <= -31 ? "off" : v + " LUFS",
    what: "Normalizes perceived loudness (EBU R128).",
    dyn: (v, c) => v <= -31 ? `Off${c.lufs != null ? `, this take measures ${c.lufs.toFixed(1)} LUFS` : ""}.` : `Target ${v} LUFS (YouTube ≈ −14, podcasts ≈ −16, audiobooks −18…−23)${c.lufs != null ? `: this take is ${c.lufs.toFixed(1)} LUFS → ${v - c.lufs > 0 ? "+" : ""}${(v - c.lufs).toFixed(1)} dB` : ""}${v > -13 ? ". Above −13 the limiter starts squashing peaks." : "."}` },
  { k: "room", label: "Room", min: 0, max: 1, step: 0.05, def: 0, rec: [0, 0.35], warn: v => v > 0.5, fmt: v => v.toFixed(2),
    what: "Subtle early reflections, like a small room.",
    dyn: v => !v ? "Dry." : v > .5 ? `${v.toFixed(2)}: clearly roomy, sounds like a hallway; fine for effect, not narration.` : `${v.toFixed(2)}: a little space around the voice, less “in your head”.` },
  { k: "max_pause", label: "Tighten pauses", min: 0, max: 2, step: 0.05, def: 0, rec: [0.3, 1.0], warn: v => v > 0 && v < 0.3, fmt: v => v < 0.15 ? "off" : `≤ ${v.toFixed(2)} s`,
    what: "Shortens any silence longer than the limit (and trims start/end).",
    dyn: (v, c) => v < 0.15 ? "Off, pauses as generated." : `Any pause longer than ${v.toFixed(2)} s is cut down to ${v.toFixed(2)} s${v < .3 ? ", this tight, sentences run into each other" : ""}.${c.dur ? ` Current take: ${secs1(c.dur)}.` : ""}` },
];

/* Range sliders bound to obj (only non-default values are stored); inherit = voice-level defaults shown when unset. */
function sliders(el, defs, obj, ctxFn, onChange, inherit = {}) {
  el.innerHTML = defs.map(d => `<div class="sl" data-k="${d.k}">
      <div class="sl-top"><label class="sl-name" for="sl-${d.k}-${el.dataset.uid ||= Math.random().toString(36).slice(2, 7)}">${d.label}</label><span class="sl-val mono"></span>
        <button type="button" class="sl-reset" aria-label="Reset ${d.label} to default" title="Reset to default"></button></div>
      <input type="range" id="sl-${d.k}-${el.dataset.uid}" min="${d.min}" max="${d.max}" step="${d.step}">
      <p class="sl-what">${esc(d.what)}</p><p class="sl-dyn" aria-live="polite"></p></div>`).join("");
  const val = d => obj[d.k] ?? inherit[d.k] ?? d.def;
  const paint = () => defs.forEach(d => {
    const row = $(`.sl[data-k="${d.k}"]`, el), inp = $("input", row), v = Number(inp.value), ctx = ctxFn(), why = ctx.disabled?.[d.k];
    const a = (d.rec[0] - d.min) / (d.max - d.min) * 100, b = (d.rec[1] - d.min) / (d.max - d.min) * 100, p = (v - d.min) / (d.max - d.min) * 100;
    inp.style.setProperty("--a", a + "%"); inp.style.setProperty("--b", b + "%"); inp.style.setProperty("--p", p + "%");
    inp.disabled = !!why; row.classList.toggle("off", !!why); row.classList.toggle("warn", !why && d.warn?.(v));
    row.classList.toggle("set", obj[d.k] != null); row.classList.toggle("inh", obj[d.k] == null && inherit[d.k] != null);
    $(".sl-val", row).textContent = d.fmt(v) + (obj[d.k] == null && inherit[d.k] != null ? ", voice" : "");
    $(".sl-dyn", row).textContent = why ? `Not available here: ${why}.` : d.dyn(v, ctx);
  });
  defs.forEach(d => {
    const row = $(`.sl[data-k="${d.k}"]`, el), inp = $("input", row);
    inp.value = val(d);
    inp.oninput = () => { const v = Number(inp.value); if (v === d.def && inherit[d.k] == null) delete obj[d.k]; else obj[d.k] = v; paint(); onChange(d.k); };
    $(".sl-reset", row).onclick = () => { delete obj[d.k]; inp.value = val(d); paint(); onChange(d.k); };
  });
  paint();
  return { paint, reload: () => { defs.forEach(d => $(`.sl[data-k="${d.k}"] input`, el).value = val(d)); paint(); } };
}
const finishOut = f => { const o = { ...f }; if ((o.loudness ?? -31) <= -31) delete o.loudness; if ((o.max_pause ?? 0) < 0.15) delete o.max_pause; return o; };
let presetCache = null;
async function presetRow(el, target, after) {
  presetCache ||= await api("/api/presets");
  el.innerHTML = `<div class="chips">${presetCache.map(p => `<button type="button" class="chip" data-p="${esc(p.name)}">${esc(p.name)}</button>`).join("")}
    <button type="button" class="chip" data-save="1"><i class="ph-light ph-floppy-disk"></i> Save current…</button></div>`;
  $$("[data-p]", el).forEach(b => b.onclick = () => { const p = presetCache.find(x => x.name === b.dataset.p); target.style = { ...p.style }; target.finish = { ...p.finish }; after(); toast(`Preset “${p.name}” applied`); });
  $("[data-save]", el).onclick = guard(async () => { const name = prompt("Preset name"); if (!name) return; presetCache = await api("/api/presets", { method: "POST", body: { name, style: target.style || {}, finish: finishOut(target.finish || {}) } }); presetRow(el, target, after); toast("Preset saved"); });
}
/* Style section (inside the source editor): sliders + what they map to for this engine, live from the server. */
function styleSection(el, o, onChange, getText, durFn = () => null, rerender = () => {}) {
  o.style ||= {};
  const v = S.voices.find(x => x.id === o.voice_id);
  el.innerHTML = `<details class="adv" ${Object.keys(o.style).length ? "open" : ""}><summary><i class="ph-light ph-caret-right"></i>Style sliders, generation</summary>
    <div class="sty"></div><div class="plan small"></div>
    <div class="row gap wrap" style="margin-top:10px"><button type="button" class="btn ghost small expl"><i class="ph-light ph-sparkle"></i>Explain my settings</button></div><p class="hint explout"></p></details>`;
  let plan = null, t = null;
  const ctx = () => ({ engine: o.engine, mode: o.mode, plan, dur: durFn(), disabled: plan?.disabled });
  const sl = sliders($(".sty", el), STYLE_DEFS, o.style, ctx, () => { onChange(); clearTimeout(t); t = setTimeout(load, 250); }, v?.style || {});
  const load = async () => {
    plan = await api("/api/style/plan", { method: "POST", body: { engine: o.engine, mode: o.mode, voice_id: o.voice_id, style: o.style, instruct: o.instruct, text: getText() } }).catch(() => null);
    if (!plan) return;
    sl.paint();
    const p = $(".plan", el), parts = [];
    if (plan.description && o.engine === "qwen3") parts.push(`<span class="lbl">Description sent to Qwen3 VoiceDesign</span><div class="instruct-out">${esc(plan.description)}</div><button type="button" class="btn ghost small bake" style="margin-top:6px">Edit as text (bakes it in, resets sliders)</button>`);
    if (plan.description && o.engine === "dramabox") parts.push(`<span class="lbl">Added to the speaker description</span><div class="instruct-out">${esc(plan.description)}</div>`);
    if (plan.attributes != null) parts.push(`<span class="lbl">OmniVoice attributes</span><div class="instruct-out">${esc(plan.attributes || "auto")}</div>`);
    const prm = Object.entries(plan.params || {}).map(([k, x]) => `${k} ${x}`).concat(plan.tempo !== 1 ? [`tempo ×${plan.tempo}`] : [], plan.speed_factor && plan.speed_factor !== 1 ? [`speed ×${plan.speed_factor}`] : []);
    if (prm.length) parts.push(`<p class="hint mono">→ ${esc(prm.join(", "))} <span class="faint">(explicit values in Advanced win)</span></p>`);
    if (plan.variant_description != null && Object.keys(o.style).some(k => plan.disabled?.[k])) parts.push(`<button type="button" class="btn ghost small variant"><i class="ph-light ph-copy"></i>Make a variant voice with these settings</button>`);
    p.innerHTML = parts.join("");
    const bake = $(".bake", p); if (bake) bake.onclick = () => { o.instruct = plan.description; o.style = {}; onChange(); toast("Description baked in, edit it under Describe a voice"); rerender(); };
    const vb = $(".variant", p); if (vb) vb.onclick = () => variantVoice(o.voice_id, plan.variant_description);
  };
  $(".expl", el).onclick = guard(async e => {
    const b = e.currentTarget, out = $(".explout", el); b.disabled = true; out.textContent = "Asking the director…";
    const body = { engine: o.engine, mode: o.mode, style: o.style, finish: finishOut(o.finish || {}), instruct: o.instruct, duration: durFn() };
    try {
      let r = await api("/api/director/explain", { method: "POST", body }).catch(async err => {
        if (!/not loaded/.test(err.message) || !confirm(`${err.message}. Load Gemma now?`)) throw err;
        out.textContent = "Loading Gemma (~1 min) and asking…"; return api("/api/director/explain", { method: "POST", body: { ...body, allow_load: true } }); });
      out.textContent = `${r.text}, ${r.source}`;
    } catch (err) { out.textContent = ""; throw err; } finally { b.disabled = false; }
  });
  load();
}
async function variantVoice(vid, desc) {
  const v = S.voices.find(x => x.id === vid), m = $("#modal"), b = $("#modalBody");
  b.innerHTML = `<div class="row"><span class="eyebrow">Variant voice</span><span class="grow"></span><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <h2>${esc(v?.name || "Voice")}, variant</h2><p class="hint">A cloned voice keeps its reference timbre, so energy / warmth / breathiness / pitch need a new reference: Qwen3 VoiceDesign re-designs it from this description, you keep the take you like.</p>
    <label class="lbl" for="vvDesc">Description</label><textarea id="vvDesc" class="field" rows="4"></textarea>
    <label class="lbl" for="vvName">Name</label><input id="vvName" class="field">
    <div class="row gap" style="margin-top:12px"><button class="btn primary go">Generate 3 takes <span class="ic"><i class="ph-light ph-dice-five"></i></span></button></div><div class="cands" style="margin-top:12px"></div>`;
  $("#vvDesc", b).value = desc; $("#vvName", b).value = `${v?.name || "Voice"} variant`;
  $(".close", b).onclick = () => m.close();
  $(".go", b).onclick = guard(async e => {
    const btn_ = e.currentTarget; btn_.disabled = true;
    const r = await waitJob(await api("/api/design", { method: "POST", body: { engine: "qwen3", instruct: $("#vvDesc", b).value, text: v?.ref_text || S.meta.ref_sentence, n: 3 } }));
    candidates($(".cands", b), r.candidates, guard(async tok => {
      const nv = await waitJob(await api("/api/voices", { method: "POST", body: { name: $("#vvName", b).value, gender: v?.gender, description: v?.description, tags: v?.tags || [], qwen3_description: $("#vvDesc", b).value, default_engine: "qwen3", origin: "designed", ref_text: r.text, source: { candidate: tok } } }));
      await loadVoices(); m.close(); toast(`${nv.name} added to the library`);
    }));
  });
  m.showModal();
}
/* Finish section: post-processing of an existing take, live preview + A/B. */
function finishSection(el, o, take, onChange, inheritFrom) {
  o.finish ||= {};
  const inh = inheritFrom || {};
  el.innerHTML = `<span class="lbl">Finish, post-processing <span class="faint">(non-destructive: the raw take is kept; exports use the finished version)</span></span>
    <div class="ab row gap wrap"></div><p class="hint mono chain"></p><div class="fin"></div>`;
  const ctx = { dur: take?.duration, lufs: null, pitch: null };
  const ab = $(".ab", el);
  let t = null, seq = 0;
  const render = async () => {
    const my = ++seq, eff = finishOut({ ...inh, ...o.finish });
    if (!take) return;
    const r = await api("/api/finish", { method: "POST", body: { src: take.url, finish: eff } }).catch(e => (toast(e.message, true), null));
    if (!r || my !== seq) return;
    $(".chain", el).textContent = r.chain.length ? "ffmpeg -af " + r.chain.join(",") : "No processing, raw take.";
    ab.replaceChildren(html(`<span class="small faint">Raw</span>`), player(take.url, take.duration, "raw take"));
    if (r.chain.length) ab.append(html(`<span class="small faint">Finished</span>`), player(r.url, null, "finished take"));
  };
  const sl = sliders($(".fin", el), FINISH_DEFS, o.finish, () => ctx, () => { onChange(); clearTimeout(t); t = setTimeout(render, 350); }, inh);
  if (take) api("/api/finish", { method: "POST", body: { src: take.url, finish: {}, measure: true } }).then(r => { Object.assign(ctx, { dur: r.before.duration, lufs: r.before.lufs, pitch: r.before.pitch_hz }); sl.paint(); }).catch(() => {});
  render();
  return sl;
}

/* ---------------- Projects (sessions) ---------------- */
const ago = t => { if (!t) return ""; const s = Date.now() / 1000 - t; return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : new Date(t * 1000).toLocaleDateString(); };
async function renderProjects() {
  const q = ($("#projSearch").value || "").toLowerCase(), list = (await api("/api/projects")).filter(p => p.name.toLowerCase().includes(q));
  const el = $("#projList");
  el.innerHTML = list.length ? "" : `<div class="empty" style="grid-column:1/-1"><i class="ph-light ph-folder-simple"></i>${q ? "No project matches that search." : "No projects yet. Paste a script in Studio to start one."}${q ? "" : `<br><a class="btn primary small" href="#studio"><i class="ph-light ph-plus"></i>New project</a>`}</div>`;
  list.forEach(p => {
    const card = html(`<article class="pcard card">
      <div class="row gap wrap"><div class="grow"><div class="name">${esc(p.name)}</div>
        <div class="small faint">${p.clips} clips, ${p.generated}/${p.clips} generated, ${fmt(p.duration)}, edited ${ago(p.updated)}</div></div>
        <button class="btn primary small open">Open <span class="ic"><i class="ph-light ph-arrow-up-right"></i></span></button></div>
      <div class="row gap wrap" style="margin-top:10px">${p.engines.map(e => `<span class="badge">${esc(ENGINES[e] || e)}</span>`).join("")}${p.speakers.map(n => `<span class="tag">${esc(n)}</span>`).join("")}${p.stale ? `<span class="badge warn">${p.stale} stale</span>` : ""}
        <span class="grow"></span>
        <button class="iconbtn ren" aria-label="Rename ${esc(p.name)}" title="Rename"><i class="ph-light ph-pencil-simple"></i></button>
        <button class="iconbtn dup" aria-label="Duplicate ${esc(p.name)}" title="Duplicate"><i class="ph-light ph-copy"></i></button>
        <button class="iconbtn danger del" aria-label="Delete ${esc(p.name)}" title="Delete"><i class="ph-light ph-trash"></i></button></div></article>`);
    $(".open", card).onclick = guard(async () => { await openProject(p.id); location.hash = "studio"; });
    $(".ren", card).onclick = guard(async () => { const n = prompt("Rename project", p.name); if (!n?.trim()) return;
      const open = S.project?.id === p.id ? S.project : null;
      if (open) await saveNow(false);  // the rename bumps rev: run it after this tab's own saves and take the new rev
      const r = await api(`/api/projects/${p.id}`, { method: "PATCH", body: { name: n } });
      if (open) { open.name = r.name ?? n; open.rev = r.rev ?? (await api(`/api/projects/${p.id}`)).rev; }
      renderProjects(); });
    $(".dup", card).onclick = guard(async () => { const r = await api(`/api/projects/${p.id}/duplicate`, { method: "POST", body: {} }); toast(`Duplicated as “${r.name}”`); renderProjects(); });
    $(".del", card).onclick = guard(async () => { if (!confirm(`Delete project “${p.name}”? Its clips and take history leave the app (take audio stays in outputs/; its video, music bed and joined exports are removed).`)) return; dropSave(p.id); await api(`/api/projects/${p.id}`, { method: "DELETE" }); if (S.project?.id === p.id) { S.project = null; localStorage.removeItem("lastProject"); showComposer(null); } renderProjects(); });
    el.append(card);
  });
}

/* ---------------- History ---------------- */
async function renderHistory() {
  const q = $("#histSearch").value, kind = S.histKind || "all";
  const items = (await api(`/api/history?limit=300&q=${encodeURIComponent(q)}`)).filter(x => kind === "all" || x.kind === kind);
  const el = $("#histList");
  el.innerHTML = items.length ? "" : `<li class="empty">${q || kind !== "all" ? "Nothing matches." : "Nothing generated yet. Takes from Studio and Quick take show up here."}</li>`;
  items.slice(0, 200).forEach(it => {
    const qc = it.qc?.wer != null ? (it.qc.flag ? `<span class="badge warn" title="${esc(it.qc.transcript)}">${Math.round(it.qc.wer * 100)}% words off</span>` : `<span class="badge done" title="${esc(it.qc.transcript)}">words match</span>`) : "";
    const who = it.mode === "design" ? "designed" : voiceName(it.voice_id);
    const li = html(`<li class="hitem">
      <div class="small muted htext">${esc((it.text || "").slice(0, 220))}</div>
      <div class="meta"><span class="badge">${it.kind === "quick" ? "Quick" : "Studio"}</span>${it.project_name ? `<span class="tag">${esc(it.project_name)}</span>` : ""}${it.speaker ? `<span class="tag">${esc(it.speaker)}</span>` : ""}<span class="badge">${esc(ENGINES[it.engine] || it.engine || "?")}</span><span class="tag">${esc(who)}</span>${qc}${it.lexicon?.length ? `<span class="badge lex"><i class="ph-light ph-ear"></i> ${esc(it.lexicon.join(", "))}</span>` : ""}${it.active ? `<span class="badge done">active</span>` : ""}${it.stale ? `<span class="badge warn">stale</span>` : ""}<span class="small faint">${ago(it.created)}</span></div>
      <div class="row gap player-row"></div>
      <div class="row gap wrap acts">${it.kind === "studio" && it.project ? `<button class="btn ghost small op"><i class="ph-light ph-folder-open"></i>Open in project</button>` : ""}<button class="btn ghost small snd"><i class="ph-light ph-plus"></i>Send to a new line</button></div></li>`);
    $(".player-row", li).append(player(it.url, it.duration, "generation"), dlButtons(it.url, (it.text || "take").slice(0, 40)));
    const op = $(".op", li); if (op) op.onclick = guard(async () => { await openProject(it.project); if (it.clip_exists) { S.sel = it.clip; renderStudio(); } closePanel(false); location.hash = "studio"; });
    $(".snd", li).onclick = guard(async () => {
      let pid = S.project?.id;
      if (!pid || !confirm(`Add to the open project “${S.project.name}”? (Cancel = new project)`)) pid = (await api("/api/projects", { method: "POST", body: { name: "From history", passage: "" } })).id;
      else await saveNow(false);
      await api(`/api/projects/${pid}/import_take`, { method: "POST", body: { src: it.url, text: it.text, engine: it.engine, mode: it.mode, voice_id: it.voice_id, instruct: it.instruct, emotion: it.emotion, qc: it.qc } });
      await openProject(pid); S.sel = S.project.clips.at(-1)?.id; closePanel(false); location.hash = "studio"; toast("Added as a new line with this take");
    });
    el.append(li);
  });
}

/* ---------------- Pronunciation (lexicon) ---------------- */
async function loadLexicon() { S.lexicon = await api("/api/lexicon").catch(() => []); }
const pctS = x => x == null ? "n/a" : `${Math.round(x * 100)}%`;
function voiceChecks(selected) {
  return S.voices.filter(v => v.ready && v.ref_text).map(v => `<label class="chip vchk"><input type="checkbox" value="${esc(v.id)}" ${selected.includes(v.id) ? "checked" : ""}> ${esc(v.name)}</label>`).join("");
}
/* Preview row: engine + voices (1 to 3 = compare) + editable carrier sentence -> one queue item per voice. */
function previewRow(el, getEntry) {
  const def = S.voices.find(v => v.id === "voice-hazel")?.id || S.voices.find(v => v.ready)?.id;
  el.innerHTML = `<div class="row gap wrap"><div class="seg pe"><button data-v="qwen3">Qwen3</button><button data-v="omnivoice">OmniVoice</button><button data-v="dramabox">DramaBox</button></div>
      <input class="field carrier" aria-label="Preview sentence"></div>
    <div class="chips vsel" style="margin-top:8px" aria-label="Voices (pick up to 3 to compare)">${voiceChecks([def])}</div>
    <div class="row gap" style="margin-top:8px"><button type="button" class="btn ghost small go"><i class="ph-light ph-play"></i>Preview</button><span class="small faint">tick 2 to 3 voices to compare</span></div><div class="pouts"></div>`;
  let engine = "qwen3"; seg($(".pe", el), engine, v => engine = v);
  const car = $(".carrier", el);
  car.value = `Welcome to ${getEntry().word || "…"}, let's get started.`;
  $$(".vsel input", el).forEach(x => x.onchange = () => { if ($$(".vsel input:checked", el).length > 3) { x.checked = false; toast("Up to 3 voices", true); } });
  $(".go", el).onclick = guard(async e => {
    const ent = getEntry(), vids = $$(".vsel input:checked", el).map(x => x.value), out = $(".pouts", el);
    if (!ent.word) throw new Error("Type the word first");
    const btn_ = e.currentTarget; btn_.disabled = true; out.innerHTML = "";
    try {
      const jobs = await api("/api/lexicon/preview", { method: "POST", body: { ...ent, engine, text: car.value, voice_ids: vids } });
      refreshQueueSoon();
      await Promise.all(jobs.map(async j => {
        const row = html(`<div class="cand"><span class="small mono vn">${esc(voiceName(j.voice_id))}</span><div class="grow pl"><span class="badge queued">queued</span></div></div>`); out.append(row);
        const r = await waitJob(j); $(".pl", row).replaceChildren(player(r.url, r.duration, voiceName(r.voice_id)), html(`<span class="small faint">“${esc(r.spoken.slice(0, 60))}”</span>`));
      }));
    } finally { btn_.disabled = false; }
  });
}
/* Import a PLS or CSV lexicon: preview the diff (add / update / same, duplicates), then apply. Nothing is deleted. */
async function lexImport(f) {
  if (f.size > 1e6) throw new Error("File too large (max 1 MB)");
  const format = /\.csv$/i.test(f.name) ? "csv" : "pls", content = await f.text();
  const r = await api("/api/lexicon/import", { method: "POST", body: { format, content } });
  const ch = p => p.action === "add" ? esc(p.spoken.qwen3) + (p.similar ? ` <span class="badge warn">also have “${esc(p.similar)}”</span>` : "")
    : Object.entries(p.changes || {}).map(([k, [a, b]]) => `${esc(k.replace("spoken.", ""))}: ${esc(a ?? "")} → <b>${esc(b ?? "")}</b>`).join("<br>") || "no change";
  const b = openModal(`<div class="modal-head"><h2>Import ${esc(f.name)}</h2></div>
    <p class="hint">${r.counts.add} new, ${r.counts.update} changed, ${r.counts.same} already the same. Existing words not in the file stay.</p>
    ${r.duplicates.length ? `<p class="hint">In the file more than once (the last one wins): ${esc(r.duplicates.join(", "))}</p>` : ""}
    ${r.errors.length ? `<details class="pv-script"><summary><i class="ph-light ph-caret-right"></i>${r.errors.length} skipped</summary><p>${r.errors.map(esc).join("<br>")}</p></details>` : ""}
    <div class="lx-plan"><table><tbody>${r.plan.filter(p => p.action !== "same").map(p => `<tr><td><span class="badge">${p.action === "add" ? "new" : "changed"}</span></td><td><b>${esc(p.word)}</b></td><td>${ch(p)}</td></tr>`).join("") || `<tr><td>Nothing to change.</td></tr>`}</tbody></table></div>
    <div class="row gap" style="margin-top:16px;justify-content:flex-end"><button class="btn ghost cx">Cancel</button><button class="btn primary ok" ${r.counts.add + r.counts.update ? "" : "disabled"}>Apply ${r.counts.add + r.counts.update} changes</button></div>`);
  $(".cx", b).onclick = closeModal;
  $(".ok", b).onclick = guard(async () => { await api("/api/lexicon/import", { method: "POST", body: { format, content, apply: true } }); closeModal(); await loadLexicon(); renderWords(); toast(`Imported: ${r.counts.add} new, ${r.counts.update} changed`); });
}
/* Rebuilds only the cards whose entry changed, so unsaved edits on the other cards stay. */
function renderWords() {
  const el = $("#wordList"), old = new Map($$(".wcard", el).map(c => [c._id, c]));
  if (!S.lexicon.length) { el.innerHTML = `<div class="empty" style="grid-column:1/-1"><i class="ph-light ph-ear"></i>No words yet. Say a product name once and Hush finds a spelling each engine pronounces your way.<br><button class="btn primary small" onclick="teachWizard()"><i class="ph-light ph-microphone"></i>Teach a word</button></div>`; return; }
  el.replaceChildren(...S.lexicon.map(e => { const c = old.get(e.id); return c && c._json === JSON.stringify(e) ? c : wordCard(e); }));
}
function wordCard(e) {
  const L = e.learn, best = L && Object.values(L.engines || {})[0];
  const card = html(`<article class="wcard card">
    <div class="row gap wrap"><div class="grow"><div class="name">${esc(e.word)}</div>
      <div class="small faint">${e.hint ? `sounds like “${esc(e.hint)}”, ` : ""}${L?.sample_plain ? `you said <b>${esc(L.sample_plain)}</b> <span class="mono">/${esc((L.sample_phonemes || []).join(""))}/</span>, ` : ""}${best?.best_score != null ? `match ${pctS(best.best_score)}` : "unranked (no recording)"}</div></div>
      <label class="check small"><input type="checkbox" class="en" ${e.enabled !== false ? "checked" : ""}> enabled</label>
      <label class="check small"><input type="checkbox" class="cs" ${e.case_sensitive !== false ? "checked" : ""}> match case</label>
      <label class="small">Language <select class="select lx-lang" aria-label="Language of ${esc(e.word)}"><option value="">any</option><option value="en" ${e.lang === "en" ? "selected" : ""}>English lines</option><option value="zh" ${e.lang === "zh" ? "selected" : ""}>Chinese lines</option></select></label></div>
    <div class="sample"></div>
    <div class="params sp">${["qwen3", "dramabox", "omnivoice"].map(k => `<label>${ENGINES[k]}<input class="field" data-e="${k}" value="${esc(e.spoken?.[k] || "")}" placeholder="${k === "omnivoice" ? "respelling or [CMU PHONEMES]" : "respelling"}"></label>`).join("")}</div>
    <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Per-voice spelling overrides <span class="faint">(${Object.keys(e.spoken_voice || {}).length})</span></summary>
      <div class="ovr"></div><div class="row gap" style="margin-top:8px"><select class="select ov">${voiceOptions(null, true)}</select><button type="button" class="btn ghost small addov">Add override</button></div></details>
    <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Preview with a voice</summary><div class="prev"></div></details>
    ${best?.generalization && best.best === e.spoken?.qwen3 ? `<p class="hint">Generalization of “${esc(best.best)}”: ${Object.values(best.generalization.voices || {}).map(g => `${esc(g.name)} ${pctS(g.bare)} bare / ${pctS(g.sentence)} in a sentence`).join(", ")}</p>` : ""}
    <div class="row gap wrap" style="margin-top:12px"><button class="btn primary small save">Save <span class="ic"><i class="ph-light ph-check"></i></span></button>
      <button class="btn ghost small imp" ${e.sample_url ? "" : "disabled"} title="Rerun the refine loop from your recording"><i class="ph-light ph-arrows-clockwise"></i>Improve match</button>
      <button class="btn ghost small rer"><i class="ph-light ph-microphone"></i>Re-record</button><span class="grow"></span>
      <button class="iconbtn danger del" aria-label="Delete ${esc(e.word)}"><i class="ph-light ph-trash"></i></button></div></article>`);
  if (e.sample_url) $(".sample", card).append(html(`<span class="small faint">Your recording</span>`), player(e.sample_url, e.sample_duration, "your recording"));
  const ov = { ...(e.spoken_voice || {}) };
  const drawOv = () => { $(".ovr", card).innerHTML = Object.entries(ov).map(([vid, sp]) => `<div class="row gap" style="margin-top:6px"><span class="tag">${esc(voiceName(vid))}</span><input class="field" data-v="${esc(vid)}" value="${esc(sp)}"><button type="button" class="iconbtn rm" data-v="${esc(vid)}" aria-label="Remove override"><i class="ph-light ph-x"></i></button></div>`).join("") || `<p class="hint">None, every voice uses the engine spelling.</p>`;
    $$(".ovr input", card).forEach(i => i.oninput = () => ov[i.dataset.v] = i.value); $$(".ovr .rm", card).forEach(b => b.onclick = () => { delete ov[b.dataset.v]; drawOv(); }); };
  drawOv();
  $(".addov", card).onclick = () => { const v = $(".ov", card).value; if (v && !(v in ov)) { ov[v] = e.spoken?.qwen3 || ""; drawOv(); } };
  const cur = () => ({ word: e.word, case_sensitive: $(".cs", card).checked, enabled: $(".en", card).checked, spoken: Object.fromEntries($$(".sp [data-e]", card).map(i => [i.dataset.e, i.value])), spoken_voice: ov });
  previewRow($(".prev", card), cur);
  $(".save", card).onclick = guard(async () => { await api(`/api/lexicon/${e.id}`, { method: "PUT", body: cur() }); await loadLexicon(); renderWords(); toast(`${e.word} saved`); });
  $(".en", card).onchange = $(".cs", card).onchange = $(".lx-lang", card).onchange = guard(async () => { await api(`/api/lexicon/${e.id}`, { method: "PUT", body: { enabled: $(".en", card).checked, case_sensitive: $(".cs", card).checked, lang: $(".lx-lang", card).value || null } }); await loadLexicon(); card._json = JSON.stringify(S.lexicon.find(x => x.id === e.id)); });
  $(".imp", card).onclick = () => teachWizard({ entry: e, improve: true });
  $(".rer", card).onclick = () => teachWizard({ entry: e });
  $(".del", card).onclick = guard(async () => { if (!confirm(`Delete “${e.word}” and its recording?`)) return; await api(`/api/lexicon/${e.id}`, { method: "DELETE" }); await loadLexicon(); renderWords(); });
  card._id = e.id; card._json = JSON.stringify(e);
  return card;
}
/* Record one word: auto-stop after ~0.7 s of silence once speech started, max 5 s, live level meter. */
function wordRecorder(el, onBlob) {
  el.innerHTML = `<div class="recbox"><button type="button" class="bigrec" aria-label="Record the word"><i class="ph-light ph-microphone"></i></button>
    <div class="meter" aria-hidden="true"><span></span></div><p class="small muted rstat">Press, then say the word once, naturally. Stops by itself.</p></div>`;
  const btn = $(".bigrec", el), bar = $(".meter span", el), st = $(".rstat", el);
  let stop = null;
  btn.onclick = async () => {
    if (stop) return stop();
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true } }); }
    catch (err) { toast("Microphone unavailable: " + err.message, true); return; }
    const ctx = new AudioContext(), an = ctx.createAnalyser(); an.fftSize = 1024; ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize), rec = new MediaRecorder(stream), chunks = [];
    rec.ondataavailable = ev => chunks.push(ev.data);
    rec.onstop = () => { stream.getTracks().forEach(t => t.stop()); ctx.close(); stop = null; btn.classList.remove("on"); bar.style.width = "0"; st.textContent = "Got it, re-record any time."; onBlob(new Blob(chunks, { type: chunks[0]?.type || "audio/webm" })); };
    const t0 = performance.now(); let spoke = false, quiet = 0, last = t0;
    stop = () => rec.state === "recording" && rec.stop();
    rec.start(); btn.classList.add("on"); st.textContent = "Listening…";
    (function tick() {
      if (rec.state !== "recording") return;
      an.getFloatTimeDomainData(buf); const rms = Math.sqrt(buf.reduce((a, x) => a + x * x, 0) / buf.length), db = 20 * Math.log10(rms + 1e-9);
      bar.style.width = Math.max(0, Math.min(100, (db + 60) * 1.8)) + "%";
      const now = performance.now(), dt = now - last; last = now;
      if (db > -42) { spoke = true; quiet = 0; } else if (spoke) quiet += dt;
      if ((spoke && quiet > 700) || now - t0 > 5000) return stop();
      requestAnimationFrame(tick);
    })();
  };
}
/* Teach wizard: word (+hint) -> record (optional) -> learn job with visible steps -> top candidates -> save. */
function teachWizard({ word = "", entry = null, improve = false } = {}) {
  const m = $("#modal"), b = $("#modalBody");
  const st = { word: entry?.word || word, hint: entry?.hint || "", upload: null, engines: ["qwen3"], director: S.status?.dramabox?.loaded?.includes("gemma") || false, voice: "voice-hazel" };
  b.innerHTML = `<div class="row"><span class="eyebrow">${improve ? "Improve match" : "Teach a word"}</span><span class="grow"></span><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <h2>${improve ? `Refine “${esc(st.word)}” from your recording` : "Say it the way you mean it"}</h2>
    <div class="tw">
      <label class="lbl" for="twWord">1, Word</label><input id="twWord" class="field" placeholder="e.g. ETAS" ${entry ? "disabled" : ""}>
      <label class="lbl" for="twHint">Sounds like <span class="faint">(optional), e.g. EE-tahs, or “like Eskimo but with Ah”</span></label><input id="twHint" class="field">
      <span class="lbl">2, Record yourself saying it <span class="faint">(optional but much better: candidates get ranked against it)</span></span><div class="rec"></div><div class="recpl"></div>
      <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Options</summary>
        <span class="lbl">Engines to teach</span><div class="chips">${["qwen3", "omnivoice", "dramabox"].map(k => `<label class="chip vchk"><input type="checkbox" class="eng" value="${k}" ${k === "qwen3" ? "checked" : ""}> ${ENGINES[k]}${k === "dramabox" ? " (loads ~35 GB)" : ""}</label>`).join("")}</div>
        <p class="hint">Untaught engines start with the Qwen3 spelling (editable later).</p>
        <label class="lbl" for="twVoice">Voice used for the candidates</label><select id="twVoice" class="select">${voiceOptions(st.voice)}</select>
        <label class="check small" style="margin-top:10px"><input type="checkbox" class="dir" ${st.director ? "checked" : ""}> Also ask the AI director (Gemma, ~24 GB, ~1 to 2 min if not loaded)</label></details>
      <div class="row gap" style="margin-top:16px"><button class="btn primary go">Learn it <span class="ic"><i class="ph-light ph-sparkle"></i></span></button></div>
      <ol class="tsteps"></ol><div class="tres"></div></div>`;
  $("#twWord", b).value = st.word; $("#twHint", b).value = st.hint;
  $(".close", b).onclick = () => m.close();
  if (improve && entry?.sample_url) { $(".rec", b).innerHTML = `<p class="hint">Using your saved recording.</p>`; $(".recpl", b).append(player(entry.sample_url, entry.sample_duration, "your recording")); }
  else wordRecorder($(".rec", b), guard(async blob => {
    const fd = new FormData(); fd.append("file", blob, "word.webm");
    st.upload = await api("/api/uploads", { method: "POST", body: fd });
    $(".recpl", b).replaceChildren(player(st.upload.url, st.upload.duration, "your recording"));
  }));
  $(".go", b).onclick = guard(async e => {
    st.word = $("#twWord", b).value.trim(); st.hint = $("#twHint", b).value.trim();
    if (!st.word) throw new Error("Type the word first");
    const engines = $$(".eng:checked", b).map(x => x.value);
    const body = { word: st.word, hint: st.hint, engines: engines.length ? engines : ["qwen3"], voice_id: $("#twVoice", b).value, director: $(".dir", b).checked };
    if (st.upload) body.upload_id = st.upload.id; else if (improve && entry) body.lexicon_id = entry.id;
    const btn = e.currentTarget; btn.disabled = true;
    const steps = $(".tsteps", b); steps.innerHTML = "";
    try {
      const job = await api("/api/lexicon/learn", { method: "POST", body }); refreshQueueSoon();
      let lastPhase = null;
      track(job, j => { if (j.phase && j.phase !== lastPhase) { lastPhase = j.phase; $$("li", steps).forEach(x => x.classList.add("done")); steps.append(html(`<li>${esc(j.phase)}</li>`)); steps.scrollTop = 1e6; } if (j.status === "queued") steps.innerHTML = `<li>queued, waiting for the GPU queue</li>`; });
      const r = await waitJob(job);
      $$("li", steps).forEach(x => x.classList.add("done"));
      showLearnResult($(".tres", b), r, job.id, st, entry);
    } finally { btn.disabled = false; }
  });
  m.showModal();
}
function showLearnResult(el, r, jobId, st, entry) {
  const pick = {}, ranked = r.sample_phonemes?.length;
  el.innerHTML = (ranked ? `<div class="cand"><span class="small">You said <b>${esc(r.sample_plain)}</b> <span class="mono faint">/${esc(r.sample_ipa)}/</span></span><div class="grow ur"></div></div>` : `<p class="hint">No recording, candidates are unranked: listen and pick by ear.</p>`)
    + Object.entries(r.engines).map(([eng, x]) => {
      const top = ranked ? x.top : x.tried, best = top[0];
      pick[eng] = best?.text;
      const poor = ranked && best && best.score < 0.7;
      return `<div class="section"><span class="lbl">${ENGINES[eng]} ${ranked ? `${x.rounds.length - 1} refine round${x.rounds.length === 2 ? "" : "s"}, best ${pctS(x.best_score)}` : ""}</span>
        ${poor ? `<p class="hint warnline">Best match is only ${pctS(best.score)}, try re-recording a little slower and clearer.</p>` : ""}
        ${top.map((c, i) => `<div class="cand lc"><input type="radio" name="pk-${eng}" value="${esc(c.text)}" ${i === 0 ? "checked" : ""} aria-label="Use ${esc(c.text)}">
          <div class="grow"><div><b>${esc(c.text)}</b> ${ranked ? `<span class="badge ${c.score >= .8 ? "done" : c.score >= .6 ? "" : "warn"}">${pctS(c.score)} match</span>` : ""} <span class="small faint">${esc(c.source)}, heard ${esc(c.plain || "")}</span></div>
          <div class="row gap wrap pls" data-i="${i}"></div></div></div>`).join("")}
        ${best?.generalization ? `<p class="hint">Generalization: ${Object.values(best.generalization.voices).map(g => `${esc(g.name)} ${pctS(g.bare)} bare / ${pctS(g.sentence)} in a sentence`).join(", ")}</p>` : ""}</div>`;
    }).join("") + `<label class="check small"><input type="checkbox" class="all" ${Object.keys(r.engines).length === 1 ? "checked" : ""}> Use the ${ENGINES[Object.keys(r.engines)[0]]} pick for engines I didn't teach</label>
      <p class="hint">Honest note: a respelling steers the model; it is not a guarantee on every take. Scores compare phonemes (speaker-independent), never “exact”.</p>
      <div class="row gap" style="margin-top:12px"><button class="btn primary save">Save “${esc(r.word)}” <span class="ic"><i class="ph-light ph-check"></i></span></button></div>`;
  if (ranked) $(".ur", el).append(player(r.sample_url, r.sample_duration, "your recording"));
  Object.entries(r.engines).forEach(([eng, x]) => (ranked ? x.top : x.tried).forEach((c, i) => {
    const pl = $(`input[name="pk-${eng}"]`, el)?.closest(".section").querySelector(`.pls[data-i="${i}"]`);
    pl.append(html(`<span class="small faint">word</span>`), player(c.bare_url, null, c.text + " bare"));
    if (c.carrier_url) pl.append(html(`<span class="small faint">sentence</span>`), player(c.carrier_url, null, c.text + " in a sentence"));
  }));
  $$("input[type=radio]", el).forEach(x => x.onchange = () => pick[x.name.slice(3)] = x.value);
  $(".save", el).onclick = guard(async () => {
    const first = Object.keys(r.engines)[0], spoken = { ...(entry?.spoken || {}) };
    for (const k of ["qwen3", "dramabox", "omnivoice"]) if (pick[k]) spoken[k] = pick[k]; else if ($(".all", el).checked && pick[first] && !(pick[first].startsWith("[") && k !== "omnivoice")) spoken[k] = pick[first];
    const body = { word: r.word, hint: st.hint, spoken, learn_job: jobId };
    if (entry) await api(`/api/lexicon/${entry.id}`, { method: "PUT", body }); else await api("/api/lexicon", { method: "POST", body });
    await loadLexicon(); $("#modal").close(); if (S.view === "words") renderWords(); if (S.project) renderStudio(); toast(`“${r.word}” saved, it applies to every generation`);
  });
}

/* Paints the slide-over from the shared poll (pollQueue); called without data it just asks for a fresh poll. */
let queueHtml = "", qDrag = false, qSel = false;
function renderQueue(q) {
  if (!q) { pollQueue(); return; }
  const el = $("#queueBody"), set = q.settings, now = Date.now() / 1000;
  const state = j => j.status === "running" && /^(loading|starting)/.test(j.phase || "") ? "loading model" : j.status;
  const row = (j, active) => `<li class="qi ${j.status}" data-id="${j.id}" ${active && j.status === "queued" ? 'draggable="true"' : ""}>
      <div class="grow"><div class="ql">${esc(j.label || j.kind)}</div>
      <div class="small faint">${esc(ENGINES[j.engine] || j.engine || j.kind)}${j.voice_id ? ", " + esc(voiceName(j.voice_id)) : ""}, <span class="badge ${j.status}">${esc(state(j))}</span>${j.phase && j.status === "running" ? " " + esc(j.phase) : ""}
      ${j.status === "running" ? `, ${dur(now - j.started)} elapsed, ~${dur(j.eta_s)} left` : j.status === "queued" ? `, done in ~${dur(j.eta_done_s)}` : j.finished && j.started ? `, took ${dur(j.finished - j.started)}` : ""}${j.error ? `, ${esc(j.error.slice(0, 120))}` : ""}</div></div>
      ${active && j.status === "queued" ? `<button class="iconbtn up" aria-label="Move up"><i class="ph-light ph-arrow-up"></i></button><button class="iconbtn down" aria-label="Move down"><i class="ph-light ph-arrow-down"></i></button><button class="iconbtn danger cx" aria-label="Cancel"><i class="ph-light ph-x"></i></button>` : ""}
      ${!active && ["error", "cancelled", "interrupted"].includes(j.status) ? `<button class="btn ghost small rt">Retry</button>` : ""}</li>`;
  const ae = document.activeElement;
  if (qDrag || qSel) return;  // a rebuild would break the drag or close the open select
  const out = `<div class="panel-head"><h2>Queue, ${q.active.length} active${q.eta_total_s ? `, about ${dur(q.eta_total_s)}` : ""}</h2><button class="iconbtn close" aria-label="Close queue"><i class="ph-light ph-x"></i></button></div>
    <div class="row gap wrap"><button class="btn ghost small pz">${set.queue_paused ? `<i class="ph-light ph-play"></i>Resume` : `<i class="ph-light ph-pause"></i>Pause`}</button><button class="btn ghost small clr">Clear finished</button></div>
    ${set.queue_paused ? `<p class="hint warnline">Paused, the running item finishes, nothing new starts.</p>` : ""}
    <ol class="qlist act">${q.active.map(j => row(j, true)).join("") || `<li class="faint small">Nothing queued.</li>`}</ol>
    <span class="lbl">Recent</span><ol class="qlist">${q.recent.map(j => row(j, false)).join("") || `<li class="faint small">Nothing finished yet.</li>`}</ol>
    <details class="adv"><summary><i class="ph-light ph-caret-right"></i>Queue options</summary>
      <label class="check small"><input type="checkbox" data-s="smart_order" ${set.smart_order ? "checked" : ""}> Smart order, group by engine to avoid model reloads (project clip order is kept)</label>
      <label class="check small"><input type="checkbox" data-s="unload_when_done" ${set.unload_when_done ? "checked" : ""}> Unload models when the queue finishes</label>
      <label class="check small"><input type="checkbox" data-s="notify" ${set.notify ? "checked" : ""}> macOS notification when the queue finishes</label>
      <label class="inline small" style="margin-top:8px">After a crash/restart, the running item is <select class="select" data-s="on_restart"><option value="requeue" ${set.on_restart === "requeue" ? "selected" : ""}>re-queued</option><option value="interrupted" ${set.on_restart === "interrupted" ? "selected" : ""}>marked interrupted</option></select></label>
      <p class="hint">Real-time factor (compute s per audio s): ${Object.entries(q.rtf).map(([k, v]) => `${esc(ENGINES[k] || k)} ${v}`).join(", ")}</p></details>`;
  if (out === queueHtml && el.firstChild) return;  // unchanged: keep the DOM
  queueHtml = out;
  // rebuilt (it is redrawn every 1.5 s while open): keep "Queue options" open and focus where it was
  const open = $(".adv", el)?.open, li = el.contains(ae) && ae.closest(".qi");
  const key = !el.contains(ae) ? null : (li ? `.qi[data-id="${li.dataset.id}"] ` : "") + (ae.dataset.s ? `[data-s="${ae.dataset.s}"]` : ae.classList.length ? "." + [...ae.classList].at(-1) : ae.tagName.toLowerCase());
  el.innerHTML = out;
  if (open) $(".adv", el).open = true;
  if (key) $(key, el)?.focus();
  $(".close", el).onclick = () => toggleQueue(false);
  const ids = () => $$(".act .qi[draggable]", el).map(x => x.dataset.id);
  const reorder = guard(async list => { await api("/api/queue/reorder", { method: "POST", body: { ids: list } }); renderQueue(); });
  $$(".act .qi", el).forEach(li => {
    const id = li.dataset.id, up = $(".up", li), dn = $(".down", li), cx = $(".cx", li);
    if (up) up.onclick = () => { const a = ids(), i = a.indexOf(id); if (i > 0) { [a[i - 1], a[i]] = [a[i], a[i - 1]]; reorder(a); } };
    if (dn) dn.onclick = () => { const a = ids(), i = a.indexOf(id); if (i < a.length - 1) { [a[i + 1], a[i]] = [a[i], a[i + 1]]; reorder(a); } };
    if (cx) cx.onclick = guard(async () => { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); renderQueue(); });
    li.ondragstart = e => { qDrag = true; e.dataTransfer.setData("text/plain", id); li.classList.add("drag"); };
    li.ondragend = () => { qDrag = false; li.classList.remove("drag"); };
    li.ondragover = e => e.preventDefault();
    li.ondrop = e => { e.preventDefault(); const from = e.dataTransfer.getData("text/plain"); if (from === id) return; const a = ids().filter(x => x !== from); a.splice(a.indexOf(id), 0, from); reorder(a); };
  });
  $$(".qi .rt", el).forEach(b => b.onclick = guard(async () => { const j = await api(`/api/queue/${b.closest(".qi").dataset.id}/retry`, { method: "POST" }); if (j.kind === "clip") trackClip(j); renderQueue(); }));
  $(".pz", el).onclick = guard(async () => { await api("/api/queue/settings", { method: "POST", body: { queue_paused: !set.queue_paused } }); renderQueue(); loadStatus(); });
  $(".clr", el).onclick = guard(async () => { await api("/api/queue/clear", { method: "POST" }); renderQueue(); });
  $$("select[data-s]", el).forEach(x => { x.onmousedown = () => qSel = true; x.onblur = () => qSel = false; });  // its popup may be open
  $$("[data-s]", el).forEach(x => x.onchange = guard(async () => { qSel = false; await api("/api/queue/settings", { method: "POST", body: { [x.dataset.s]: x.type === "checkbox" ? x.checked : x.value } }); renderQueue(); }));
}
/* ---------------- modal ---------------- */
function openModal(content) {
  const m = $("#modal"), b = $("#modalBody");
  b.innerHTML = content;
  $$(".close, .close2", b).forEach(x => x.onclick = closeModal);
  if (!m.open) m.showModal();
  return b;
}
function closeModal() { const m = $("#modal"); if (m.open) m.close(); }

/* ---------------- Quick take (slide-over) ---------------- */
function renderQuick() {
  S.quick ||= { engine: S.meta.default_engine, mode: "voice", voice_id: S.voices.find(v => v.ready)?.id || null, params: {}, qwen: {}, db: {}, emotion: "warm", style: {}, finish: {} };
  $("#quickVoice").innerHTML = `<label class="inline">Voice <select class="select qv" aria-label="Quick take voice">${voiceOptions(S.quick.voice_id)}</select></label>`;
  $("#quickVoice .qv").onchange = e => { S.quick.voice_id = e.target.value; S.quick.mode = "voice"; renderQuick(); };
  const el = $("#quickInspector");
  el.innerHTML = `<div class="pre"></div><div class="se"></div><div class="section fsec"></div>`;
  presetRow($(".pre", el), S.quick, renderQuick);
  sourceEditor($(".se", el), S.quick, () => {}, { getTextArea: () => $("#quickText"), getText: () => $("#quickText").value, getDur: () => S.quickLast?.duration });
  if (S.quickLast) finishSection($(".fsec", el), S.quick, S.quickLast, () => {}, S.voices.find(v => v.id === S.quick.voice_id)?.finish);
  else $(".fsec", el).innerHTML = `<span class="lbl">Finish</span><p class="hint">Applies to your latest quick take once there is one.</p>`;
}
function initQuick() {
  const go = guard(async () => {
    const text = $("#quickText").value.trim();
    if (!text) throw new Error("Type something first");
    const li = html(`<li class="hitem"><div class="small muted">${esc(text.slice(0, 140))}</div><div class="row gap wrap pr"><span class="badge queued">queued</span></div></li>`);
    $("#quickResults").prepend(li);
    const job = await api("/api/quick", { method: "POST", body: { ...S.quick, text } }); refreshQueueSoon();
    track(job, j => {
      const pr = $(".pr", li);
      if (j.status === "done") {
        const q = j.result.qc, badge = q?.wer != null ? (q.flag ? `<span class="badge warn" title="${esc(q.transcript)}">${Math.round(q.wer * 100)}% words off</span>` : `<span class="badge done" title="${esc(q.transcript)}">words match</span>`) : "";
        pr.replaceChildren(player(j.result.url, j.result.duration, "quick take"), html(`<span class="small faint mono">${j.result.elapsed} s</span>`), ...(badge ? [html(badge)] : []), dlButtons(j.result.url, text.slice(0, 40)));
        S.quickLast = { url: j.result.url, duration: j.result.duration };
      }
      else pr.innerHTML = `<span class="badge ${j.status}">${j.status}${j.phase ? ", " + esc(j.phase) : ""}</span>${j.error ? `<span class="small" style="color:var(--bad)">${esc(j.error)}</span>` : ""}`;
    });
  });
  $("#quickGo").onclick = go;
  $("#quickText").onkeydown = e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); go(); } };
}

/* ---------------- panels: queue, history, quick ---------------- */
let openPanelId = null;
function openPanel(name) {
  if (openPanelId === name) { closePanel(); return; }
  closePanel(false);
  openPanelId = name;
  $(`#panel-${name}`).hidden = false; $("#scrim").hidden = false;
  $$(`[data-panel="${name}"]`).forEach(b => b.setAttribute("aria-expanded", "true"));
  if (name === "queue") { if (lastQ) renderQueue(lastQ); pollQueue(); }
  if (name === "history") guard(renderHistory)();
  if (name === "quick") { renderQuick(); $("#quickText").focus(); }
  setTimeout(() => { if (name !== "quick") $(`#panel-${name} button, #panel-${name} input`)?.focus(); }, 30);
}
function closePanel(refocus = true) {
  if (!openPanelId) return;
  const n = openPanelId; openPanelId = null;
  $(`#panel-${n}`).hidden = true; $("#scrim").hidden = true;
  $$(`[data-panel="${n}"]`).forEach(b => b.setAttribute("aria-expanded", "false"));
  if (refocus) $(`[data-panel="${n}"]`)?.focus();
}
const toggleQueue = open => open === false ? closePanel() : openPanel("queue");
const refreshQueueSoon = () => setTimeout(() => { loadStatus(); pollQueue(); }, 300);
const dur = s => s == null ? "" : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;

/* ---------------- job monitor: floating pill + card, fed by the one queue poller the slide-over also uses ---------------- */
const MON = { state: "pill", r: 16, b: 16, noPopup: false, seen: 0 };
try { Object.assign(MON, JSON.parse(localStorage.hushMon || "{}")); } catch { /* private mode or bad JSON */ }
if (!["pill", "card", "hidden"].includes(MON.state)) MON.state = "pill";
MON.seen ||= Date.now() / 1000;  // failures before the first visit are not "new"
const monSave = () => { try { localStorage.hushMon = JSON.stringify(MON); } catch { /* private mode */ } };
const monOpen = new Set(), monLogs = new Map();
let lastQ = null, qPollT = null, qBusy = false, allDoneUntil = 0, monHtml = "";

/* One poller: 1.5 s while a job is active or a queue view is open, otherwise 10 s; paused while the tab is hidden. */
async function pollQueue() {
  if (document.hidden) { clearTimeout(qPollT); return; }  // visibilitychange restarts it
  if (!qBusy) {
    qBusy = true;
    try { onQueue(await api("/api/queue")); } catch { /* server restarting */ } finally { qBusy = false; }
  }
  const fast = lastQ?.active.length || MON.state === "card" || openPanelId === "queue";
  clearTimeout(qPollT); qPollT = setTimeout(pollQueue, fast ? 1500 : 10000);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) pollQueue(); });

function onQueue(q) {
  const prev = lastQ; lastQ = q;
  if (openPanelId === "queue") renderQueue(q);
  if (prev) {
    const was = new Set(prev.active.map(j => j.id));
    if (MON.state === "hidden" && !MON.noPopup && q.active.some(j => !was.has(j.id))) setMon("pill", false);
    const old = new Set(prev.recent.map(j => j.id));  // new in recent = finished since the last poll (even if never seen active)
    if (MON.state === "hidden") for (const j of q.recent.filter(j => !old.has(j.id))) {
      if (j.status === "error") toast(`Failed: ${j.label || j.kind}`, true, { label: "View log", run: () => showJobLog(j.id) });
      else if (j.status === "done") toast(`Done: ${j.label || j.kind}`);
    }
    if (prev.active.length && !q.active.length) { allDoneUntil = Date.now() + 6000; setTimeout(renderMonitor, 6100); }
  }
  renderMonitor();
}

function setMon(state, focus = true) {
  MON.state = state;
  if (state === "card") MON.seen = Date.now() / 1000;
  monSave(); renderMonitor(); pollQueue();
  if (focus && state === "card") $("#jmCard").focus();
  if (focus && state === "pill") $("#jobmon .jm-pill").focus();
}

/* Stored offsets are from the bottom-right corner; shown clamped into the viewport (the stored value is kept). */
function placeMon() {
  const root = $("#jobmon");
  root.style.right = MON.r + "px"; root.style.bottom = MON.b + "px";
  if (root.hidden || matchMedia("(max-width: 600px)").matches && MON.state === "card") return;
  const rc = root.getBoundingClientRect();
  if (rc.left < 8) root.style.right = Math.max(0, MON.r - (8 - rc.left)) + "px";
  if (rc.top < 8) root.style.bottom = Math.max(0, MON.b - (8 - rc.top)) + "px";
}

const monRing = (cls, p) => cls === "busy"
  ? `<svg class="jm-ring ${p == null ? "spin" : ""}" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8" class="bg"/><circle cx="10" cy="10" r="8" class="fg" pathLength="100" stroke-dasharray="${p == null ? "28 100" : `${Math.round(p * 100)} 100`}"/></svg>`
  : `<i class="ph-light ${{ ok: "ph-check-circle", bad: "ph-warning-circle" }[cls] || "ph-pulse"}" aria-hidden="true"></i>`;

function monRow(j, now) {
  const id = esc(j.id), act = j.status === "running", ex = monOpen.has(j.id), lg = monLogs.get(j.id);
  const pct = j.status === "done" ? 100 : j.progress == null ? null : Math.round(j.progress * 100);
  const icon = { done: "ph-check-circle", error: "ph-warning-circle", cancelled: "ph-prohibit", interrupted: "ph-prohibit" }[j.status];
  const meta = j.status === "running" ? [j.phase, j.started && `${dur(now - j.started)} elapsed`, j.eta_s && `about ${dur(j.eta_s)} left`]
    : j.status === "queued" ? ["waiting", j.eta_done_s && `done in about ${dur(j.eta_done_s)}`]
    : [j.duration_s != null && `took ${dur(j.duration_s)}`, j.finished && `finished ${new Date(j.finished * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`];
  return `<li class="jm-row ${esc(j.status)}" data-id="${id}">
    <div class="jm-top">${icon ? `<i class="ph-light ${icon} jm-ic" aria-hidden="true"></i>` : ""}<span class="jm-label" title="${esc(j.label || j.kind)}">${esc(j.label || j.kind)}</span>
      <span class="tag">${esc(ENGINES[j.engine] || j.engine || j.kind)}</span><span class="badge ${esc(j.status)}">${esc(j.status)}</span></div>
    ${act ? `<div class="jm-prog"><div class="jm-bar ${pct == null ? "ind" : ""}" role="progressbar" aria-label="Progress"${pct == null ? "" : ` aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"`}><i style="width:${pct ?? 100}%"></i></div><span class="jm-pct">${pct == null ? "" : pct + "%"}</span></div>` : ""}
    <div class="jm-meta">${esc(meta.filter(Boolean).join(", "))}</div>
    <div class="jm-acts"><button class="btn ghost small" data-a="tog" data-k="tog-${id}" aria-expanded="${ex}" aria-controls="jmx-${id}"><i class="ph-light ph-caret-right"></i>${j.status === "error" ? "Error" : "Details"}</button>
      ${j.status === "queued" ? `<button class="btn ghost small danger" data-a="cancel" data-k="cancel-${id}">Cancel</button>` : ""}
      ${["error", "cancelled", "interrupted"].includes(j.status) ? `<button class="btn ghost small" data-a="retry" data-k="retry-${id}"><i class="ph-light ph-arrow-clockwise"></i>Retry</button>` : ""}</div>
    ${ex ? `<div class="jm-x" id="jmx-${id}">${j.error ? `<p class="jm-err">${esc(j.error)}</p>` : ""}
      <div class="row gap"><button class="btn ghost small" data-a="log" data-k="log-${id}">${lg == null ? "Show log" : "Refresh log"}</button>${lg ? `<button class="btn ghost small" data-a="copy" data-k="copy-${id}"><i class="ph-light ph-copy"></i>Copy</button>` : ""}</div>
      ${lg != null ? `<pre class="jm-log mono" tabindex="0" aria-label="Job log" data-k="pre-${id}">${esc(lg || "No log lines yet.")}</pre>` : ""}</div>` : ""}
  </li>`;
}

function renderMonitor() {
  const root = $("#jobmon"), q = lastQ;
  root.hidden = MON.state === "hidden"; root.dataset.state = MON.state;
  $(".jm-nopop", root).checked = MON.noPopup;
  if (q) {
    const run = q.active.filter(j => j.status === "running"), waiting = q.active.length - run.length;
    const errs = q.recent.filter(j => j.status === "error" && j.finished > MON.seen).length;
    const [cls, txt] = q.active.length ? ["busy", `${run.length} running, ${waiting} queued`] : errs ? ["bad", `${errs} failed`]
      : Date.now() < allDoneUntil ? ["ok", "All done"] : ["idle", ""];
    const pill = $(".jm-pill", root);
    pill.className = `jm-pill ${cls}`; pill.setAttribute("aria-expanded", String(MON.state === "card"));
    pill.innerHTML = `${monRing(cls, run[0]?.progress)}${txt ? `<span>${esc(txt)}</span>` : ""}`;
    pill.setAttribute("aria-label", `Job monitor, ${txt || "no active jobs"}`); pill.title = txt || "Job monitor";
    $(".jm-title", root).textContent = q.active.length ? `Jobs, ${run.length} running, ${waiting} queued` : "Jobs";
    const list = $(".jm-list", root), sel = getSelection();
    if (MON.state === "card" && !(sel && !sel.isCollapsed && list.contains(sel.anchorNode))) {  // never wipe a selection
      const now = Date.now() / 1000;
      const out = [...q.active, ...q.recent].map(j => monRow(j, now)).join("") || `<li class="jm-empty">No jobs yet. Generations, previews and model loads show up here.</li>`;
      if (out === monHtml) { placeMon(); return; }  // unchanged: keep the DOM (hover, clicks in flight)
      monHtml = out;
      const k = document.activeElement?.closest?.("#jobmon [data-k]")?.dataset.k, top = list.scrollTop;
      const pres = Object.fromEntries($$(".jm-log", list).map(x => [x.dataset.k, x.scrollTop]));
      list.innerHTML = out;
      list.scrollTop = top;
      $$(".jm-log", list).forEach(x => { if (pres[x.dataset.k] != null) x.scrollTop = pres[x.dataset.k]; });
      if (k) $(`[data-k="${k}"]`, list)?.focus();
    }
  }
  placeMon();
}

async function loadJobLog(id) {
  const d = await api(`/api/jobs/${encodeURIComponent(id)}/log`);
  const t = x => new Date(x.t * 1000).toLocaleTimeString([], { hour12: false });
  monLogs.set(id, [...d.log.map(x => `${t(x)}  ${x.text}`), ...(d.error_detail ? ["", d.error_detail] : [])].join("\n"));
  renderMonitor();
}
const showJobLog = guard(async id => {
  monOpen.add(id); setMon("card");
  await loadJobLog(id);
  $(`#jobmon .jm-row[data-id="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "nearest" });
});

function initMonitor() {
  const root = $("#jobmon"), head = $(".jm-head", root);
  $(".jm-pill", root).onclick = () => setMon(MON.state === "card" ? "pill" : "card");
  $("[data-m=collapse]", root).onclick = () => setMon("pill");
  $("[data-m=hide]", root).onclick = () => { setMon("hidden"); $("#queueBtn").focus(); toast("Job monitor hidden. The Queue button or Cmd K brings it back."); };
  $("[data-m=full]", root).onclick = () => openPanel("queue");
  $(".jm-nopop", root).onchange = e => { MON.noPopup = e.target.checked; monSave(); };
  root.addEventListener("keydown", e => { if (e.key === "Escape" && MON.state === "card") { e.stopPropagation(); setMon("pill"); } });
  $(".jm-list", root).onclick = guard(async e => {
    const b = e.target.closest("[data-a]"); if (!b) return;
    const id = b.closest(".jm-row").dataset.id, a = b.dataset.a;
    if (a === "tog") { monOpen.has(id) ? monOpen.delete(id) : monOpen.add(id); renderMonitor(); }
    if (a === "log") await loadJobLog(id);
    if (a === "copy") { await navigator.clipboard.writeText(monLogs.get(id) || ""); toast("Log copied"); }
    if (a === "cancel") { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); pollQueue(); }
    if (a === "retry") { const j = await api(`/api/queue/${id}/retry`, { method: "POST" }); if (j.kind === "clip") trackClip(j); pollQueue(); }
  });
  head.onpointerdown = e => {  // drag by the header; the card keeps its bottom-right anchor
    if (e.button !== 0 || e.target.closest("button") || matchMedia("(max-width: 600px)").matches) return;
    const rc = root.getBoundingClientRect(), x0 = e.clientX, y0 = e.clientY, r0 = innerWidth - rc.right, b0 = innerHeight - rc.bottom;
    head.setPointerCapture(e.pointerId); root.classList.add("dragging");
    head.onpointermove = m => {
      MON.r = Math.round(Math.min(Math.max(0, r0 - (m.clientX - x0)), innerWidth - rc.width));
      MON.b = Math.round(Math.min(Math.max(0, b0 - (m.clientY - y0)), innerHeight - rc.height));
      placeMon();
    };
    head.onpointerup = head.onpointercancel = () => { head.onpointermove = null; root.classList.remove("dragging"); monSave(); };
  };
  addEventListener("resize", placeMon);
  renderMonitor(); pollQueue();
}

/* ---------------- status ---------------- */
async function loadStatus() {
  try { S.status = await api("/api/status"); } catch { S.status = null; }
  const s = S.status, qc = $("#queueCount");
  if (s) { qc.hidden = !s.queue && !s.queue_paused; qc.textContent = s.queue_paused ? `${s.queue} paused` : s.queue; }
  if (S.view === "settings" && !document.activeElement?.closest("#settingsGrid")) renderSettings();
}
let settingsBusy = false;
async function renderSettings() {
  if (settingsBusy) return; settingsBusy = true;
  try { await renderSettingsInner(); } finally { settingsBusy = false; }
}
async function renderSettingsInner() {
  const s = S.status, g = $("#settingsGrid"), th = document.documentElement.dataset.theme;
  const sw = { dark: ["#0a0a0b", "#141416", "#a970ff", "#ffffff"], light: ["#f4f4f7", "#ffffff", "#c2255c", "#1b1b1f"], kawaii: ["#ffe8f1", "#ff5c9a", "#b9a7ff", "#8fe3c8"] };
  const appearance = `<div class="card wide"><h2>Appearance</h2><div class="theme-pick" role="radiogroup" aria-label="Theme">${THEMES.map(t => `<button data-theme-pick="${t}" aria-pressed="${t === th}"><span class="sw">${sw[t].map(c => `<span style="background:${c}"></span>`).join("")}</span>${THEME_NAMES[t]}</button>`).join("")}</div>
    <p class="hint">Also in the nav (the half circle) and the command palette. Saved on this Mac.</p></div>`;
  if (!s) { g.innerHTML = appearance + `<div class="err-inline"><i class="ph-light ph-warning-circle"></i>Server unreachable. Is Hush running?</div>`; bindTheme(g); return; }
  if (!g.children.length) g.innerHTML = appearance + skel(3, 160);
  const [jobs, M] = await Promise.all([api("/api/jobs").catch(() => []), api("/api/models").catch(() => null)]);
  const o = s.omnivoice;
  const gb = x => x == null ? "n/a" : `${x.toFixed(1)} GB`;
  const wk = n => M?.workers?.[n] || {};
  const rowsHtml = M ? M.models.map(r => `<li class="mrow"><span class="grow"><b>${esc(r.label)}</b><br><span class="small faint">${esc(r.about)}, about ${r.est_gb} GB</span>${r.error ? `<br><span class="small" style="color:var(--bad)">${esc(r.error)}</span>` : ""}</span>
      <span class="badge ${r.state === "ready" ? "done" : r.state === "loading" ? "running" : r.state === "error" ? "error" : ""}">${r.state}</span>
      <button class="btn ghost small" data-m="${r.id}" data-a="load" ${r.state === "ready" || r.state === "loading" ? "disabled" : ""}>Load</button>
      <button class="btn ghost small danger" data-m="${r.id}" data-a="unload" ${r.state === "ready" ? "" : "disabled"}>Unload</button></li>`).join("") : "";
  const procs = M ? Object.entries(M.processes).map(([k, p]) => `<dt>${k}</dt><dd>${p.pid ? `pid ${p.pid}, ${gb(p.footprint_gb)}` : "not running"}</dd>`).join("") : "";
  g.innerHTML = appearance + `
    <div class="card wide"><div class="row wrap gap"><h2 class="grow" style="margin:0">Models, ${M ? `${gb(M.total_gb)} in use` : "status unknown"} <span class="small faint">(warning above ${M?.warn_gb ?? 52} GB of 64)</span></h2>
        <button class="btn ghost small danger" id="unloadAll"><i class="ph-light ph-eject"></i>Unload all</button>
        <button class="btn ghost small" id="backupDb" title="Consistent copy of data/studio.db"><i class="ph-light ph-database"></i>Back up database</button></div>
      <ul class="mlist">${rowsHtml}</ul><dl class="kv">${procs}</dl>
      <div class="row gap wrap">${["qwen3", "dramabox"].map(n => `<span class="small faint mono">${n} worker</span>${wk(n).online ? `<button class="btn ghost small danger" data-w="${n}" data-wa="stop">Stop</button>` : `<button class="btn ghost small" data-w="${n}" data-wa="start" ${wk(n).script ? "" : "disabled"}>Start</button>`}`).join("")}</div>
      <p class="hint">Footprint is physical memory including GPU. DramaBox includes Gemma; Gemma alone is about 24 GB. Generations start and load what they need.</p></div>
    <div class="card"><h2>AI director</h2><dl class="kv"><dt>model</dt><dd>Gemma 3 12B (bundled with DramaBox)</dd></dl>
      <p class="hint">Used by Tune with AI, Direct all lines and Shorten to fit. Gemma reuses the copy inside the DramaBox worker, never loaded twice.</p></div>
    <div class="card"><h2>OmniVoice</h2>
      <dl class="kv"><dt>state</dt><dd>${o.loaded ? "loaded" : o.loading ? "loading" : o.error ? "error" : "not loaded"}</dd><dt>device</dt><dd>${esc(o.device || "n/a")}, fp16</dd>
      <dt>whisper</dt><dd>${o.asr_loaded ? "loaded" : "loads on first transcribe"}</dd><dt>normalize</dt><dd>${s.normalize_available ? "available" : "unavailable (pynini)"}</dd>${o.error ? `<dt>error</dt><dd>${esc(o.error)}</dd>` : ""}</dl></div>
    <div class="card"><h2>Workers</h2>
      <dl class="kv"><dt>qwen3</dt><dd class="mono small">${esc(s.qwen3.url)}, ${esc(s.qwen3.state)}</dd><dt>dramabox</dt><dd class="mono small">${esc(s.dramabox.url)}, ${esc(s.dramabox.state)}</dd></dl>
      <p class="hint">Logs: harness/data/qwen3.log, harness/data/dramabox.log</p></div>
    <div class="card wide"><h2>Recent jobs</h2>
      <ul class="joblist">${jobs.slice(0, 14).map(j => `<li><span class="badge ${j.status}">${j.status}</span><span class="lbl2">${esc(j.kind)}: ${esc(j.label)}${j.error ? ", " + esc(j.error) : ""}</span><span class="mono faint small">${j.finished && j.started ? (j.finished - j.started).toFixed(1) + " s" : ""}</span></li>`).join("") || `<li class="faint">Nothing yet.</li>`}</ul></div>`;
  bindTheme(g);
  $$("[data-m]", g).forEach(b => b.onclick = guard(async () => {
    const r = M.models.find(x => x.id === b.dataset.m);
    if (b.dataset.a === "load" && M.total_gb + r.est_gb > M.warn_gb) {
      const others = M.models.filter(x => x.state === "ready" && x.id !== r.id).map(x => x.label).join(", ");
      if (!confirm(`Loading ${r.label} (about ${r.est_gb} GB) would bring memory to about ${(M.total_gb + r.est_gb).toFixed(0)} GB (warning at ${M.warn_gb} GB of 64).\n\nOK unloads the others first (${others || "none"}). Cancel aborts.`)) return;
      await api("/api/models/unload_all", { method: "POST" });
    }
    const res = await api(`/api/models/${b.dataset.m}/${b.dataset.a}`, { method: "POST" });
    toast(res.note || `${r.label}: ${b.dataset.a} requested`); setTimeout(loadStatus, 800);
  }));
  $$("[data-w]", g).forEach(b => b.onclick = guard(async () => { await api(`/api/workers/${b.dataset.w}/${b.dataset.wa}`, { method: "POST" }); toast(`${b.dataset.w} worker: ${b.dataset.wa}`); setTimeout(loadStatus, 1500); }));
  $("#backupDb", g).onclick = guard(async () => { const r = await api("/api/backup", { method: "POST" }); toast(`Backed up to ${r.path.split("/harness/")[1] || r.path} (${Math.round(r.size / 1024)} KB)`); });
  $("#unloadAll", g).onclick = guard(async () => { if (!confirm("Unload every model (OmniVoice, Qwen3, DramaBox, Gemma)?")) return; await api("/api/models/unload_all", { method: "POST" }); toast("Unloading all models"); setTimeout(loadStatus, 1500); });
}
function bindTheme(g) { $$("[data-theme-pick]", g).forEach(b => b.onclick = () => applyTheme(b.dataset.themePick)); }

/* ---------------- command palette ---------------- */
/* Fuzzy subsequence match; contiguous runs and word starts score higher. */
function fuzzy(q, s) {
  q = q.toLowerCase(); const t = s.toLowerCase();
  if (!q) return { score: 0, idx: [] };
  let i = 0, score = 0, last = -2; const idx = [];
  for (let k = 0; k < t.length && i < q.length; k++) if (t[k] === q[i]) { score += (k === last + 1 ? 3 : 1) + (k === 0 || /\W/.test(t[k - 1]) ? 2 : 0); idx.push(k); last = k; i++; }
  return i === q.length ? { score: score - t.length * 0.01, idx } : null;
}
const hlMatch = (s, idx) => [...s].map((c, k) => idx.includes(k) ? `<b>${esc(c)}</b>` : esc(c)).join("");
let palItems = [], palSel = 0, palProjects = null;
function paletteActions() {
  const A = (label, icon, run, k = "") => ({ label, icon, run, k, kind: "action" });
  const inStudio = S.view === "studio" && S.project && !$("#studio").hidden;
  return [
    A("Go to Projects", "ph-folders", () => location.hash = "projects"), A("Go to Studio", "ph-microphone-stage", () => location.hash = "studio"),
    A("Go to Voices", "ph-users-three", () => location.hash = "voices"), A("Go to Pronunciation", "ph-ear", () => location.hash = "words"),
    A("Go to Settings", "ph-gear-six", () => location.hash = "settings"), A("Create voice", "ph-plus", () => location.hash = "voices/create"),
    A("New project", "ph-file-plus", async () => { await flushSave(); localStorage.removeItem("lastProject"); S.project = null; location.hash = "studio"; showComposer(null); }),
    A("Quick take", "ph-lightning", () => openPanel("quick")), A("Open queue", "ph-stack", () => openPanel("queue")), A("Show job monitor", "ph-pulse", () => setMon("card")), A("Open history", "ph-clock-counter-clockwise", () => openPanel("history")),
    A("Teach a word", "ph-microphone", () => teachWizard()),
    ...THEMES.map(t => A(`Theme: ${THEME_NAMES[t]}`, "ph-circle-half", () => applyTheme(t))),
    A("Keyboard shortcuts", "ph-keyboard", cheatsheet, "?"),
    ...(inStudio ? [A("Generate all lines (plan first)", "ph-play", () => planDialog("all")), A("Regenerate stale lines", "ph-arrows-clockwise", () => planDialog("stale")),
      A("Fit all lines to their slots", "ph-arrows-in-line-horizontal", fitAll), A("Project settings", "ph-sliders-horizontal", projectSettings),
      A("Loudness report", "ph-gauge", loudnessReport), A("Direct all lines with AI", "ph-sparkle", directAll),
      A("Export joined WAV", "ph-download-simple", () => download(`/api/projects/${S.project.id}/export.wav`)), A("Export subtitles SRT", "ph-subtitles", () => download(`/api/projects/${S.project.id}/export.srt`)),
      A("Toggle video preview", "ph-film-strip", () => { videoOpen = !videoOpen; renderVideoPanel(); })] : []),
  ];
}
async function openPalette() {
  const d = $("#palette");
  if (d.open) return;
  $("#palInput").value = ""; d.showModal();
  palProjects = null; paintPalette();
  palProjects = await api("/api/projects").catch(() => []);
  if (d.open) paintPalette();
}
function paintPalette() {
  const q = $("#palInput").value.trim();
  const items = [...paletteActions(),
    ...(palProjects || []).map(p => ({ label: p.name, icon: "ph-folder", kind: "project", k: "project", run: async () => { await openProject(p.id); location.hash = "studio"; } })),
    ...S.voices.map(v => ({ label: v.name, icon: "ph-user-sound", kind: "voice", k: "voice", run: () => { location.hash = "voices"; setTimeout(() => editVoice(v.id), 50); } })),
    ...S.lexicon.map(e => ({ label: e.word, icon: "ph-ear", kind: "word", k: e.spoken?.qwen3 ? `word, said ${e.spoken.qwen3}` : "word", run: () => { location.hash = "words"; } }))];
  palItems = items.map(x => ({ ...x, m: fuzzy(q, x.label) })).filter(x => x.m).sort((a, b) => b.m.score - a.m.score).slice(0, 40);
  palSel = 0; drawPal();
}
function drawPal() {
  $("#palList").innerHTML = palItems.length ? palItems.map((x, i) => `<li role="option" id="pal-${i}" aria-selected="${i === palSel}" data-i="${i}"><i class="ph-light ${x.icon}"></i><span>${hlMatch(x.label, x.m.idx)}</span><span class="k">${esc(x.k)}</span></li>`).join("")
    : `<li class="faint">${palProjects ? "Nothing matches." : "Loading"}</li>`;
  $("#palInput").setAttribute("aria-activedescendant", `pal-${palSel}`);
  $(`#pal-${palSel}`)?.scrollIntoView({ block: "nearest" });
  $$("#palList [data-i]").forEach(li => li.onclick = () => runPal(+li.dataset.i));
}
function runPal(i) { const x = palItems[i]; if (!x) return; $("#palette").close(); guard(async () => x.run())(); }
function cheatsheet() {
  const K = [["Cmd K", "Command palette"], ["?", "This list"], ["J or Down", "Next line"], ["K or Up", "Previous line"], ["Space", "Play or pause the selected take"],
    ["Cmd Enter", "Generate the selected line"], ["Esc", "Close a panel or dialog"]];
  openModal(`<div class="modal-head"><h2>Keyboard shortcuts</h2><button class="iconbtn close" aria-label="Close"><i class="ph-light ph-x"></i></button></div>
    <div class="cheat">${K.map(([k, v]) => `<span>${k.split(" or ").map(x => x.split(" ").map(y => `<kbd>${y}</kbd>`).join(" ")).join(" or ")}</span><span>${v}</span>`).join("")}</div>
    <p class="hint" style="margin-top:14px">Line shortcuts work in Studio when you are not typing in a field. Cmd Enter also works inside a line.</p>`);
}
function initKeys() {
  $("#palInput").oninput = paintPalette;
  $("#palInput").onkeydown = e => {
    if (e.key === "ArrowDown") { e.preventDefault(); palSel = Math.min(palItems.length - 1, palSel + 1); drawPal(); }
    if (e.key === "ArrowUp") { e.preventDefault(); palSel = Math.max(0, palSel - 1); drawPal(); }
    if (e.key === "Enter") { e.preventDefault(); runPal(palSel); }
  };
  $("#palette").addEventListener("click", e => { if (e.target.id === "palette") $("#palette").close(); });
  $("#modal").addEventListener("click", e => { if (e.target.id === "modal") closeModal(); });
  document.addEventListener("keydown", e => {
    if (!(e.target instanceof Element)) return;
    const mod = e.metaKey || e.ctrlKey, typing = e.target.closest("input, textarea, select, [contenteditable]");
    if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); openPalette(); return; }
    if ($("#modal").open || $("#palette").open) return;
    if (e.key === "Escape" && openPanelId) { closePanel(); return; }
    const studio = S.view === "studio" && S.project && !$("#studio").hidden && !openPanelId;
    if (mod && e.key === "Enter" && studio && cur() && !e.target.closest("#panel-quick")) { e.preventDefault(); guard(() => generateClip(cur()))(); return; }
    if (mod && !e.shiftKey && e.key.toLowerCase() === "z" && studio && !typing && S.undo.length) { e.preventDefault(); guard(undo)(); return; }
    if (typing || mod || e.altKey) return;
    if (e.key === "?") { e.preventDefault(); cheatsheet(); return; }
    if (!studio) return;
    const cs = S.project.clips, i = cs.findIndex(c => c.id === S.sel);
    if (["j", "ArrowDown"].includes(e.key) && i < cs.length - 1) { e.preventDefault(); select(cs[i + 1].id, { scroll: true }); }
    else if (["k", "ArrowUp"].includes(e.key) && i > 0) { e.preventDefault(); select(cs[i - 1].id, { scroll: true }); }
    else if (e.key === " " && !e.target.closest("button, a, summary, [tabindex]")) { const t = activeTake(cur()); if (t) { e.preventDefault(); toggle(t.url, $("#inspector .player")); } }
  });
}

/* ---------------- router ---------------- */
const VIEWS = ["projects", "studio", "voices", "words", "settings"];
async function route() {
  const [v, sub] = (location.hash.slice(1) || "studio").split("/");
  const old = { create: ["voices", "create"], quick: ["studio"], history: ["studio"] }[v];  // links from before Hush
  const [view, sub2] = old || [v, sub];
  S.view = VIEWS.includes(view) ? view : "studio";
  closeModal(); closeMenus();
  $$(".view").forEach(x => x.hidden = x.id !== `view-${S.view}`);
  $$(".tabs a").forEach(a => a.dataset.view === S.view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (v === "quick") openPanel("quick"); if (v === "history") openPanel("history");
  document.title = `${{ projects: "Projects", studio: S.project?.name || "Studio", voices: "Voices", words: "Pronunciation", settings: "Settings" }[S.view]} | Hush`;
  if (S.view === "voices") {
    const create = (sub2 || "") === "create";
    $("#voicesHome").hidden = create; $("#voicesCreate").hidden = !create;
    if (create) renderCreate(); else await loadInto($("#voiceGrid"), skel(6, 200), async () => { await loadVoices(); renderVoices(); });
  }
  if (S.view === "settings") renderSettings();
  if (S.view === "projects") await loadInto($("#projList"), skel(4, 120), renderProjects);
  if (S.view === "words") await loadInto($("#wordList"), skel(4, 140), async () => { await loadLexicon(); renderWords(); });
  if (S.view === "studio" && S.project && !$("#studio").hidden) renderStudio();
}

(async function init() {
  const t0 = document.documentElement.dataset.theme;
  applyTheme(t0, false);
  $("#themeBtn").onclick = nextTheme;
  $("#paletteBtn").onclick = openPalette;
  $$("[data-panel]").forEach(b => b.onclick = () => openPanel(b.dataset.panel));
  $("#queueBtn").addEventListener("click", () => { if (MON.state === "hidden") setMon("pill"); });  // restores a hidden monitor
  initMonitor();
  $$("[data-open]").forEach(b => b.onclick = () => openPanel(b.dataset.open));
  $$("[data-close]").forEach(b => b.onclick = () => closePanel());
  $("#scrim").onclick = () => closePanel();
  seg($("#voiceFilter"), "all", v => { S.voiceFilter = v; renderVoices(); });
  seg($("#createMode"), "describe", v => { S.createMode = v; renderCreate(); });
  $("#lineList").innerHTML = skel(4, 64);
  try {
    [S.meta] = await Promise.all([api("/api/meta"), loadVoices(), loadStatus(), loadLexicon()]);
  } catch (e) {
    $("#main").insertAdjacentHTML("afterbegin", `<div class="err-inline"><i class="ph-light ph-warning-circle"></i>Hush could not reach its server (${esc(e.message)}). Start it with Hush.app, then reload.</div>`);
    return;
  }
  // first-run theme comes from the server if this browser has none saved
  if (!localStorage.hushTheme) api("/api/prefs").then(p => p.theme && p.theme !== t0 && applyTheme(p.theme, false)).catch(() => {});
  initStudio(); initQuick(); initKeys();
  $("#teachBtn").onclick = () => teachWizard();
  $("#lexImport").onchange = guard(async e => { const f = e.target.files[0]; e.target.value = ""; if (f) await lexImport(f); });
  $("#projNew").onclick = guard(async () => { await flushSave(); localStorage.removeItem("lastProject"); S.project = null; location.hash = "studio"; showComposer(null); });
  let pst = null; $("#projSearch").oninput = () => { clearTimeout(pst); pst = setTimeout(guard(renderProjects), 250); };
  $("#histSearch").oninput = () => { clearTimeout(pst); pst = setTimeout(guard(renderHistory), 300); };
  seg($("#histKind"), "all", v => { S.histKind = v; guard(renderHistory)(); });
  await loadProjects();
  addEventListener("hashchange", route);
  await route();
  setInterval(loadStatus, 3000);
  $("#modal").addEventListener("close", () => { if (!$("#modal").open) $("#modalBody").innerHTML = ""; });  // close fires async: a dialog reopened meanwhile keeps its content
})();
