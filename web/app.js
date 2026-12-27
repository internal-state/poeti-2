/*
 * app.js - Poeti 2 offline browser & PWA controller.
 * Zero inline scripts, zero dynamic innerHTML, Web Worker inference, hardened localStorage & postcard decoding.
 */

import { Poeti2Model, buildMidiFile, detectHarmonyPitchClasses } from "./poeti2.js?v=252";
import { Poeti2Synth, stateToVitalityValue } from "./synth.js?v=252";

const WEIGHTS_URL = "./poeti_2_f16.bin?v=252";
const VOCAB_URL = "./poeti_2_vocab.json?v=252";
const WORKER_URL = "./worker.js?v=252";
const IS_EMBEDDED = (() => {
  try { return window.self !== window.top; } catch (_) { return true; }
})();
const STORAGE_KEY_STATE = "poeti2_vitality_v2";
const STORAGE_KEY_KEEPSAKES = "poeti2_keepsakes_v2";
const MAX_KEEPSAKES = 40;
const VALID_STATES = new Set(["warm", "quiet", "fading"]);

const synth = new Poeti2Synth();
let backend = null; // { mode: 'worker'|'direct', call(cmd, payload) }
let isBusy = false;
let recordedNotes = [];
let autoAnswerTimer = null;
let currentMoment = null;
let vitalityOverride = "auto";
let currentVitalityName = "warm";
let currentVitalityVal = 1.0;
let deferredInstallPrompt = null;
let lastFocusedBeforeDrawer = null;
const prefersReducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// DOM refs
const mainEl = document.querySelector("main");
const lampEl = document.getElementById("lamp");
const vitalityTagEl = document.getElementById("vitalityTag");
const whisperBox = document.getElementById("whisperBox");
const whisperMain = document.getElementById("whisperMain");
const whisperSub = document.getElementById("whisperSub");
const loadBarWrap = document.getElementById("loadBarWrap");
const loadBar = document.getElementById("loadBar");
const retryLoadBtn = document.getElementById("retryLoadBtn");
const promptEcho = document.getElementById("promptEcho");
const poemBox = document.getElementById("poemBox");
const stageActions = document.getElementById("stageActions");
const replayBtn = document.getElementById("replayBtn");
const keepBtn = document.getElementById("keepBtn");
const midiBtn = document.getElementById("midiBtn");
const wavBtn = document.getElementById("wavBtn");
const shareBtn = document.getElementById("shareBtn");
const keyboardEl = document.getElementById("keyboard");
const motifReadout = document.getElementById("motifReadout");
const answerBtn = document.getElementById("answerBtn");
const listenBtn = document.getElementById("listenBtn");
const stopBtn = document.getElementById("stopBtn");
const notebookForm = document.getElementById("notebookForm");
const notebookInput = document.getElementById("notebookInput");
const sendBtn = document.getElementById("sendBtn");
const keepsakeCountEl = document.getElementById("keepsakeCount");
const keepsakeDrawer = document.getElementById("keepsakeDrawer");
const keepsakeList = document.getElementById("keepsakeList");
const aboutDrawer = document.getElementById("aboutDrawer");
const closeKeepsakesBtn = document.getElementById("closeKeepsakesBtn");
const closeAboutBtn = document.getElementById("closeAboutBtn");
const autoAnswerToggle = document.getElementById("autoAnswerToggle");
const moonlightToggle = document.getElementById("moonlightToggle");
const resetDataBtn = document.getElementById("resetDataBtn");
const postcardBanner = document.getElementById("postcardBanner");
const playPostcardBtn = document.getElementById("playPostcardBtn");
const dismissPostcardBtn = document.getElementById("dismissPostcardBtn");
const offlineBadge = document.getElementById("offlineBadge");
const toastEl = document.getElementById("toast");

// ------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------
let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = String(msg || "");
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2500);
}

function sanitizeState(s) {
  const v = typeof s === "string" ? s.trim().toLowerCase() : "";
  return VALID_STATES.has(v) ? v : "warm";
}

function clampNum(val, fallback, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

// ------------------------------------------------------------------
// Model Backend (ES Module Web Worker with heartbeat watchdog & chunked async fallback)
// ------------------------------------------------------------------
const WORKER_LOAD_TIMEOUT_MS = 120_000;
const WORKER_IDLE_TIMEOUT_MS = 60_000; // resets on every heartbeat (prefill every 8 toks, gen every 12 toks)
const WORKER_HARD_TIMEOUT_MS = 300_000;

async function spawnWorkerBackend(onProgress) {
  const worker = new Worker(WORKER_URL, { type: "module" });
  let reqId = 1;
  let alive = true;
  const pending = new Map();

  const clearTimers = (entry) => {
    if (entry.idleTimer) clearTimeout(entry.idleTimer);
    if (entry.hardTimer) clearTimeout(entry.hardTimer);
  };

  const failAll = (reason) => {
    alive = false;
    for (const entry of pending.values()) {
      clearTimers(entry);
      entry.reject(new Error(reason));
    }
    pending.clear();
  };

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "progress") {
      if (onProgress) onProgress(msg.value);
      return;
    }
    if (msg.type === "heartbeat" || msg.type === "phase") {
      const entry = pending.get(msg.id);
      if (entry) {
        if (entry.resetIdle) entry.resetIdle();
        if (msg.type === "phase" && entry.onPhase) entry.onPhase(msg.phase);
      }
      return;
    }
    const entry = pending.get(msg.id);
    if (!entry) return;
    clearTimers(entry);
    pending.delete(msg.id);
    if (msg.ok) entry.resolve(msg.result);
    else entry.reject(new Error(msg.error || "Worker inference failed"));
  };

  worker.onerror = (err) => {
    failAll((err && err.message) || "Worker crashed");
  };

  worker.onmessageerror = () => {
    failAll("Worker message deserialization failed");
  };

  const rawCall = (cmd, payload = {}, timeoutMs = WORKER_IDLE_TIMEOUT_MS, onPhase = null) =>
    new Promise((resolve, reject) => {
      if (!alive) {
        reject(new Error("Worker is no longer alive"));
        return;
      }
      const id = reqId++;
      const entry = { resolve, reject, idleTimer: null, hardTimer: null, onPhase, resetIdle: null };
      const onTimeout = () => {
        pending.delete(id);
        clearTimers(entry);
        alive = false;
        try { worker.terminate(); } catch (_) {}
        reject(new Error("Worker timed out"));
      };
      entry.resetIdle = () => {
        if (entry.idleTimer) clearTimeout(entry.idleTimer);
        entry.idleTimer = setTimeout(onTimeout, timeoutMs);
      };
      entry.resetIdle();
      entry.hardTimer = setTimeout(onTimeout, Math.max(timeoutMs, WORKER_HARD_TIMEOUT_MS));
      pending.set(id, entry);
      try {
        worker.postMessage({ id, cmd, ...payload });
      } catch (err) {
        clearTimers(entry);
        pending.delete(id);
        alive = false;
        reject(err);
      }
    });

  await rawCall("load", { weightsUrl: WEIGHTS_URL, vocabUrl: VOCAB_URL }, WORKER_LOAD_TIMEOUT_MS);
  return {
    mode: "worker",
    isAlive: () => alive,
    cancel: () => {
      failAll("Cancelled");
      try { worker.terminate(); } catch (_) {}
    },
    terminate: () => {
      alive = false;
      try { worker.terminate(); } catch (_) {}
    },
    call: rawCall,
  };
}

async function loadDirectBackend(onProgress) {
  const directModel = await Poeti2Model.load(WEIGHTS_URL, VOCAB_URL, { onProgress });
  let cancelToken = 0;
  return {
    mode: "direct",
    isAlive: () => true,
    cancel: () => { cancelToken++; },
    terminate: () => { cancelToken++; },
    async call(cmd, payload = {}, _timeoutMs = WORKER_IDLE_TIMEOUT_MS, onPhase = null) {
      const myToken = ++cancelToken;
      const shouldCancel = () => myToken !== cancelToken;
      await new Promise((r) => setTimeout(r, 16));
      if (shouldCancel()) throw new Error("Cancelled");
      const opts = { ...(payload.options || {}), onPhase, shouldCancel };
      if (cmd === "respondToText") return directModel.respondToTextAsync(payload.text, opts);
      if (cmd === "respondToMusic") return directModel.respondToMusicAsync(payload.notes, opts);
      if (cmd === "composeMiniature") return directModel.respondToMusicAsync([], opts);
      throw new Error(`Unknown command: ${cmd}`);
    },
  };
}

async function loadModelBackend(onProgress) {
  let active = null;
  if (typeof Worker !== "undefined") {
    try {
      active = await spawnWorkerBackend(onProgress);
    } catch (_) {
      active = null;
    }
  }
  if (!active) {
    active = await loadDirectBackend(onProgress);
  }

  return {
    get mode() { return active.mode; },
    cancelActive() {
      try { active.cancel(); } catch (_) {}
    },
    async call(cmd, payload = {}, onPhase = null) {
      try {
        if (!active.isAlive()) {
          throw new Error("Worker suspended");
        }
        return await active.call(cmd, payload, WORKER_IDLE_TIMEOUT_MS, onPhase);
      } catch (firstErr) {
        const msg = (firstErr && firstErr.message) || "";
        if (msg === "Cancelled" || msg === "Worker timed out") throw firstErr;
        // Auto-recover seamlessly if mobile OS killed a backgrounded Worker
        try { active.terminate(); } catch (_) {}
        try {
          active = typeof Worker !== "undefined" ? await spawnWorkerBackend(null) : await loadDirectBackend(null);
        } catch (_) {
          active = await loadDirectBackend(null);
        }
        return await active.call(cmd, payload, WORKER_IDLE_TIMEOUT_MS, onPhase);
      }
    },
  };
}

// ------------------------------------------------------------------
// Hardened Vitality State (local clock, immune to corrupt localStorage)
// ------------------------------------------------------------------
function loadPresenceState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_STATE);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const ts = Number(parsed.lastInteractionAt);
        const visits = Number(parsed.visits);
        return {
          lastInteractionAt: Number.isFinite(ts) && ts > 0 ? ts : Date.now(),
          visits: Number.isFinite(visits) && visits >= 0 ? visits : 1,
        };
      }
    }
  } catch (_) {}
  return { lastInteractionAt: Date.now(), visits: 1 };
}

function savePresenceInteraction() {
  try {
    const st = loadPresenceState();
    st.lastInteractionAt = Date.now();
    st.visits = (st.visits || 0) + 1;
    localStorage.setItem(STORAGE_KEY_STATE, JSON.stringify(st));
  } catch (_) {}
  if (vitalityOverride === "auto") {
    applyVitality("warm", 1.0);
  }
}

function computeClockVitality() {
  const st = loadPresenceState();
  const hrs = Math.max(0, (Date.now() - st.lastInteractionAt) / 3600_000);
  if (hrs < 24) return { name: "warm", val: 1.0 };
  if (hrs < 72) return { name: "quiet", val: 0.52 };
  return { name: "fading", val: 0.08 };
}

function applyVitality(name, val) {
  currentVitalityName = sanitizeState(name);
  currentVitalityVal = clampNum(val, 1.0, 0, 1);
  document.body.dataset.vitality = currentVitalityName;
  vitalityTagEl.textContent = currentVitalityName;
  synth.setVitality(currentVitalityVal);
  if (backend && !currentMoment) {
    showIdleWhisper();
  }
}

function refreshVitality() {
  if (VALID_STATES.has(vitalityOverride)) {
    applyVitality(vitalityOverride, stateToVitalityValue(vitalityOverride));
  } else {
    const { name, val } = computeClockVitality();
    applyVitality(name, val);
  }
}

function showIdleWhisper() {
  promptEcho.classList.add("hidden");
  poemBox.classList.add("hidden");
  stageActions.classList.add("invisible");
  whisperBox.classList.remove("hidden");
  loadBarWrap.classList.add("hidden");
  retryLoadBtn.classList.add("hidden");
  if (currentVitalityName === "fading") {
    whisperMain.textContent = "The lamp has grown dim in the quiet.";
    whisperSub.textContent = "Touch a key or leave a word to warm her again";
  } else if (currentVitalityName === "quiet") {
    whisperMain.textContent = "She is resting by the window.";
    whisperSub.textContent = "Play a few keys, or write a quiet line below";
  } else {
    whisperMain.textContent = "Play a few keys, or leave a quiet line.";
    whisperSub.textContent = "Piano answers in piano · words answer in verse & piano";
  }
}

// ------------------------------------------------------------------
// Canvas Ribbon & Dust Motes (respects prefers-reduced-motion)
// ------------------------------------------------------------------
const canvas = document.getElementById("ribbon");
const ctx2d = canvas.getContext("2d");
const floatingNotes = [];
const dustMotes = Array.from({ length: 24 }, () => ({
  x: Math.random(),
  y: Math.random(),
  r: 0.9 + Math.random() * 1.6,
  vx: (Math.random() - 0.5) * 0.00018,
  vy: -0.00012 - Math.random() * 0.00022,
  ph: Math.random() * Math.PI * 2,
}));

let canvasW = 1;
let canvasH = 1;
let lastCanvasCssW = 0;
let lastCanvasCssH = 0;
let rafId = null;
let frameSkip = 0;

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const rw = Math.max(1, Math.round(rect.width));
  const rh = Math.max(1, Math.round(rect.height));
  if (rw === lastCanvasCssW && rh === lastCanvasCssH) return;
  lastCanvasCssW = rw;
  lastCanvasCssH = rh;
  canvasW = rw;
  canvasH = rh;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.round(canvasW * dpr));
  canvas.height = Math.max(1, Math.round(canvasH * dpr));
  ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resizeCanvas);
if (typeof ResizeObserver !== "undefined" && canvas.parentElement) {
  new ResizeObserver(resizeCanvas).observe(canvas.parentElement);
}
resizeCanvas();

function spawnNoteRibbon(midi, isModel) {
  if (prefersReducedMotion) return;
  const normX = Math.max(0.04, Math.min(0.96, (midi - 48) / 36));
  floatingNotes.push({
    x: normX,
    y: 0.96,
    vy: isModel ? 0.0024 : 0.0030,
    r: isModel ? 5.5 : 4.2,
    life: 1.0,
    isModel,
  });
}

function renderCanvas(ts) {
  rafId = null;
  if (document.hidden || prefersReducedMotion) return;
  // Throttle canvas to half frame-rate while busy (keeps gentle visual proof-of-life without CPU contention!)
  if (isBusy && ((frameSkip++ & 1) === 1)) {
    rafId = requestAnimationFrame(renderCanvas);
    return;
  }
  const W = canvasW, H = canvasH;
  ctx2d.clearRect(0, 0, W, H);

  const dustAlpha = currentVitalityName === "fading" ? 0.34 : currentVitalityName === "quiet" ? 0.16 : 0.07;
  for (const d of dustMotes) {
    d.x = (d.x + d.vx + 1) % 1;
    d.y = (d.y + d.vy + 1) % 1;
    const tw = 0.55 + 0.45 * Math.sin(ts * 0.0012 + d.ph);
    ctx2d.fillStyle = `rgba(145, 120, 96, ${(dustAlpha * tw).toFixed(3)})`;
    ctx2d.beginPath();
    ctx2d.arc(d.x * W, d.y * H, d.r, 0, Math.PI * 2);
    ctx2d.fill();
  }

  for (let i = floatingNotes.length - 1; i >= 0; i--) {
    const p = floatingNotes[i];
    p.y -= p.vy;
    p.life -= 0.009;
    if (p.life <= 0 || p.y < -0.08) {
      floatingNotes.splice(i, 1);
      continue;
    }
    const px = p.x * W;
    const py = p.y * H;
    const alpha = Math.max(0, p.life * (p.isModel ? 0.52 : 0.35));
    ctx2d.fillStyle = p.isModel
      ? `rgba(143, 89, 52, ${alpha.toFixed(3)})`
      : `rgba(50, 43, 37, ${alpha.toFixed(3)})`;
    ctx2d.beginPath();
    ctx2d.arc(px, py, p.r * (0.7 + 0.45 * p.life), 0, Math.PI * 2);
    ctx2d.fill();
  }
  rafId = requestAnimationFrame(renderCanvas);
}

function pauseCanvasLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function startCanvasLoop() {
  if (!prefersReducedMotion && !document.hidden && rafId === null) {
    rafId = requestAnimationFrame(renderCanvas);
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    pauseCanvasLoop();
  } else {
    resizeCanvas();
    startCanvasLoop();
  }
});
window.addEventListener("pageshow", () => {
  resizeCanvas();
  startCanvasLoop();
});
startCanvasLoop();

// ------------------------------------------------------------------
// 3-Octave Playable Keyboard (Full Mouse, Touch, Keyboard, ARIA & MIDI)
// ------------------------------------------------------------------
const BLACK_PCS = new Set([1, 3, 6, 8, 10]);
const NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const keyEls = new Map();

function midiLabel(midi) {
  return `${NOTE_NAMES[midi % 12]}${Math.floor(midi / 12) - 1}`;
}

function buildKeyboard() {
  const whites = [];
  for (let m = 48; m <= 84; m++) {
    if (!BLACK_PCS.has(m % 12)) whites.push(m);
  }
  const whiteIndexByMidi = new Map();
  whites.forEach((m, i) => whiteIndexByMidi.set(m, i));
  const nW = whites.length;

  for (const m of whites) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "key-white";
    btn.dataset.midi = String(m);
    btn.setAttribute("aria-label", `Piano key ${midiLabel(m)}`);
    const dot = document.createElement("span");
    dot.className = "moon-dot";
    dot.setAttribute("aria-hidden", "true");
    const lbl = document.createElement("span");
    lbl.setAttribute("aria-hidden", "true");
    lbl.textContent = (m % 12 === 0) ? midiLabel(m) : "";
    btn.append(dot, lbl);
    bindKeyControls(btn, m);
    keyboardEl.appendChild(btn);
    keyEls.set(m, btn);
  }

  for (let m = 48; m <= 84; m++) {
    if (!BLACK_PCS.has(m % 12)) continue;
    const leftWhiteIdx = whiteIndexByMidi.get(m - 1);
    const leftPct = ((leftWhiteIdx + 1) / nW) * 100;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "key-black";
    btn.style.left = `${leftPct}%`;
    btn.dataset.midi = String(m);
    btn.setAttribute("aria-label", `Piano key ${midiLabel(m)}`);
    const dot = document.createElement("span");
    dot.className = "moon-dot";
    dot.setAttribute("aria-hidden", "true");
    btn.appendChild(dot);
    bindKeyControls(btn, m);
    keyboardEl.appendChild(btn);
    keyEls.set(m, btn);
  }

  updateMoonlightKeys(new Set([0, 2, 4, 5, 7, 9, 11]));
}

function updateMoonlightKeys(pcSet) {
  for (const [m, el] of keyEls.entries()) {
    el.classList.toggle("in-harmony", pcSet.has(m % 12));
  }
}

function bindKeyControls(btn, midi) {
  let downAt = 0;
  let lastTriggerAt = 0;
  let touchStartX = 0;
  let touchStartY = 0;
  let touchTracking = false;

  btn.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      // On mobile touch: do NOT call preventDefault() or trigger on pointerdown,
      // so vertical/horizontal scrolling never triggers accidental piano notes & auto-answer hijacks!
      touchTracking = true;
      touchStartX = e.clientX;
      touchStartY = e.clientY;
      downAt = performance.now();
      return;
    }
    e.preventDefault();
    downAt = performance.now();
    lastTriggerAt = downAt;
    synth.unlockFromGesture();
    triggerUserKey(midi, btn);
  });

  // Supports keyboard Enter/Space activation AND programmatic `.click()` without double-firing!
  btn.addEventListener("click", () => {
    if (performance.now() - lastTriggerAt < 400) return;
    lastTriggerAt = performance.now();
    synth.unlockFromGesture();
    triggerUserKey(midi, btn);
  });

  const finishTouchTap = (e) => {
    if (!touchTracking) return;
    touchTracking = false;
    const dist = Math.hypot((e.clientX || touchStartX) - touchStartX, (e.clientY || touchStartY) - touchStartY);
    if (dist < 12) {
      const heldMs = downAt > 0 ? Math.max(140, Math.min(1800, performance.now() - downAt)) : 360;
      lastTriggerAt = performance.now();
      synth.unlockFromGesture();
      triggerUserKey(midi, btn);
      if (recordedNotes.length > 0 && recordedNotes[recordedNotes.length - 1].pitch === midi) {
        recordedNotes[recordedNotes.length - 1].durMs = heldMs;
      }
    }
    btn.classList.remove("user-active");
    downAt = 0;
  };

  btn.addEventListener("pointerup", (e) => {
    if (e.pointerType === "touch") {
      finishTouchTap(e);
      return;
    }
    btn.classList.remove("user-active");
    if (downAt > 0 && recordedNotes.length > 0) {
      const last = recordedNotes[recordedNotes.length - 1];
      if (last.pitch === midi) {
        last.durMs = Math.max(140, Math.min(1800, performance.now() - downAt));
      }
      downAt = 0;
    }
  });

  btn.addEventListener("pointercancel", (e) => {
    if (e.pointerType === "touch") {
      finishTouchTap(e);
      return;
    }
    touchTracking = false;
    btn.classList.remove("user-active");
    downAt = 0;
  });
  btn.addEventListener("pointerleave", () => {
    btn.classList.remove("user-active");
  });
}

function triggerUserKey(midi, btnEl = null) {
  const el = btnEl || keyEls.get(midi);
  try {
    synth.playNote(midi, 78, 0.72, null, midi < 60 ? "lh" : "rh");
  } catch (_) {}
  spawnNoteRibbon(midi, false);
  if (el) {
    el.classList.add("user-active");
    setTimeout(() => el.classList.remove("user-active"), 240);
  }

  const now = performance.now();
  if (recordedNotes.length > 0 && now - recordedNotes[recordedNotes.length - 1].timeMs > 4500) {
    recordedNotes = [];
  }
  recordedNotes.push({ pitch: midi, timeMs: now, durMs: 360 });
  if (recordedNotes.length > 24) recordedNotes = recordedNotes.slice(-24);

  const names = recordedNotes.slice(-8).map((n) => midiLabel(n.pitch));
  motifReadout.textContent = `${recordedNotes.length} ${recordedNotes.length === 1 ? "note" : "notes"} · ${names.join(" ")}`;
  if (backend && !isBusy) answerBtn.disabled = false;

  clearTimeout(autoAnswerTimer);
  if (backend && !isBusy && autoAnswerToggle.checked) {
    // 2.2s natural breath so slower expressive playing isn't cut off mid-phrase
    autoAnswerTimer = setTimeout(() => {
      if (recordedNotes.length > 0 && !isBusy) handlePianoAnswer();
    }, 2200);
  }
}

// QWERTY piano mapping (disabled while typing in notebook or when a drawer is open!)
const QWERTY_MAP = {
  z: 48, s: 49, x: 50, d: 51, c: 52, v: 53, g: 54, b: 55, h: 56, n: 57, j: 58, m: 59,
  q: 60, "2": 61, w: 62, "3": 63, e: 64, r: 65, "5": 66, t: 67, "6": 68, y: 69, "7": 70, u: 71,
  i: 72, "9": 73, o: 74, "0": 75, p: 76, "[": 77, "=": 78, "]": 79,
};
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && (keepsakeDrawer.classList.contains("open") || aboutDrawer.classList.contains("open"))) {
    closeDrawers();
    return;
  }
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (document.activeElement === notebookInput) return;
  if (keepsakeDrawer.classList.contains("open") || aboutDrawer.classList.contains("open")) return;
  const midi = QWERTY_MAP[e.key.toLowerCase()];
  if (midi !== undefined) {
    e.preventDefault();
    triggerUserKey(midi);
  }
});

if (navigator.requestMIDIAccess) {
  navigator.requestMIDIAccess().then((midiAccess) => {
    for (const input of midiAccess.inputs.values()) {
      input.onmidimessage = (msg) => {
        const [st, note, vel] = msg.data;
        if ((st & 0xf0) === 0x90 && vel > 0 && note >= 36 && note <= 96) {
          triggerUserKey(note);
        }
      };
    }
  }).catch(() => {});
}

// ------------------------------------------------------------------
// Performance Playback (Synchronized Poem Reveal + Original Vitality Timbre!)
// ------------------------------------------------------------------
function clearModelKeyHighlights() {
  for (const el of keyEls.values()) el.classList.remove("model-active");
}

function playMoment(moment) {
  if (!moment || !moment.music) return;
  currentMoment = moment;
  synth.stopAll();
  clearModelKeyHighlights();

  updateMoonlightKeys(detectHarmonyPitchClasses(moment.music));

  whisperBox.classList.add("hidden");
  stageActions.classList.remove("invisible");
  keepBtn.classList.remove("saved");
  keepBtn.textContent = "keep";

  const poemStr = typeof moment.poem === "string" ? moment.poem : String(moment.poem ?? "");
  const promptStr = typeof moment.prompt === "string" ? moment.prompt : String(moment.prompt ?? "");
  const lines = poemStr ? poemStr.split("\n").map((l) => l.trim()).filter(Boolean) : [];

  if (lines.length > 0) {
    whisperMain.textContent = "";
    whisperSub.textContent = "";
    if (promptStr) {
      promptEcho.textContent = `“${promptStr}”`;
      promptEcho.classList.remove("hidden");
    } else {
      promptEcho.classList.add("hidden");
    }
    poemBox.textContent = "";
    lines.forEach((line) => {
      const div = document.createElement("div");
      div.className = prefersReducedMotion ? "poem-line visible" : "poem-line";
      div.textContent = line;
      poemBox.appendChild(div);
    });
    poemBox.classList.remove("hidden");
  } else {
    promptEcho.classList.add("hidden");
    poemBox.classList.add("hidden");
    whisperBox.classList.remove("hidden");
    loadBarWrap.classList.add("hidden");
    retryLoadBtn.classList.add("hidden");
    whisperMain.textContent = moment.type === "silence" ? "A quiet miniature…" : (moment.type === "poem" ? "Answering in music…" : "Listening and answering…");
    whisperSub.textContent = `${clampNum(moment.music.bpm, 84, 40, 200)} BPM · ${moment.music.meter === "3/4" ? "3/4" : "4/4"}`;
  }

  lampEl.classList.add("singing");
  stopBtn.disabled = false;

  const lineEls = Array.from(poemBox.querySelectorAll(".poem-line"));
  const momentVit = stateToVitalityValue(sanitizeState(moment.state));

  try {
    synth.playPiece(moment.music, {
      vitalityOverride: momentVit,
      onBarStart: (barIdx) => {
        if (lineEls.length > 0) {
          const targetIdx = Math.min(lineEls.length - 1, barIdx);
          for (let k = 0; k <= targetIdx; k++) {
            lineEls[k].classList.add("visible");
          }
        }
      },
      onNoteStart: (nd) => {
        spawnNoteRibbon(nd.pitch, true);
        const el = keyEls.get(nd.pitch);
        if (el) el.classList.add("model-active");
      },
      onNoteEnd: (nd) => {
        const el = keyEls.get(nd.pitch);
        if (el) el.classList.remove("model-active");
      },
      onComplete: () => {
        lampEl.classList.remove("singing");
        clearModelKeyHighlights();
        lineEls.forEach((el) => el.classList.add("visible"));
        if (lines.length === 0) {
          whisperMain.textContent = moment.type === "silence" ? "A quiet miniature." : "Your turn whenever you are ready.";
        }
        stopBtn.disabled = true;
      },
    });
  } catch (err) {
    lampEl.classList.remove("singing");
    stopBtn.disabled = true;
    lineEls.forEach((el) => el.classList.add("visible"));
    showToast("Could not play audio on this device");
  }
}

// ------------------------------------------------------------------
// Model Actions (Non-Blocking via Web Worker!)
// ------------------------------------------------------------------
function setBusy(flag) {
  isBusy = flag;
  answerBtn.disabled = flag || !backend || recordedNotes.length === 0;
  listenBtn.disabled = flag || !backend;
  // Never toggle disabled/readOnly on notebookInput or sendBtn after boot —
  // disabling sendBtn synchronously during a mobile touch gesture or blurring inside a
  // cross-origin HF iframe breaks iOS WebKit touch hit-testing!
  notebookInput.disabled = !backend;
  sendBtn.disabled = !backend;
  sendBtn.classList.toggle("is-busy", Boolean(flag));
  sendBtn.setAttribute("aria-disabled", flag ? "true" : "false");
  startCanvasLoop();
}

async function handlePianoAnswer() {
  if (!backend || isBusy || recordedNotes.length === 0) return;
  synth.stopAll();
  synth.unlockFromGesture();
  clearTimeout(autoAnswerTimer);
  const snapshot = recordedNotes.slice();
  recordedNotes = [];
  motifReadout.textContent = "Composing a reply…";
  setBusy(true);

  const usedState = currentVitalityName;
  try {
    const music = await backend.call("respondToMusic", {
      notes: snapshot,
      options: { state: usedState, temperature: 0.78 },
    });
    savePresenceInteraction();
    motifReadout.textContent = "Play again whenever you like.";
    playMoment({
      id: "m_" + Date.now(),
      type: "duet",
      prompt: "",
      poem: "",
      music,
      state: usedState,
      createdAt: Date.now(),
    });
  } catch (err) {
    motifReadout.textContent = "Play a few notes on the keys, or write a line below.";
    if (!err || err.message !== "Cancelled") showToast("Could not compose a reply");
  } finally {
    setBusy(false);
  }
}

async function handleSilenceMiniature() {
  if (!backend) return;
  if (isBusy) {
    showToast("Still composing…");
    return;
  }
  synth.stopAll();
  synth.unlockFromGesture();
  clearTimeout(autoAnswerTimer);
  recordedNotes = [];
  motifReadout.textContent = "Composing a miniature…";
  setBusy(true);

  const usedState = currentVitalityName;
  try {
    const music = await backend.call("composeMiniature", {
      options: { state: usedState, temperature: 0.80 },
    });
    savePresenceInteraction();
    motifReadout.textContent = "Play a few keys, or write a line below.";
    playMoment({
      id: "m_" + Date.now(),
      type: "silence",
      prompt: "",
      poem: "",
      music,
      state: usedState,
      createdAt: Date.now(),
    });
  } catch (err) {
    motifReadout.textContent = "Play a few notes on the keys, or write a line below.";
    if (!err || err.message !== "Cancelled") showToast("Could not compose a miniature");
  } finally {
    setBusy(false);
  }
}

let lastSendTriggerAt = 0;

async function handleTextSend(e) {
  if (e && typeof e.preventDefault === "function") e.preventDefault();
  const now = performance.now();
  if (now - lastSendTriggerAt < 350) return;
  if (!backend) return;
  if (isBusy) {
    showToast("Still composing…");
    return;
  }
  const text = notebookInput.value.trim();
  if (!text) return;
  lastSendTriggerAt = now;
  // Stop any playing audio BEFORE inference so mobile CPU & Web Audio never contend!
  // NOTE: Do NOT call notebookInput.blur() — programmatic blur inside cross-origin HF iframes
  // desynchronizes iOS WebKit's touch hit-testing after Input #1!
  synth.stopAll();
  synth.unlockFromGesture();
  clearTimeout(autoAnswerTimer);
  recordedNotes = [];
  notebookInput.value = "";

  setBusy(true);
  whisperBox.classList.remove("hidden");
  loadBarWrap.classList.add("hidden");
  retryLoadBtn.classList.add("hidden");
  promptEcho.classList.add("hidden");
  poemBox.classList.add("hidden");
  stageActions.classList.add("invisible");
  whisperMain.textContent = "Listening…";
  whisperSub.textContent = "Writing a verse";

  const usedState = currentVitalityName;
  try {
    const res = await backend.call(
      "respondToText",
      {
        text,
        options: { state: usedState, textTemp: 0.48, textMinP: 0.14, musicTemp: 0.78 },
      },
      (phase) => {
        if (!isBusy) return;
        whisperSub.textContent = phase === "music" ? "Composing piano…" : "Writing a verse…";
      }
    );
    savePresenceInteraction();
    playMoment({
      id: "m_" + Date.now(),
      type: "poem",
      prompt: text,
      poem: res.poem,
      music: res.music,
      state: usedState,
      createdAt: Date.now(),
    });
  } catch (err) {
    showIdleWhisper();
    if (!err || err.message !== "Cancelled") showToast("Could not compose a reply");
  } finally {
    setBusy(false);
  }
}

// ------------------------------------------------------------------
// Hardened Keepsakes (ZERO innerHTML, real QuotaExceeded feedback!)
// ------------------------------------------------------------------
function loadKeepsakes() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_KEEPSAKES);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item) =>
        item &&
        typeof item === "object" &&
        (item.poem === undefined || typeof item.poem === "string") &&
        (item.prompt === undefined || typeof item.prompt === "string") &&
        item.music &&
        typeof item.music === "object" &&
        Array.isArray(item.music.notes)
      )
      .slice(0, MAX_KEEPSAKES);
  } catch (_) {
    return [];
  }
}

function saveKeepsakes(arr) {
  const capped = Array.isArray(arr) ? arr.slice(0, MAX_KEEPSAKES) : [];
  try {
    localStorage.setItem(STORAGE_KEY_KEEPSAKES, JSON.stringify(capped));
    keepsakeCountEl.textContent = String(capped.length);
    return true;
  } catch (_) {
    return false;
  }
}

function compactMomentForStorage(m) {
  const safeNotes = (Array.isArray(m.music && m.music.notes) ? m.music.notes : []).slice(0, 512).map((nd) => ({
    step: Math.round(clampNum(nd.step, 0, 0, 1024)),
    durSteps: Math.round(clampNum(nd.durSteps, 4, 1, 32)),
    pitch: Math.round(clampNum(nd.pitch, 60, 36, 96)),
    velocity: Math.round(clampNum(nd.velocity, 68, 1, 127)),
    voice: nd.pitch >= 60 ? "rh" : "lh",
  }));
  const bpm = Math.round(clampNum(m.music && m.music.bpm, 84, 40, 200));
  const meter = (m.music && m.music.meter === "3/4") ? "3/4" : "4/4";
  const spb = meter === "3/4" ? 12 : 16;
  const maxStep = safeNotes.reduce((a, nd) => Math.max(a, nd.step), 0);
  return {
    id: String(m.id || ("m_" + Date.now())),
    type: m.type === "poem" ? "poem" : (m.type === "silence" ? "silence" : "duet"),
    prompt: String(m.prompt ?? "").slice(0, 200),
    poem: String(m.poem ?? "").slice(0, 600),
    state: sanitizeState(m.state),
    createdAt: Number.isFinite(Number(m.createdAt)) ? Number(m.createdAt) : Date.now(),
    music: {
      meter,
      stepsPerBar: spb,
      bpm,
      bars: Math.max(1, Math.min(64, Math.floor(maxStep / spb) + 1)),
      notes: safeNotes,
    },
  };
}

function renderKeepsakes() {
  const list = loadKeepsakes();
  keepsakeCountEl.textContent = String(list.length);
  keepsakeList.textContent = "";

  if (list.length === 0) {
    const empty = document.createElement("p");
    empty.textContent = "No keepsakes yet. Press keep after any verse or piano duet to save it privately on this device (up to 40).";
    keepsakeList.appendChild(empty);
    return;
  }

  for (const item of list) {
    try {
      const card = document.createElement("div");
      card.className = "keepsake-card";

      const meta = document.createElement("div");
      meta.className = "keepsake-meta";
      const leftSpan = document.createElement("span");
      const safeBpm = Math.round(clampNum(item.music.bpm, 84, 40, 200));
      leftSpan.textContent = `${item.type === "poem" ? "verse & piano" : "piano duet"} · ${safeBpm} BPM`;

      const rightSpan = document.createElement("span");
      const dt = new Date(Number.isFinite(Number(item.createdAt)) ? Number(item.createdAt) : Date.now())
        .toLocaleDateString(undefined, { month: "short", day: "numeric" });
      rightSpan.textContent = `${sanitizeState(item.state)} · ${dt}`;
      meta.append(leftSpan, rightSpan);
      card.appendChild(meta);

      const body = document.createElement("div");
      body.className = "keepsake-poem";
      if (item.poem) {
        body.textContent = String(item.poem);
      } else {
        body.style.fontStyle = "italic";
        body.style.color = "var(--muted)";
        body.textContent = `${Math.min(64, Number(item.music.bars) || 1)} bars · ${item.music.notes.length} notes`;
      }
      card.appendChild(body);

      const acts = document.createElement("div");
      acts.className = "keepsake-actions";
      const bPlay = document.createElement("button");
      bPlay.type = "button";
      bPlay.className = "stage-btn";
      bPlay.textContent = "replay";
      bPlay.onclick = () => {
        closeDrawers();
        playMoment(item);
      };
      const bMidi = document.createElement("button");
      bMidi.type = "button";
      bMidi.className = "stage-btn";
      bMidi.textContent = "midi";
      bMidi.onclick = () => downloadMidi(item);
      const bDel = document.createElement("button");
      bDel.type = "button";
      bDel.className = "stage-btn";
      bDel.textContent = "remove";
      bDel.onclick = () => {
        const next = loadKeepsakes().filter((k) => k.id !== item.id);
        saveKeepsakes(next);
        renderKeepsakes();
      };
      acts.append(bPlay, bMidi, bDel);
      card.appendChild(acts);
      keepsakeList.appendChild(card);
    } catch (_) {
      // Skip any individual corrupted item cleanly
    }
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function downloadMidi(moment) {
  if (!moment || !moment.music) return;
  try {
    const bytes = buildMidiFile(moment.music);
    downloadBlob(new Blob([bytes], { type: "audio/midi" }), `poeti2-${moment.id}.mid`);
    showToast("Saved MIDI file");
  } catch (_) {
    showToast("Could not export MIDI");
  }
}

async function downloadWav(moment) {
  if (!moment || !moment.music) return;
  wavBtn.disabled = true;
  wavBtn.textContent = "rendering…";
  try {
    const vit = stateToVitalityValue(sanitizeState(moment.state));
    const blob = await synth.renderPieceToWavBlob(moment.music, vit);
    if (blob) {
      downloadBlob(blob, `poeti2-${moment.id}.wav`);
      showToast("Saved WAV audio");
    } else {
      showToast("No notes to export");
    }
  } catch (_) {
    showToast("Could not render WAV audio");
  } finally {
    wavBtn.disabled = false;
    wavBtn.textContent = "wav";
  }
}

// ------------------------------------------------------------------
// Strictly Validated Serverless Postcard Encoding/Decoding (#k=...)
// ------------------------------------------------------------------
function encodePostcardHash(moment) {
  const safeNotes = (Array.isArray(moment.music.notes) ? moment.music.notes : []).slice(0, 512).map((nd) => [
    Math.round(clampNum(nd.step, 0, 0, 1024)),
    Math.round(clampNum(nd.durSteps, 4, 1, 32)),
    Math.round(clampNum(nd.pitch, 60, 36, 96)),
    Math.round(clampNum(nd.velocity, 68, 1, 127)),
  ]);
  const payload = {
    p: String(moment.poem ?? "").slice(0, 600),
    u: String(moment.prompt ?? "").slice(0, 200),
    s: sanitizeState(moment.state),
    b: Math.round(clampNum(moment.music.bpm, 84, 40, 200)),
    m: moment.music.meter === "3/4" ? 3 : 4,
    n: safeNotes,
  };
  const bytes = new TextEncoder().encode(JSON.stringify(payload));
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return "#k=" + btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodePostcardHash(hash) {
  if (typeof hash !== "string" || !hash.startsWith("#k=") || hash.length > 65536) return null;
  try {
    let b64 = hash.slice(3).replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4) b64 += "=";
    const bin = atob(b64);
    if (bin.length > 48000) return null;
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const p = JSON.parse(new TextDecoder().decode(bytes));
    if (!p || typeof p !== "object" || Array.isArray(p)) return null;

    const bpm = Math.round(clampNum(p.b, 84, 40, 200));
    const meterNum = p.m === 3 ? 3 : 4;
    const spb = meterNum === 3 ? 12 : 16;
    const stepSec = 60.0 / (bpm * 4.0);
    const rawArr = Array.isArray(p.n) ? p.n.slice(0, 512) : [];
    const notes = [];
    for (const tuple of rawArr) {
      if (!Array.isArray(tuple) || tuple.length < 3) continue;
      const step = Math.round(clampNum(tuple[0], 0, 0, 1024));
      const durSteps = Math.round(clampNum(tuple[1], 4, 1, 32));
      const pitch = Math.round(clampNum(tuple[2], 60, 36, 96));
      const velocity = Math.round(clampNum(tuple[3], 68, 1, 127));
      notes.push({
        step,
        durSteps,
        pitch,
        velocity,
        voice: pitch >= 60 ? "rh" : "lh",
        timeSec: step * stepSec,
        durSec: durSteps * stepSec,
      });
    }
    if (notes.length === 0) return null;
    const maxStep = notes.reduce((a, nd) => Math.max(a, nd.step), 0);
    const poem = typeof p.p === "string" ? p.p.slice(0, 600) : "";
    const prompt = typeof p.u === "string" ? p.u.slice(0, 200) : "";
    const state = sanitizeState(p.s);

    return {
      id: "shared_" + Date.now(),
      type: poem ? "poem" : "duet",
      prompt,
      poem,
      state,
      createdAt: Date.now(),
      music: {
        meter: meterNum === 3 ? "3/4" : "4/4",
        stepsPerBar: spb,
        bpm,
        bars: Math.max(1, Math.min(64, Math.floor(maxStep / spb) + 1)),
        notes,
      },
    };
  } catch (_) {
    return null;
  }
}

let pendingSharedMoment = null;
let suppressHashBanner = false;
function checkPostcardHash() {
  if (suppressHashBanner) {
    suppressHashBanner = false;
    return;
  }
  const decoded = decodePostcardHash(window.location.hash);
  if (decoded) {
    pendingSharedMoment = decoded;
    postcardBanner.classList.remove("hidden");
  }
}

playPostcardBtn.onclick = () => {
  if (!pendingSharedMoment) return;
  synth.unlockFromGesture();
  postcardBanner.classList.add("hidden");
  playMoment(pendingSharedMoment);
};
dismissPostcardBtn.onclick = () => {
  pendingSharedMoment = null;
  postcardBanner.classList.add("hidden");
  if (window.location.hash.startsWith("#k=")) {
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
};
window.addEventListener("hashchange", checkPostcardHash);

// ------------------------------------------------------------------
// Accessible Drawers (inert + focus management + Escape)
// ------------------------------------------------------------------
function openDrawer(drawerEl, focusTarget) {
  lastFocusedBeforeDrawer = document.activeElement;
  if (mainEl) mainEl.inert = true;
  drawerEl.inert = false;
  drawerEl.classList.add("open");
  drawerEl.setAttribute("aria-hidden", "false");
  if (focusTarget) focusTarget.focus();
}

function closeDrawers() {
  if (mainEl) mainEl.inert = false;
  for (const d of [keepsakeDrawer, aboutDrawer]) {
    d.classList.remove("open");
    d.setAttribute("aria-hidden", "true");
    d.inert = true;
  }
  if (lastFocusedBeforeDrawer && typeof lastFocusedBeforeDrawer.focus === "function") {
    lastFocusedBeforeDrawer.focus();
    lastFocusedBeforeDrawer = null;
  }
}

keepsakeDrawer.inert = true;
aboutDrawer.inert = true;

document.getElementById("openKeepsakesBtn").onclick = () => {
  renderKeepsakes();
  openDrawer(keepsakeDrawer, closeKeepsakesBtn);
};
document.getElementById("openAboutBtn").onclick = () => {
  openDrawer(aboutDrawer, closeAboutBtn);
};
closeKeepsakesBtn.onclick = closeDrawers;
closeAboutBtn.onclick = closeDrawers;
keepsakeDrawer.onclick = (e) => { if (e.target === keepsakeDrawer) closeDrawers(); };
aboutDrawer.onclick = (e) => { if (e.target === aboutDrawer) closeDrawers(); };

document.getElementById("vitalityPills").addEventListener("click", (e) => {
  const btn = e.target.closest(".pill");
  if (!btn) return;
  vitalityOverride = btn.dataset.vmode;
  for (const p of document.querySelectorAll("#vitalityPills .pill")) {
    const active = p === btn;
    p.classList.toggle("active", active);
    p.setAttribute("aria-pressed", active ? "true" : "false");
  }
  refreshVitality();
  showToast(vitalityOverride === "auto" ? "Vitality: automatic clock" : `Previewing vitality: ${vitalityOverride}`);
});

moonlightToggle.onchange = () => {
  keyboardEl.classList.toggle("moonlight-on", moonlightToggle.checked);
};

resetDataBtn.onclick = () => {
  try {
    localStorage.removeItem(STORAGE_KEY_STATE);
    localStorage.removeItem(STORAGE_KEY_KEEPSAKES);
  } catch (_) {}
  vitalityOverride = "auto";
  for (const p of document.querySelectorAll("#vitalityPills .pill")) {
    const active = p.dataset.vmode === "auto";
    p.classList.toggle("active", active);
    p.setAttribute("aria-pressed", active ? "true" : "false");
  }
  renderKeepsakes();
  refreshVitality();
  showToast("Local keepsakes and clock reset");
};

answerBtn.onclick = handlePianoAnswer;
listenBtn.onclick = handleSilenceMiniature;
stopBtn.onclick = () => {
  synth.stopAll();
  synth.setVitality(currentVitalityVal);
  lampEl.classList.remove("singing");
  clearModelKeyHighlights();
  for (const el of poemBox.querySelectorAll(".poem-line")) {
    el.classList.add("visible");
  }
  if (currentMoment && !currentMoment.poem) {
    whisperMain.textContent = currentMoment.type === "silence" ? "A quiet miniature." : "Your turn whenever you are ready.";
  }
  stopBtn.disabled = true;
};
notebookForm.onsubmit = handleTextSend;
// Critical mobile HF-iframe fix:
// 1. preventDefault() on touch pointerdown keeps input focus intact so inp:blur never swallows the tap.
// 2. Submitting on pointerup (AFTER finger lifts) guarantees DOM changes never shift another button
//    underneath the user's finger before pointerup/click fires!
sendBtn.addEventListener("pointerdown", (e) => {
  if (e.pointerType === "touch") {
    e.preventDefault();
  }
});
sendBtn.addEventListener("pointerup", (e) => {
  if (e.pointerType === "touch") {
    e.preventDefault();
    handleTextSend(e);
  }
});
// Clear any pending piano auto-answer when user starts typing so stray scroll taps never hijack text input!
const cancelPendingPianoForTyping = () => {
  clearTimeout(autoAnswerTimer);
  recordedNotes = [];
  if (backend && !isBusy) answerBtn.disabled = true;
};
notebookInput.addEventListener("focus", cancelPendingPianoForTyping);
notebookInput.addEventListener("input", cancelPendingPianoForTyping);

// One-time document-level touchend/click gesture unlock for iOS WebKit Web Audio
const unlockAudioOnce = () => {
  synth.unlockFromGesture();
  if (synth.ctx && synth.ctx.state === "running") {
    document.removeEventListener("touchend", unlockAudioOnce, true);
    document.removeEventListener("click", unlockAudioOnce, true);
  }
};
document.addEventListener("touchend", unlockAudioOnce, true);
document.addEventListener("click", unlockAudioOnce, true);

replayBtn.onclick = () => {
  if (currentMoment) {
    synth.unlockFromGesture();
    playMoment(currentMoment);
  }
};
keepBtn.onclick = () => {
  if (!currentMoment) return;
  const list = loadKeepsakes();
  if (!list.some((k) => k.id === currentMoment.id)) {
    list.unshift(compactMomentForStorage(currentMoment));
    const saved = saveKeepsakes(list);
    if (!saved) {
      showToast("Storage full — could not save keepsake");
      return;
    }
  }
  keepBtn.classList.add("saved");
  keepBtn.textContent = "kept";
  showToast("Saved to keepsakes");
};
midiBtn.onclick = () => downloadMidi(currentMoment);
wavBtn.onclick = () => downloadWav(currentMoment);
shareBtn.onclick = async () => {
  if (!currentMoment) return;
  const hash = encodePostcardHash(currentMoment);
  const url = window.location.origin + window.location.pathname + window.location.search + hash;
  try {
    await navigator.clipboard.writeText(url);
    showToast("Postcard link copied");
  } catch (_) {
    suppressHashBanner = true;
    window.location.hash = hash;
    showToast("Postcard link ready in address bar");
  }
};

// Offline PWA Service Worker (ONLY in standalone top-level window; inside HF Space cross-origin iframes,
// unregister any stale SW and clear old caches so mobile visitors always receive fresh code immediately!)
function manageServiceWorker() {
  if (!("serviceWorker" in navigator)) return;
  if (IS_EMBEDDED) {
    navigator.serviceWorker.getRegistrations()
      .then((regs) => Promise.all(regs.map((r) => r.unregister())))
      .catch(() => {});
    if (typeof caches !== "undefined") {
      caches.keys()
        .then((keys) => Promise.all(keys.filter((k) => k.startsWith("poeti-2-")).map((k) => caches.delete(k))))
        .catch(() => {});
    }
    return;
  }
  navigator.serviceWorker.register("./sw.js?v=252", { updateViaCache: "none" }).catch(() => {
    if (offlineBadge) offlineBadge.textContent = "100% local · offline cache unavailable";
  });
}
if (IS_EMBEDDED) manageServiceWorker();
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  document.getElementById("installRow").classList.remove("hidden");
});
document.getElementById("installBtn").onclick = async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  document.getElementById("installRow").classList.add("hidden");
};

// ------------------------------------------------------------------
// Resilient Boot (UI state errors can NEVER prevent model loading!)
// ------------------------------------------------------------------
async function bootModel() {
  retryLoadBtn.classList.add("hidden");
  loadBarWrap.classList.remove("hidden");
  loadBar.style.width = "0%";
  whisperMain.textContent = "Waking Poeti 2…";
  whisperSub.textContent = "Loading 5.13M open weights locally";
  try {
    backend = await loadModelBackend((frac) => {
      const pct = Math.round(clampNum(frac, 0, 0, 1) * 100);
      loadBar.style.width = `${pct}%`;
      loadBarWrap.setAttribute("aria-valuenow", String(pct));
    });
    setBusy(false);
    if (!currentMoment) {
      showIdleWhisper();
    }
    if (!IS_EMBEDDED) manageServiceWorker();
  } catch (err) {
    whisperMain.textContent = "Could not wake Poeti 2.";
    whisperSub.textContent = String((err && err.message) || err);
    loadBarWrap.classList.add("hidden");
    retryLoadBtn.classList.remove("hidden");
  }
}

retryLoadBtn.onclick = bootModel;

try { buildKeyboard(); } catch (_) {}
try { renderKeepsakes(); } catch (_) {}
try { refreshVitality(); } catch (_) {}
try { checkPostcardHash(); } catch (_) {}
bootModel();
