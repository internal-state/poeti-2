/*
 * synth.js - Zero-sample pure Web Audio API Vitality-Morphing Piano & Celesta Synthesizer for Poeti 2.
 *
 * Smoothly morphs timbre with vitality (0.0 Fading -> 0.5 Quiet -> 1.0 Warm):
 *   - Warm (1.0):   Lush Warm Felted Classical Upright Piano
 *   - Quiet (0.5):  Intimate muted late-night felt piano
 *   - Fading (0.0): Fragile, distant antique celesta / music-box shimmer
 *
 * Hardened against malformed inputs (strict finite bounds, note/bar caps, max WAV length 60s).
 */

const IS_MOBILE =
  typeof navigator !== "undefined" &&
  (navigator.maxTouchPoints > 0 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || ""));

function safeNum(val, fallback, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function stateToVitalityValue(state) {
  if (state === "fading") return 0.08;
  if (state === "quiet") return 0.52;
  return 1.0;
}

export class Poeti2Synth {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.input = null;
    this.warmthFilter = null;
    this.dryGain = null;
    this.wetGain = null;
    this.hammerBuf = null;
    this.vitality = 1.0;
    this.activeTimers = new Set();
    this.schedulerInterval = null;
    this.activeVoices = [];
    this.maxVoices = IS_MOBILE ? 10 : 24;
    this._masterNodes = [];
  }

  setVitality(v) {
    this.vitality = safeNum(v, 1.0, 0, 1);
    if (this.ctx && this.warmthFilter && this.dryGain && this.wetGain) {
      const now = this.ctx.currentTime;
      const lp = 3400 + 3000 * this.vitality;
      const dry = 0.58 + 0.28 * this.vitality;
      const wet = 0.50 - 0.24 * this.vitality;
      this.warmthFilter.frequency.setTargetAtTime(lp, now, 0.15);
      this.dryGain.gain.setTargetAtTime(dry, now, 0.15);
      this.wetGain.gain.setTargetAtTime(wet, now, 0.15);
    }
  }

  ensureContext() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      const graph = this._buildMasterGraph(this.ctx, this.vitality, IS_MOBILE);
      this.input = graph.input;
      this.master = graph.master;
      this.warmthFilter = graph.warmth;
      this.dryGain = graph.dry;
      this.wetGain = graph.wet;
      this._masterNodes = graph.allNodes;
      this.hammerBuf = IS_MOBILE ? null : this._makeHammerBuffer(this.ctx);
    }
    if (this.ctx.state === "suspended" || this.ctx.state === "interrupted") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  unlockFromGesture() {
    try {
      const ctx = this.ensureContext();
      if (ctx.state === "running") return;
      if (ctx.state === "suspended" || ctx.state === "interrupted") {
        ctx.resume().catch(() => {});
      }
      // Play a 1-sample silent buffer inside the user gesture to reliably unlock iOS Safari WebAudio
      const buf = ctx.createBuffer(1, 1, ctx.sampleRate);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.onended = () => {
        try { src.disconnect(); } catch (_) {}
      };
      src.start(0);
    } catch (_) {}
  }

  _buildMasterGraph(ctx, vitality, useLite = false) {
    const v = safeNum(vitality, 1.0, 0, 1);
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -13;
    comp.knee.value = 18;
    comp.ratio.value = 3.5;
    comp.attack.value = 0.005;
    comp.release.value = 0.24;

    const master = ctx.createGain();
    master.gain.value = 0.82;

    const body = ctx.createBiquadFilter();
    body.type = "peaking";
    body.frequency.value = 260;
    body.Q.value = 0.9;
    body.gain.value = 1.2 + 1.2 * v;

    const warmth = ctx.createBiquadFilter();
    warmth.type = "lowpass";
    warmth.frequency.value = 3400 + 3000 * v;
    warmth.Q.value = 0.55;

    const wet = ctx.createGain();
    wet.gain.value = useLite ? (0.34 - 0.12 * v) : (0.50 - 0.24 * v);
    const dry = ctx.createGain();
    dry.gain.value = 0.58 + 0.28 * v;

    const allNodes = [body, warmth, dry, wet, comp, master];
    body.connect(warmth);
    warmth.connect(dry);
    if (useLite) {
      // Mobile-safe zero-FFT room ambience: avoids iOS WebKit ConvolverNode audio-thread freezes!
      const d1 = ctx.createDelay(0.25);
      d1.delayTime.value = 0.068;
      const d2 = ctx.createDelay(0.25);
      d2.delayTime.value = 0.119;
      const damp = ctx.createBiquadFilter();
      damp.type = "lowpass";
      damp.frequency.value = 2200;
      damp.Q.value = 0.0;
      const fb = ctx.createGain();
      fb.gain.value = 0.24;
      warmth.connect(d1);
      d1.connect(damp);
      damp.connect(d2);
      d2.connect(fb);
      fb.connect(d1);
      damp.connect(wet);
      d2.connect(wet);
      allNodes.push(d1, d2, damp, fb);
    } else {
      const reverb = ctx.createConvolver();
      reverb.buffer = this._makeImpulseResponse(ctx, 1.65, 2.6);
      warmth.connect(reverb);
      reverb.connect(wet);
      allNodes.push(reverb);
    }
    dry.connect(comp);
    wet.connect(comp);
    comp.connect(master);
    master.connect(ctx.destination);

    return { input: body, master, warmth, dry, wet, allNodes };
  }

  _makeHammerBuffer(ctx) {
    const len = Math.max(128, Math.floor(ctx.sampleRate * 0.022));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / len;
      const env = Math.sin(Math.PI * Math.pow(t, 0.45)) * Math.pow(1 - t, 1.8);
      const white = Math.random() * 2 - 1;
      lp = lp * 0.65 + white * 0.35;
      data[i] = lp * env;
    }
    return buf;
  }

  _makeImpulseResponse(ctx, durationSec, decay) {
    const rate = ctx.sampleRate;
    const len = Math.floor(rate * durationSec);
    const buf = ctx.createBuffer(2, len, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const env = Math.pow(1 - t, decay);
        const white = Math.random() * 2 - 1;
        lp = lp * 0.74 + white * 0.26;
        data[i] = lp * env * 0.62;
      }
    }
    return buf;
  }

  midiToFreq(midi) {
    return 440 * Math.pow(2, (safeNum(midi, 60, 21, 108) - 69) / 12);
  }

  _disposeVoice(voice, stopNow = false) {
    if (!voice) return;
    const idx = this.activeVoices.indexOf(voice);
    if (idx !== -1) this.activeVoices.splice(idx, 1);
    if (voice.disposed) return;
    voice.disposed = true;
    for (const s of voice.sources) {
      s.onended = null;
      if (stopNow) {
        try { s.stop(); } catch (_) {}
      }
    }
    for (const n of voice.nodes) {
      try { n.disconnect(); } catch (_) {}
    }
  }

  _scheduleNoteOnGraph(ctx, inputNode, hammerBuf, midi, velocity, durSec, t0, voice, vitality, trackNodes, useLite = false) {
    const safeMidi = safeNum(midi, 60, 24, 108);
    const safeVel = safeNum(velocity, 72, 1, 127);
    const safeDur = safeNum(durSec, 0.6, 0.08, 6.0);
    const safeT0 = safeNum(t0, ctx.currentTime + 0.005, 0, 1e6);
    const safeVit = safeNum(vitality, 1.0, 0, 1);

    if (trackNodes) {
      while (this.activeVoices.length >= this.maxVoices) {
        const oldest = this.activeVoices.shift();
        this._disposeVoice(oldest, true);
      }
    }

    const freq = this.midiToFreq(safeMidi);
    const velNorm = Math.max(0.15, Math.min(1.0, safeVel / 108));
    const fadeMix = 1.0 - safeVit;

    const isLh = voice === "lh" || safeMidi < 60;
    const voiceBalance = isLh ? (0.78 - 0.10 * fadeMix) : 1.02;
    const regBalance = safeMidi > 80 ? 0.76 : safeMidi < 45 ? 0.86 : 0.94;
    const peak = (0.21 - 0.03 * fadeMix) * velNorm * regBalance * voiceBalance;

    const noteFilter = ctx.createBiquadFilter();
    noteFilter.type = "lowpass";
    const startCut = Math.min(7200, Math.max(900, freq * (2.4 + 4.8 * velNorm)));
    const endCut = Math.min(2400, Math.max(420, freq * 1.9));
    noteFilter.frequency.setValueAtTime(startCut, safeT0);
    noteFilter.frequency.exponentialRampToValueAtTime(endCut, safeT0 + Math.min(1.4, Math.max(0.35, safeDur * 1.1)));
    noteFilter.Q.value = 0.7;

    let noteOut = noteFilter;
    if (!useLite && ctx.createStereoPanner) {
      const pan = ctx.createStereoPanner();
      pan.pan.setValueAtTime(Math.max(-0.42, Math.min(0.42, (safeMidi - 60) / 48)), safeT0);
      noteFilter.connect(pan);
      pan.connect(inputNode);
      noteOut = pan;
    } else {
      noteFilter.connect(inputNode);
    }

    const B = safeMidi >= 64 ? 0.00028 : 0.00012;
    let partials;
    if (useLite) {
      partials = [
        { n: 1, amp: 1.00, decay: 1.00, det: 0.0 },
        { n: 2, amp: 0.40 * safeVit + 0.22 * fadeMix, decay: 0.66, det: 0.0 },
        { n: 3, amp: 0.15 * safeVit + 0.10 * fadeMix, decay: 0.42, det: 0.0 },
      ];
    } else {
      partials = safeMidi < 56
        ? [
            { n: 1, amp: 1.00, decay: 1.00, det: -0.0004 },
            { n: 1, amp: 0.44 * safeVit + 0.12 * fadeMix, decay: 0.92, det: +0.0005 },
            { n: 2, amp: 0.54 * safeVit + 0.20 * fadeMix, decay: 0.72, det: 0.0 },
            { n: 3, amp: 0.26 * safeVit + 0.08 * fadeMix, decay: 0.52, det: 0.0 },
            { n: 4, amp: 0.13 * safeVit, decay: 0.36, det: 0.0 },
          ]
        : [
            { n: 1, amp: 1.00, decay: 1.00, det: -0.0003 },
            { n: 1, amp: 0.42 * safeVit + 0.16 * fadeMix, decay: 0.90, det: +0.0004 },
            { n: 2, amp: 0.35 * safeVit + 0.26 * fadeMix, decay: 0.64, det: 0.0 },
            { n: 3, amp: 0.14 * safeVit + 0.12 * fadeMix, decay: 0.40, det: 0.0 },
          ];
      if (fadeMix > 0.12 && safeMidi >= 56) {
        partials.push({ n: 2.756, amp: 0.14 * fadeMix, decay: 0.28, det: 0.0 });
        partials.push({ n: 4.0, amp: 0.10 * fadeMix, decay: 0.22, det: 0.0 });
      }
    }

    const pitchScale = safeMidi < 52 ? 1.35 : safeMidi > 76 ? 0.80 : 1.0;
    const maxRel = useLite ? 1.85 : 3.6;
    const release = Math.max(0.45, Math.min(maxRel, safeDur * (1.45 + 0.30 * fadeMix) * pitchScale));
    const stopAt = safeT0 + release + 0.06;

    const voiceObj = { sources: [], nodes: [noteFilter], disposed: false };
    if (noteOut !== noteFilter) voiceObj.nodes.push(noteOut);

    for (const pt of partials) {
      if (pt.amp < 0.005) continue;
      const pf = freq * pt.n * Math.sqrt(1 + B * pt.n * pt.n) * (1 + pt.det);
      if (pf > 11000) continue;
      const osc = ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.setValueAtTime(pf, safeT0);

      const g = ctx.createGain();
      const pAmp = peak * pt.amp;
      const pRel = Math.max(0.18, release * pt.decay);
      g.gain.setValueAtTime(0.0001, safeT0);
      g.gain.linearRampToValueAtTime(pAmp, safeT0 + (0.006 + 0.004 * fadeMix));
      g.gain.exponentialRampToValueAtTime(Math.max(0.0002, pAmp * 0.46), safeT0 + Math.min(0.16, pRel * 0.25));
      g.gain.exponentialRampToValueAtTime(0.0001, safeT0 + pRel);

      osc.connect(g);
      g.connect(noteFilter);
      osc.start(safeT0);
      osc.stop(stopAt);
      voiceObj.sources.push(osc);
      voiceObj.nodes.push(osc, g);
    }

    if (hammerBuf && !useLite) {
      const hSrc = ctx.createBufferSource();
      hSrc.buffer = hammerBuf;
      const hFilt = ctx.createBiquadFilter();
      hFilt.type = "bandpass";
      hFilt.frequency.setValueAtTime(Math.min(2800, Math.max(450, freq * (2.2 + 0.8 * fadeMix))), safeT0);
      hFilt.Q.value = 1.2 + 1.2 * fadeMix;
      const hGain = ctx.createGain();
      hGain.gain.setValueAtTime(peak * (0.18 + 0.26 * velNorm) * (0.65 + 0.35 * safeVit), safeT0);
      hSrc.connect(hFilt);
      hFilt.connect(hGain);
      hGain.connect(noteFilter);
      hSrc.start(safeT0);
      voiceObj.sources.push(hSrc);
      voiceObj.nodes.push(hSrc, hFilt, hGain);
    }

    if (trackNodes && voiceObj.sources.length > 0) {
      this.activeVoices.push(voiceObj);
      voiceObj.sources[0].onended = () => {
        this._disposeVoice(voiceObj, false);
      };
    }
  }

  playNote(midi, velocity = 72, durSec = 0.8, when = null, voice = "rh", vitalityOverride = null) {
    const ctx = this.ensureContext();
    const t0 = when === null ? ctx.currentTime + 0.004 : Math.max(ctx.currentTime + 0.004, safeNum(when, ctx.currentTime + 0.004, 0, 1e6));
    const vit = vitalityOverride === null ? this.vitality : safeNum(vitalityOverride, this.vitality, 0, 1);
    this._scheduleNoteOnGraph(ctx, this.input, this.hammerBuf, midi, velocity, durSec, t0, voice, vit, true, IS_MOBILE);
  }

  stopAll() {
    if (this.schedulerInterval !== null) {
      clearInterval(this.schedulerInterval);
      this.schedulerInterval = null;
    }
    for (const id of this.activeTimers) clearTimeout(id);
    this.activeTimers.clear();
    const copy = this.activeVoices.slice();
    for (const v of copy) {
      this._disposeVoice(v, true);
    }
    this.activeVoices = [];
  }

  _sanitizePiece(piece) {
    const p = (piece && typeof piece === "object") ? piece : {};
    const bpm = safeNum(p.bpm, 84, 40, 200);
    const spb = p.meter === "3/4" || p.stepsPerBar === 12 ? 12 : 16;
    const stepSec = 60.0 / (bpm * 4.0);
    const rawNotes = Array.isArray(p.notes) ? p.notes.slice(0, 512) : [];
    const notes = [];
    for (const nd of rawNotes) {
      if (!nd || typeof nd !== "object") continue;
      const step = Math.round(safeNum(nd.step, 0, 0, 1024));
      const durSteps = Math.round(safeNum(nd.durSteps !== undefined ? nd.durSteps : nd.dur_steps, 4, 1, 32));
      const pitch = Math.round(safeNum(nd.pitch, 60, 36, 96));
      const velocity = Math.round(safeNum(nd.velocity, 68, 1, 127));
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
    const maxStep = notes.reduce((m, nd) => Math.max(m, nd.step), 0);
    const bars = Math.max(1, Math.min(64, Math.floor(maxStep / spb) + 1));
    return { bpm, spb, stepSec, maxStep, bars, notes };
  }

  _computeStretchedSchedule(clean) {
    const { spb, maxStep, stepSec } = clean;
    const finalBarStart = Math.max(0, Math.floor(maxStep / spb) * spb);
    const stretchedTimeSec = (step) => {
      if (step <= finalBarStart) return step * stepSec;
      const intoFinal = step - finalBarStart;
      const frac = Math.min(1, intoFinal / spb);
      return finalBarStart * stepSec + intoFinal * stepSec * (1 + 0.24 * frac * frac);
    };
    return { spb, maxStep, stepSec, stretchedTimeSec };
  }

  playPiece(piece, { onNoteStart, onNoteEnd, onBarStart, onComplete, vitalityOverride = null } = {}) {
    this.stopAll();
    const clean = this._sanitizePiece(piece);
    if (clean.notes.length === 0) {
      if (onComplete) onComplete();
      return;
    }

    this.ensureContext();
    const { spb, maxStep, stretchedTimeSec } = this._computeStretchedSchedule(clean);
    const nBars = Math.min(64, clean.bars);
    const prevVit = this.vitality;
    if (vitalityOverride !== null) this.setVitality(vitalityOverride);

    const startWallMs = performance.now() + 80;
    const barTimes = [];
    for (let b = 0; b < nBars; b++) {
      barTimes.push(startWallMs + stretchedTimeSec(b * spb) * 1000);
    }

    let maxEndMs = startWallMs + 300;
    const items = clean.notes.map((nd) => {
      const jitterSec = (Math.random() - 0.5) * 0.011;
      const offsetSec = Math.max(0, stretchedTimeSec(nd.step) + jitterSec);
      const startMs = startWallMs + offsetSec * 1000;
      const isFinalChord = nd.step >= maxStep - 1;
      const dur = Math.max(0.24, nd.durSec * (isFinalChord ? 1.55 : 1.0));
      const endMs = startMs + Math.max(150, dur * 950);
      if (endMs > maxEndMs) maxEndMs = endMs;
      return {
        nd,
        startMs,
        endMs,
        dur,
        vel: isFinalChord ? Math.max(46, nd.velocity - 6) : nd.velocity,
        audioScheduled: false,
        uiStarted: false,
        uiEnded: false,
      };
    });

    const finishAtMs = maxEndMs + 380;
    let nextBarIdx = 0;
    const LOOKAHEAD_MS = 110;

    // Single lightweight interval scheduler (ZERO 200-timer storms, ZERO zombie nodes on suspended AudioContext!)
    const tick = () => {
      const now = performance.now();

      if (onBarStart) {
        while (nextBarIdx < barTimes.length && now >= barTimes[nextBarIdx]) {
          try { onBarStart(nextBarIdx); } catch (_) {}
          nextBarIdx++;
        }
      }

      const audioRunning = Boolean(this.ctx && this.ctx.state === "running");
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (!it.audioScheduled && now + LOOKAHEAD_MS >= it.startMs) {
          // Skip overdue notes after a timer stall so 40 notes never fire simultaneously in one frame!
          if ((now - it.startMs) > 200) {
            it.audioScheduled = true;
          } else if (audioRunning) {
            it.audioScheduled = true;
            try {
              const remSec = Math.max(0.008, (it.startMs - now) / 1000);
              this.playNote(it.nd.pitch, it.vel, it.dur, this.ctx.currentTime + remSec, it.nd.voice, vitalityOverride);
            } catch (_) {}
          }
        }
        if (onNoteStart && !it.uiStarted && now >= it.startMs) {
          it.uiStarted = true;
          try { onNoteStart(it.nd); } catch (_) {}
        }
        if (onNoteEnd && !it.uiEnded && now >= it.endMs) {
          it.uiEnded = true;
          try { onNoteEnd(it.nd); } catch (_) {}
        }
      }

      if (now >= finishAtMs) {
        if (this.schedulerInterval !== null) {
          clearInterval(this.schedulerInterval);
          this.schedulerInterval = null;
        }
        if (vitalityOverride !== null) this.setVitality(prevVit);
        if (onComplete) onComplete();
      }
    };

    tick();
    this.schedulerInterval = setInterval(tick, 35);
  }

  async renderPieceToWavBlob(piece, vitality = this.vitality) {
    const clean = this._sanitizePiece(piece);
    if (clean.notes.length === 0) return null;
    const { maxStep, stretchedTimeSec } = this._computeStretchedSchedule(clean);
    let totalDur = 0;
    for (const nd of clean.notes) {
      const endT = stretchedTimeSec(nd.step) + Math.max(0.4, nd.durSec * 1.55);
      if (endT > totalDur) totalDur = endT;
    }
    // Hard safety cap: never allocate > 60s OfflineAudioContext buffer
    const cappedDur = Math.min(60.0, Math.max(1.0, totalDur + 2.2));
    const sampleRate = 44100;
    const length = Math.ceil(cappedDur * sampleRate);
    const offline = new OfflineAudioContext(2, length, sampleRate);
    const safeVit = safeNum(vitality, 1.0, 0, 1);
    const graph = this._buildMasterGraph(offline, safeVit, IS_MOBILE);
    const hammerBuf = IS_MOBILE ? null : this._makeHammerBuffer(offline);

    let scheduledCount = 0;
    for (const nd of clean.notes) {
      const when = 0.08 + stretchedTimeSec(nd.step);
      if (when >= cappedDur - 0.1) continue;
      const isFinal = nd.step >= maxStep - 1;
      const dur = Math.max(0.24, nd.durSec * (isFinal ? 1.55 : 1.0));
      this._scheduleNoteOnGraph(
        offline,
        graph.input,
        hammerBuf,
        nd.pitch,
        isFinal ? Math.max(46, nd.velocity - 6) : nd.velocity,
        dur,
        when,
        nd.voice,
        safeVit,
        false
      );
      scheduledCount++;
    }
    if (scheduledCount === 0) return null;

    const rendered = await offline.startRendering();
    return encodeWavBlob(rendered);
  }
}

function encodeWavBlob(audioBuffer) {
  const numCh = audioBuffer.numberOfChannels;
  const sampleRate = audioBuffer.sampleRate;
  const numFrames = audioBuffer.length;
  const bytesPerSample = 2;
  const blockAlign = numCh * bytesPerSample;
  const dataSize = numFrames * blockAlign;
  const buf = new ArrayBuffer(44 + dataSize);
  const dv = new DataView(buf);

  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataSize, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, numCh, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * blockAlign, true);
  dv.setUint16(32, blockAlign, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataSize, true);

  const chans = [];
  for (let c = 0; c < numCh; c++) chans.push(audioBuffer.getChannelData(c));

  let off = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let c = 0; c < numCh; c++) {
      const s = Math.max(-1, Math.min(1, chans[c][i]));
      dv.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([buf], { type: "audio/wav" });
}
