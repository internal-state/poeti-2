/*
 * poeti2.js - Zero-dependency pure-JavaScript inference engine for Poeti 2
 * (5,134,304-parameter Unified Multimodal Poetry + Classical Piano Transformer, 10.27 MB FP16).
 *
 * ONE single open-weight Transformer running 100% locally offline:
 *   1. Piano Keys IN  -> Pure Classical Piano OUT (two-pianist dialogue, zero forced text)
 *   2. Text IN        -> 4-Line Poem + Tempo/Mood-Matched 4-Bar Classical Piano OUT (shared KV cache)
 *   3. Silence IN     -> Pure 4-Bar Classical Piano Miniature OUT
 *   4. Optional Vitality States -> warm, quiet, fading (omitting defaults naturally to warm)
 *
 * Works natively in browsers, ES Module Web Workers, and Node.js.
 */

// Precomputed 65,536-entry IEEE-754 FP16 -> FP32 lookup table (~10.7x faster weight load on mobile!)
const F16_TABLE = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x03ff;
  if (e === 0) F16_TABLE[h] = f === 0 ? s * 0 : s * Math.pow(2, -24) * f;
  else if (e === 31) F16_TABLE[h] = f === 0 ? s * Infinity : NaN;
  else F16_TABLE[h] = s * Math.pow(2, e - 15) * (1 + f / 1024);
}

function toArrayBuffer(input) {
  if (input instanceof ArrayBuffer) return input;
  if (ArrayBuffer.isView(input)) {
    return input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength);
  }
  throw new TypeError("Expected an ArrayBuffer, TypedArray, or Buffer for model weights");
}

function clampFinite(val, fallback, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export class Poeti2Vocab {
  constructor(json) {
    if (!json || typeof json !== "object") {
      throw new Error("Invalid Poeti 2 vocab JSON: expected an object");
    }
    if (!Number.isInteger(json.vocab_size) || json.vocab_size < 16) {
      throw new Error("Invalid Poeti 2 vocab JSON: invalid vocab_size");
    }
    const textVocabSize = Number.isInteger(json.text_vocab_size) ? json.text_vocab_size : 1024;
    if (textVocabSize < 16 || textVocabSize > json.vocab_size) {
      throw new Error("Invalid Poeti 2 vocab JSON: text_vocab_size out of range");
    }
    if (!Array.isArray(json.id_to_bytes) || json.id_to_bytes.length < textVocabSize) {
      throw new Error("Invalid Poeti 2 vocab JSON: id_to_bytes missing or too short");
    }
    if (!Array.isArray(json.merges) || !json.vocab || typeof json.vocab !== "object") {
      throw new Error("Invalid Poeti 2 vocab JSON: merges or vocab table missing");
    }
    if (!Array.isArray(json.bpm_values) || !Array.isArray(json.vel_values) || !Array.isArray(json.dur_values)) {
      throw new Error("Invalid Poeti 2 vocab JSON: music parameter tables missing");
    }

    this.vocabSize = json.vocab_size;
    this.textVocabSize = textVocabSize;
    this.bosId = json.bos_id;
    this.eosId = json.eos_id;
    this.padId = json.pad_id;
    this.replyTextId = json.reply_text_id;
    this.userTextId = json.user_text_id;
    this.userMusicId = json.user_music_id;
    this.replyMusicId = json.reply_music_id;
    this.stateWarmId = json.state_warm_id;
    this.stateQuietId = json.state_quiet_id;
    this.stateFadingId = json.state_fading_id;

    this.barId = json.bar_id;
    this.meter34Id = json.meter_3_4_id;
    this.meter44Id = json.meter_4_4_id;
    this.bpmStart = json.bpm_start;
    this.bpmValues = json.bpm_values;
    this.velStart = json.vel_start;
    this.velValues = json.vel_values;
    this.posStart = json.pos_start;
    this.posCount = json.pos_count;
    this.durStart = json.dur_start;
    this.durValues = json.dur_values;
    this.pitchStart = json.pitch_start;
    this.pitchMin = json.pitch_min;
    this.pitchMax = json.pitch_max;
    this.pitchCount = this.pitchMax - this.pitchMin + 1;
    this.remStart = json.rem_start;
    this.remMax = json.rem_max;
    this.musicEnd = json.music_end || (this.remStart + this.remMax);

    this.vocab = json.vocab;
    for (const [k, v] of Object.entries(this.vocab)) {
      if (!Number.isInteger(v) || v < 0 || v >= this.textVocabSize) {
        throw new Error(`Invalid Poeti 2 vocab JSON: token ${k} has out-of-range id ${v}`);
      }
    }
    this.idToBytes = json.id_to_bytes.slice(0, this.textVocabSize).map((arr) => new Uint8Array(arr || []));
    this.ranks = new Map();
    for (let i = 0; i < json.merges.length; i++) {
      const pair = json.merges[i];
      if (Array.isArray(pair) && pair.length >= 2) {
        this.ranks.set(pair[0] + "\u0000" + pair[1], i);
      }
    }

    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n++);
      }
    }
    this.b2u = new Array(256);
    for (let i = 0; i < bs.length; i++) {
      this.b2u[bs[i]] = String.fromCharCode(cs[i]);
    }
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder("utf-8", { fatal: false, ignoreBOM: true });
    this.musicIdToToken = json.music_id_to_token || {};
  }

  stateToId(stateName) {
    if (stateName === null || stateName === undefined || stateName === "" || stateName === "none") return null;
    const s = String(stateName).trim().toLowerCase();
    if (s === "warm") return this.stateWarmId;
    if (s === "quiet") return this.stateQuietId;
    if (s === "fading") return this.stateFadingId;
    return null;
  }

  isTextToken(tid) {
    return tid >= 5 && tid < this.textVocabSize;
  }

  isMusicToken(tid) {
    return tid >= this.barId && tid < this.musicEnd;
  }

  remToId(rem) {
    const r = Math.max(1, Math.min(this.remMax, Math.round(rem)));
    return this.remStart + (r - 1);
  }

  idToRem(tid) {
    if (tid >= this.remStart && tid < this.remStart + this.remMax) {
      return (tid - this.remStart) + 1;
    }
    return null;
  }

  isBarOrRem(tid) {
    return tid === this.barId || this.idToRem(tid) !== null;
  }

  nearestBpmId(bpm) {
    const b = clampFinite(bpm, 84, 40, 200);
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < this.bpmValues.length; i++) {
      const d = Math.abs(this.bpmValues[i] - b);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = i;
      }
    }
    return this.bpmStart + bestIdx;
  }

  nearestDurId(ticks16th) {
    const t = clampFinite(ticks16th, 4, 1, 64);
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < this.durValues.length; i++) {
      const d = Math.abs(this.durValues[i] - t);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = i;
      }
    }
    return this.durStart + bestIdx;
  }

  pitchToId(midiPitch) {
    const p = Math.max(this.pitchMin, Math.min(this.pitchMax, Math.round(clampFinite(midiPitch, 60, 0, 127))));
    return this.pitchStart + (p - this.pitchMin);
  }

  encodeText(text) {
    if (text === null || text === undefined) return [];
    const str = String(text);
    if (!str) return [];
    const chunks =
      str.match(/'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g) || [str];
    const ids = [];
    for (const ch of chunks) {
      const bytes = this.encoder.encode(ch);
      let word = Array.from(bytes, (b) => this.b2u[b]);
      while (word.length > 1) {
        let bestRank = Infinity;
        let bestA = null;
        let bestB = null;
        for (let i = 0; i < word.length - 1; i++) {
          const r = this.ranks.get(word[i] + "\u0000" + word[i + 1]);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestA = word[i];
            bestB = word[i + 1];
          }
        }
        if (bestA === null) break;
        const merged = bestA + bestB;
        const next = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
            next.push(merged);
            i += 2;
          } else {
            next.push(word[i]);
            i += 1;
          }
        }
        word = next;
      }
      for (const tok of word) {
        const id = this.vocab[tok];
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }

  decodeText(ids) {
    if (!Array.isArray(ids)) return "";
    let total = 0;
    for (const id of ids) {
      if (id >= 5 && id < this.idToBytes.length) total += this.idToBytes[id].length;
    }
    const buf = new Uint8Array(total);
    let offset = 0;
    for (const id of ids) {
      if (id >= 5 && id < this.idToBytes.length) {
        const b = this.idToBytes[id];
        buf.set(b, offset);
        offset += b.length;
      }
    }
    return this.decoder.decode(buf);
  }

  encodeUserNotes(recordedNotes) {
    if (!Array.isArray(recordedNotes) || recordedNotes.length === 0) return [];
    const sorted = recordedNotes
      .filter((n) => n && typeof n === "object" && Number.isFinite(Number(n.pitch)) && Number.isFinite(Number(n.timeMs)))
      .map((n) => ({
        pitch: Math.max(this.pitchMin, Math.min(this.pitchMax, Math.round(Number(n.pitch)))),
        timeMs: Number(n.timeMs),
        durMs: clampFinite(n.durMs, 420, 120, 4000),
      }))
      .sort((a, b) => a.timeMs - b.timeMs || a.pitch - b.pitch);

    if (sorted.length === 0) return [];
    const trimmed = sorted.length > 24 ? sorted.slice(-24) : sorted;
    const t0 = trimmed[0].timeMs;

    let chosenBpm = 84;
    const iois = [];
    for (let i = 1; i < trimmed.length; i++) {
      const dt = trimmed[i].timeMs - trimmed[i - 1].timeMs;
      if (dt >= 65 && dt <= 2400) iois.push(dt);
    }
    if (iois.length > 0) {
      iois.sort((a, b) => a - b);
      const med = iois[Math.floor(iois.length / 2)];
      if (med >= 850) chosenBpm = 60;
      else if (med >= 620) chosenBpm = 72;
      else if (med >= 420) chosenBpm = 84;
      else if (med >= 270) chosenBpm = 98;
      else chosenBpm = 114;
    } else {
      const avgDur = trimmed.reduce((acc, n) => acc + n.durMs, 0) / trimmed.length;
      if (avgDur >= 700) chosenBpm = 60;
      else if (avgDur >= 380) chosenBpm = 72;
      else chosenBpm = 84;
    }

    const spb = 16;
    let stepMs = 60000 / (chosenBpm * 4);
    const maxSteps = trimmed.length <= 6 ? spb - 1 : spb * 2 - 1;
    const spanMs = trimmed[trimmed.length - 1].timeMs - t0;
    if (spanMs > 0 && spanMs / stepMs > maxSteps - 2) {
      stepMs = spanMs / Math.max(1, maxSteps - 2);
    }

    const norm = [];
    for (let i = 0; i < trimmed.length; i++) {
      const n = trimmed[i];
      const st = Math.min(maxSteps, Math.max(0, Math.round((n.timeMs - t0) / stepMs)));
      const nextGap = (i + 1 < trimmed.length) ? Math.min(1200, trimmed[i + 1].timeMs - n.timeMs) : Math.min(900, stepMs * 4);
      const effDurMs = Math.max(n.durMs, nextGap * 0.72);
      const dur = Math.max(2, Math.min(16, Math.round(effDurMs / stepMs)));
      norm.push({ step: st, pitch: n.pitch, dur });
    }
    norm.sort((a, b) => a.step - b.step || a.pitch - b.pitch);

    const dedup = [];
    for (const item of norm) {
      let step = item.step;
      const prev = dedup[dedup.length - 1];
      if (prev && prev.step === step && prev.pitch === item.pitch) {
        if (step < maxSteps) {
          step += 1;
        } else {
          if (item.dur > prev.dur) prev.dur = item.dur;
          continue;
        }
      }
      dedup.push({ bar: Math.floor(step / spb), pos: step % spb, step, pitch: item.pitch, dur: item.dur });
    }
    dedup.sort((a, b) => a.bar - b.bar || a.pos - b.pos || a.pitch - b.pitch);

    const maxBar = dedup[dedup.length - 1].bar;
    const byBar = new Map();
    for (const it of dedup) {
      if (!byBar.has(it.bar)) byBar.set(it.bar, []);
      byBar.get(it.bar).push(it);
    }

    const tokens = [this.nearestBpmId(chosenBpm)];
    for (let b = 0; b <= maxBar; b++) {
      const notes = byBar.get(b);
      if (!notes || notes.length === 0) {
        if (tokens.length > 1 && tokens[tokens.length - 1] !== this.barId) tokens.push(this.barId);
        continue;
      }
      tokens.push(this.barId);
      let curPos = -1;
      for (const n of notes) {
        if (n.pos !== curPos) {
          tokens.push(this.posStart + n.pos);
          curPos = n.pos;
        }
        tokens.push(this.pitchToId(n.pitch));
        tokens.push(this.nearestDurId(n.dur));
        if (tokens.length >= 83) break;
      }
      if (tokens.length >= 83) break;
    }
    return tokens;
  }

  decodeMusicReply(tokenIds) {
    let meter = "4/4";
    let spb = 16;
    let bpm = 84;
    let barIdx = -1;
    let curPos = 0;
    let curVel = 68;
    let firstRem = null;
    const notes = [];

    if (!Array.isArray(tokenIds)) {
      return { meter, stepsPerBar: spb, bpm, bars: 0, firstRem, totalSec: 0, barStartSecs: [], notes };
    }

    for (let i = 0; i < tokenIds.length; i++) {
      const tid = tokenIds[i];
      if (tid === this.eosId) break;
      if (tid === this.meter34Id) {
        meter = "3/4";
        spb = 12;
      } else if (tid === this.meter44Id) {
        meter = "4/4";
        spb = 16;
      } else if (tid >= this.bpmStart && tid < this.bpmStart + this.bpmValues.length) {
        bpm = this.bpmValues[tid - this.bpmStart];
      } else if (this.isBarOrRem(tid)) {
        if (firstRem === null) {
          const r = this.idToRem(tid);
          if (r !== null) firstRem = r;
        }
        barIdx += 1;
        curPos = 0;
      } else if (tid >= this.posStart && tid < this.posStart + this.posCount) {
        if (barIdx < 0) barIdx = 0;
        curPos = Math.min(tid - this.posStart, spb - 1);
      } else if (tid >= this.velStart && tid < this.velStart + this.velValues.length) {
        curVel = this.velValues[tid - this.velStart];
      } else if (tid >= this.pitchStart && tid < this.pitchStart + this.pitchCount) {
        if (barIdx < 0) barIdx = 0;
        const pitch = this.pitchMin + (tid - this.pitchStart);
        let durSteps = 4;
        if (i + 1 < tokenIds.length) {
          const next = tokenIds[i + 1];
          if (next >= this.durStart && next < this.durStart + this.durValues.length) {
            durSteps = this.durValues[next - this.durStart];
            i += 1;
          }
        }
        notes.push({
          step: barIdx * spb + curPos,
          bar: barIdx,
          durSteps,
          pitch,
          velocity: curVel,
          voice: pitch >= 60 ? "rh" : "lh",
        });
      }
    }

    const stepSec = 60.0 / (bpm * 4.0);
    let totalSec = 0;
    for (const nd of notes) {
      nd.timeSec = nd.step * stepSec;
      nd.durSec = nd.durSteps * stepSec;
      if (nd.timeSec + nd.durSec > totalSec) totalSec = nd.timeSec + nd.durSec;
    }

    const bars = Math.max(0, barIdx + 1);
    const barStartSecs = [];
    for (let b = 0; b < bars; b++) {
      barStartSecs.push(b * spb * stepSec);
    }

    return {
      meter,
      stepsPerBar: spb,
      bpm,
      bars,
      firstRem,
      totalSec,
      barStartSecs,
      notes,
    };
  }
}

export function detectHarmonyPitchClasses(piece) {
  const notes = (piece && Array.isArray(piece.notes)) ? piece.notes : [];
  if (notes.length === 0) return new Set([0, 2, 4, 5, 7, 9, 11]);
  const w = new Array(12).fill(0);
  for (const nd of notes) {
    if (!nd || !Number.isFinite(Number(nd.pitch))) continue;
    w[((Math.round(Number(nd.pitch)) % 12) + 12) % 12] += Math.max(1, Number(nd.durSteps) || 2);
  }
  const MAJ = [0, 2, 4, 5, 7, 9, 11];
  const MIN = [0, 2, 3, 5, 7, 8, 10];
  let bestScore = -1;
  let bestSet = MAJ;
  for (let root = 0; root < 12; root++) {
    for (const sc of [MAJ, MIN]) {
      let score = 0;
      for (const iv of sc) score += w[(root + iv) % 12];
      score += 0.35 * w[root];
      if (score > bestScore) {
        bestScore = score;
        bestSet = sc.map((iv) => (root + iv) % 12);
      }
    }
  }
  return new Set(bestSet);
}

export function buildMidiFile(piece) {
  const safePiece = (piece && typeof piece === "object") ? piece : {};
  const tpb = 480;
  const stepTicks = tpb / 4;
  const bpm = clampFinite(safePiece.bpm, 84, 40, 200);
  const tempoUs = Math.round(60_000_000 / bpm);

  const rawNotes = Array.isArray(safePiece.notes) ? safePiece.notes.slice(0, 2048) : [];
  const events = [];
  for (const nd of rawNotes) {
    if (!nd || typeof nd !== "object") continue;
    const step = clampFinite(nd.step, 0, 0, 4096);
    const durSteps = clampFinite(nd.durSteps !== undefined ? nd.durSteps : nd.dur_steps, 4, 1, 64);
    const st = Math.round(step * stepTicks);
    const en = st + Math.max(30, Math.round(durSteps * stepTicks));
    const p = Math.round(clampFinite(nd.pitch, 60, 0, 127));
    const v = Math.round(clampFinite(nd.velocity, 68, 1, 127));
    events.push({ tick: st, ord: 1, bytes: [0x90, p, v] });
    events.push({ tick: en, ord: 0, bytes: [0x80, p, 0] });
  }
  events.sort((a, b) => a.tick - b.tick || a.ord - b.ord);

  const track = [];
  const pushVLQ = (val) => {
    let v = Math.max(0, Math.min(0x0fffffff, Math.floor(Number.isFinite(val) ? val : 0))) >>> 0;
    const buf = [v & 0x7f];
    while ((v >>>= 7) > 0) buf.unshift((v & 0x7f) | 0x80);
    for (const b of buf) track.push(b);
  };

  pushVLQ(0);
  track.push(0xff, 0x51, 0x03, (tempoUs >> 16) & 0xff, (tempoUs >> 8) & 0xff, tempoUs & 0xff);
  const num = safePiece.meter === "3/4" ? 3 : 4;
  pushVLQ(0);
  track.push(0xff, 0x58, 0x04, num, 2, 24, 8);
  pushVLQ(0);
  track.push(0xc0, 0);

  let curTick = 0;
  for (const ev of events) {
    pushVLQ(Math.max(0, ev.tick - curTick));
    curTick = ev.tick;
    for (const b of ev.bytes) track.push(b);
  }
  pushVLQ(stepTicks * 4);
  track.push(0xff, 0x2f, 0x00);

  const out = new Uint8Array(14 + 8 + track.length);
  const dv = new DataView(out.buffer);
  out.set([0x4d, 0x54, 0x68, 0x64], 0);
  dv.setUint32(4, 6, false);
  dv.setUint16(8, 0, false);
  dv.setUint16(10, 1, false);
  dv.setUint16(12, tpb, false);
  out.set([0x4d, 0x54, 0x72, 0x6b], 14);
  dv.setUint32(18, track.length, false);
  out.set(track, 22);
  return out;
}

export class Poeti2Model {
  static async load(weightsUrl, vocabUrl, { onProgress = null, timeoutMs = 120_000, stallMs = 30_000 } = {}) {
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    let hardTimer = null;
    let stallTimer = null;
    const clearAll = () => {
      if (hardTimer) clearTimeout(hardTimer);
      if (stallTimer) clearTimeout(stallTimer);
    };
    const armStall = () => {
      if (!ctrl) return;
      if (stallTimer) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => ctrl.abort(), stallMs);
    };
    if (ctrl) {
      hardTimer = setTimeout(() => ctrl.abort(), timeoutMs);
      armStall();
    }
    const fetchOpts = ctrl ? { signal: ctrl.signal } : {};

    try {
      const vPromise = fetch(vocabUrl, fetchOpts).then((r) => {
        if (!r.ok) throw new Error(`Could not load vocab (${r.status})`);
        return r.json();
      });
      const wRes = await fetch(weightsUrl, fetchOpts);
      if (!wRes.ok) throw new Error(`Could not load weights (${wRes.status})`);
      armStall();

      let buf;
      if (onProgress && wRes.body && wRes.headers.get("content-length")) {
        const total = parseInt(wRes.headers.get("content-length"), 10);
        const reader = wRes.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          armStall();
          chunks.push(value);
          received += value.length;
          onProgress(Math.min(1, received / Math.max(1, total)));
        }
        const merged = new Uint8Array(received);
        let off = 0;
        for (const ch of chunks) {
          merged.set(ch, off);
          off += ch.length;
        }
        buf = merged.buffer;
      } else {
        buf = await wRes.arrayBuffer();
        if (onProgress) onProgress(1);
      }

      const vocabJson = await vPromise;
      return new Poeti2Model(buf, vocabJson);
    } finally {
      clearAll();
    }
  }

  constructor(bufferInput, vocabJson) {
    const buffer = toArrayBuffer(bufferInput);
    this.vocab = new Poeti2Vocab(vocabJson);
    if (buffer.byteLength < 40) throw new Error("Poeti 2 binary file is truncated");
    const dv = new DataView(buffer);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== "COMP") throw new Error(`Invalid Poeti 2 binary header: ${magic}`);

    const version = dv.getUint32(4, true);
    const quant = dv.getUint32(8, true);
    if (version !== 1 || quant !== 16) throw new Error(`Unsupported Poeti 2 format v${version} q${quant}`);

    this.vocabSize = dv.getUint32(12, true);
    this.nLayer = dv.getUint32(16, true);
    this.nHead = dv.getUint32(20, true);
    this.dModel = dv.getUint32(24, true);
    this.dFf = dv.getUint32(28, true);
    this.maxSeqLen = dv.getUint32(32, true);
    this.ropeTheta = dv.getFloat32(36, true);

    if (
      this.vocabSize !== this.vocab.vocabSize ||
      this.nLayer < 1 || this.nLayer > 256 ||
      this.nHead < 1 || this.nHead > 256 ||
      this.dModel < 2 || this.dModel > 16384 ||
      this.dFf < 1 || this.dFf > 65536 ||
      this.maxSeqLen < 1 || this.maxSeqLen > 32768 ||
      (this.dModel % this.nHead) !== 0 ||
      ((this.dModel / this.nHead) % 2) !== 0 ||
      !Number.isFinite(this.ropeTheta) || this.ropeTheta <= 0
    ) {
      throw new Error("Invalid Poeti 2 dimensions in header");
    }
    this.headDim = this.dModel / this.nHead;

    const V = this.vocabSize, L = this.nLayer, D = this.dModel, F = this.dFf, T = this.maxSeqLen;
    const expectedElems = V * D + L * (2 * D + 4 * D * D + 3 * F * D) + D;
    const expectedBytes = 40 + expectedElems * 2;
    if (buffer.byteLength !== expectedBytes) {
      throw new Error(`Invalid Poeti 2 binary size (expected ${expectedBytes}, got ${buffer.byteLength})`);
    }
    this.paramCount = expectedElems;
    this.byteSize = buffer.byteLength;

    const u16 = new Uint16Array(buffer, 40, expectedElems);
    let cursor = 0;
    const take = (n) => {
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = F16_TABLE[u16[cursor++]];
      return out;
    };

    this.tokEmb = take(V * D);
    this.layers = [];
    for (let l = 0; l < L; l++) {
      this.layers.push({
        norm1: take(D),
        wq: take(D * D),
        wk: take(D * D),
        wv: take(D * D),
        wo: take(D * D),
        norm2: take(D),
        wGate: take(F * D),
        wUp: take(F * D),
        wDown: take(D * F),
      });
    }
    this.normF = take(D);

    const half = this.headDim / 2;
    this.ropeCos = new Float32Array(T * half);
    this.ropeSin = new Float32Array(T * half);
    for (let pos = 0; pos < T; pos++) {
      for (let i = 0; i < half; i++) {
        const freq = pos / Math.pow(this.ropeTheta, (2 * i) / this.headDim);
        this.ropeCos[pos * half + i] = Math.cos(freq);
        this.ropeSin[pos * half + i] = Math.sin(freq);
      }
    }

    this.keyCache = new Float32Array(L * T * D);
    this.valCache = new Float32Array(L * T * D);
    this.x = new Float32Array(D);
    this.xb = new Float32Array(D);
    this.xb2 = new Float32Array(D);
    this.q = new Float32Array(D);
    this.att = new Float32Array(this.nHead * T);
    this.hb = new Float32Array(F);
    this.hb2 = new Float32Array(F);
    this.logits = new Float32Array(V);
    this.workLogits = new Float32Array(V);
    this.candIds = new Int32Array(V);
    this.candScores = new Float32Array(V);
    this.candProbs = new Float32Array(V);
    this.cachedTokens = [];
  }

  resetCache() {
    this.cachedTokens = [];
  }

  _prefill(tokens, onStep = null) {
    this.cachedTokens = [];
    for (let i = 0; i < tokens.length && i < this.maxSeqLen; i++) {
      if (onStep && (i % 8) === 0) onStep();
      this.forward(tokens[i], i);
      this.cachedTokens.push(tokens[i]);
    }
  }

  _advance(token) {
    if (this.cachedTokens.length >= this.maxSeqLen) return false;
    const pos = this.cachedTokens.length;
    this.forward(token, pos);
    this.cachedTokens.push(token);
    return true;
  }

  _rmsnorm(out, x, w) {
    let ss = 0;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const scale = 1 / Math.sqrt(ss / x.length + 1e-6);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * w[i];
  }

  _matmul(out, x, w, rows, cols) {
    const end8 = cols & ~7;
    for (let r = 0; r < rows; r++) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      const off = r * cols;
      let j = 0;
      for (; j < end8; j += 8) {
        const o = off + j;
        a0 += w[o] * x[j] + w[o + 1] * x[j + 1];
        a1 += w[o + 2] * x[j + 2] + w[o + 3] * x[j + 3];
        a2 += w[o + 4] * x[j + 4] + w[o + 5] * x[j + 5];
        a3 += w[o + 6] * x[j + 6] + w[o + 7] * x[j + 7];
      }
      let acc = (a0 + a1) + (a2 + a3);
      for (; j < cols; j++) acc += w[off + j] * x[j];
      out[r] = acc;
    }
  }

  forward(token, pos) {
    if (token < 0 || token >= this.vocabSize || pos < 0 || pos >= this.maxSeqLen) {
      throw new RangeError(`forward out of range: token=${token}, pos=${pos}`);
    }
    const D = this.dModel, F = this.dFf, H = this.nHead, HD = this.headDim, T = this.maxSeqLen;
    const half = HD >> 1;
    const rOff = pos * half;
    this.x.set(this.tokEmb.subarray(token * D, (token + 1) * D));

    for (let l = 0; l < this.nLayer; l++) {
      const lay = this.layers[l];
      this._rmsnorm(this.xb, this.x, lay.norm1);

      const loff = l * T * D;
      const kOff = loff + pos * D;
      const kView = this.keyCache.subarray(kOff, kOff + D);
      const vView = this.valCache.subarray(kOff, kOff + D);

      this._matmul(this.q, this.xb, lay.wq, D, D);
      this._matmul(kView, this.xb, lay.wk, D, D);
      this._matmul(vView, this.xb, lay.wv, D, D);

      for (let h = 0; h < H; h++) {
        const hOff = h * HD;
        for (let i = 0; i < half; i++) {
          const fcr = this.ropeCos[rOff + i];
          const fci = this.ropeSin[rOff + i];
          const idx0 = hOff + (i << 1);
          const idx1 = idx0 + 1;
          const q0 = this.q[idx0], q1 = this.q[idx1];
          this.q[idx0] = q0 * fcr - q1 * fci;
          this.q[idx1] = q0 * fci + q1 * fcr;
          const k0 = kView[idx0], k1 = kView[idx1];
          kView[idx0] = k0 * fcr - k1 * fci;
          kView[idx1] = k0 * fci + k1 * fcr;
        }
      }

      const scale = 1 / Math.sqrt(HD);
      for (let h = 0; h < H; h++) {
        const hOff = h * HD;
        const attOff = h * T;
        let maxVal = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const ktOff = loff + t * D + hOff;
          let dot = 0;
          for (let i = 0; i < HD; i++) dot += this.q[hOff + i] * this.keyCache[ktOff + i];
          const s = dot * scale;
          this.att[attOff + t] = s;
          if (s > maxVal) maxVal = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) {
          const e = Math.exp(this.att[attOff + t] - maxVal);
          this.att[attOff + t] = e;
          sum += e;
        }
        const invSum = 1 / sum;
        for (let i = 0; i < HD; i++) this.xb[hOff + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = this.att[attOff + t] * invSum;
          const vtOff = loff + t * D + hOff;
          for (let i = 0; i < HD; i++) this.xb[hOff + i] += a * this.valCache[vtOff + i];
        }
      }

      this._matmul(this.xb2, this.xb, lay.wo, D, D);
      for (let i = 0; i < D; i++) this.x[i] += this.xb2[i];

      this._rmsnorm(this.xb, this.x, lay.norm2);
      this._matmul(this.hb, this.xb, lay.wGate, F, D);
      this._matmul(this.hb2, this.xb, lay.wUp, F, D);
      for (let i = 0; i < F; i++) {
        const g = this.hb[i];
        this.hb[i] = (g / (1 + Math.exp(-g))) * this.hb2[i];
      }
      this._matmul(this.xb, this.hb, lay.wDown, D, F);
      for (let i = 0; i < D; i++) this.x[i] += this.xb[i];
    }

    this._rmsnorm(this.x, this.x, this.normF);
    this._matmul(this.logits, this.x, this.tokEmb, this.vocabSize, D);
    return this.logits;
  }

  _sampleFromLogits(logitsArr, allowed, temperature, topK, minP, protectId = -1) {
    const V = this.vocabSize;
    const temp = clampFinite(temperature, 0.72, 0.05, 2.5);
    const safeMinP = clampFinite(minP, 0.04, 0, 0.95);
    const safeTopK = Math.max(0, Math.floor(clampFinite(topK, 32, 0, V)));
    const ids = this.candIds;
    const scores = this.candScores;
    const probs = this.candProbs;
    const invT = 1 / temp;

    let n = 0;
    for (let i = 0; i < V; i++) {
      if (!allowed || allowed[i]) {
        const val = logitsArr[i];
        ids[n] = i;
        scores[n] = Number.isFinite(val) ? val * invT : -1e30;
        n++;
      }
    }
    if (n === 0) return this.vocab.eosId;

    // Partial selection sort for top-K (zero heap allocations per token!)
    const k = safeTopK > 0 && n > safeTopK ? safeTopK : n;
    for (let i = 0; i < k; i++) {
      let best = i;
      let bestS = scores[i];
      for (let j = i + 1; j < n; j++) {
        if (scores[j] > bestS) {
          bestS = scores[j];
          best = j;
        }
      }
      if (best !== i) {
        scores[best] = scores[i];
        scores[i] = bestS;
        const ti = ids[best];
        ids[best] = ids[i];
        ids[i] = ti;
      }
    }

    const maxL = scores[0];
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const p = Math.exp(Math.max(-60, scores[i] - maxL));
      probs[i] = p;
      sum += p;
    }
    if (!(sum > 0)) return ids[0];

    const pMax = probs[0] / sum;
    const thresh = pMax * safeMinP;
    let filteredSum = 0;
    let keptN = 0;
    for (let i = 0; i < k; i++) {
      const prob = probs[i] / sum;
      if (prob >= thresh || (protectId >= 0 && ids[i] === protectId) || keptN === 0) {
        ids[keptN] = ids[i];
        probs[keptN] = prob;
        filteredSum += prob;
        keptN++;
      }
    }

    let r = Math.random() * filteredSum;
    for (let i = 0; i < keptN; i++) {
      r -= probs[i];
      if (r <= 0) return ids[i];
    }
    return ids[keptN - 1];
  }

  _generateMusicFromCache(opts = {}) {
    const o = (opts && typeof opts === "object") ? opts : {};
    const temperature = clampFinite(o.temperature, 0.78, 0.05, 2.5);
    const minP = clampFinite(o.minP, 0.04, 0, 0.95);
    const topK = Math.floor(clampFinite(o.topK, 32, 0, this.vocabSize));
    const maxNewTokens = Math.floor(clampFinite(o.maxNewTokens, 300, 1, this.maxSeqLen));
    const rawMode = Boolean(o.rawMode);
    const onStep = typeof o.onStep === "function" ? o.onStep : null;

    const v = this.vocab;
    const replyTokens = [];
    const allowed = rawMode ? null : new Uint8Array(this.vocabSize);
    let state = "EXPECT_METER";
    let spb = 16;
    let remCur = 0;
    let curPos = -1;
    let notesAtPos = 0;
    let lastPitchAtPos = -1;
    const recentTopPitches = [];
    let currentPosMaxPitch = -1;
    const pastBarPitchSeqs = [];
    let currentBarPitches = [];

    for (let step = 0; step < maxNewTokens && this.cachedTokens.length < this.maxSeqLen; step++) {
      if (onStep && (step % 12) === 0) onStep();
      let nextId;
      if (rawMode) {
        nextId = this._sampleFromLogits(this.logits, null, temperature, topK, minP, v.eosId);
      } else {
        allowed.fill(0);
        if (state === "EXPECT_METER") {
          allowed[v.meter34Id] = 1;
          allowed[v.meter44Id] = 1;
        } else if (state === "EXPECT_BPM") {
          for (let i = 0; i < v.bpmValues.length; i++) allowed[v.bpmStart + i] = 1;
        } else if (state === "EXPECT_FIRST_BAR") {
          for (let i = 0; i < v.remMax; i++) allowed[v.remStart + i] = 1;
        } else if (state === "AFTER_BAR") {
          for (let i = 0; i < spb; i++) allowed[v.posStart + i] = 1;
        } else if (state === "AFTER_POS") {
          for (let i = 0; i < v.velValues.length; i++) allowed[v.velStart + i] = 1;
          for (let i = 0; i < v.pitchCount; i++) allowed[v.pitchStart + i] = 1;
        } else if (state === "AFTER_VEL") {
          const lo = lastPitchAtPos < 0 ? v.pitchStart : lastPitchAtPos + 1;
          if (lo < v.pitchStart + v.pitchCount) {
            for (let i = lo; i < v.pitchStart + v.pitchCount; i++) allowed[i] = 1;
          } else {
            allowed[remCur > 1 ? v.remToId(remCur - 1) : v.eosId] = 1;
          }
        } else if (state === "AFTER_NOTE") {
          for (let i = 0; i < v.durValues.length; i++) allowed[v.durStart + i] = 1;
        } else if (state === "AFTER_DUR") {
          if (notesAtPos < 6 && lastPitchAtPos + 1 < v.pitchStart + v.pitchCount) {
            for (let i = lastPitchAtPos + 1; i < v.pitchStart + v.pitchCount; i++) allowed[i] = 1;
            for (let i = 0; i < v.velValues.length; i++) allowed[v.velStart + i] = 1;
          }
          for (let i = curPos + 1; i < spb; i++) allowed[v.posStart + i] = 1;
          if (remCur > 1) allowed[v.remToId(remCur - 1)] = 1;
          else allowed[v.eosId] = 1;
        }

        const workLogits = this.workLogits;
        workLogits.set(this.logits);
        if (recentTopPitches.length >= 2) {
          const pLast = recentTopPitches[recentTopPitches.length - 1];
          let run = 0;
          for (let k = recentTopPitches.length - 1; k >= 0 && recentTopPitches[k] === pLast; k--) run++;
          if (run >= 4) workLogits[pLast] -= 5.2;
          else if (run === 3) workLogits[pLast] -= 2.8;
          else if (run === 2) workLogits[pLast] -= 1.0;
        }
        if (pastBarPitchSeqs.length >= 2 && (state === "AFTER_POS" || state === "AFTER_VEL" || state === "AFTER_DUR")) {
          const prev1 = pastBarPitchSeqs[pastBarPitchSeqs.length - 1];
          const prev2 = pastBarPitchSeqs[pastBarPitchSeqs.length - 2];
          const idx = currentBarPitches.length;
          const prevBarsIdentical = prev1.length === prev2.length && prev1.every((p, i) => p === prev2[i]);
          if (prevBarsIdentical && idx < prev1.length && currentBarPitches.every((p, i) => p === prev1[i])) {
            workLogits[prev1[idx]] -= 3.6;
          }
        }
        nextId = this._sampleFromLogits(workLogits, allowed, temperature, topK, minP, remCur === 1 ? v.eosId : -1);
      }

      replyTokens.push(nextId);
      if (nextId === v.eosId) break;
      this._advance(nextId);

      if (!rawMode) {
        if (state === "EXPECT_METER") {
          spb = nextId === v.meter34Id ? 12 : 16;
          state = "EXPECT_BPM";
        } else if (state === "EXPECT_BPM") {
          state = "EXPECT_FIRST_BAR";
        } else if (v.isBarOrRem(nextId)) {
          if (currentPosMaxPitch >= 0) recentTopPitches.push(currentPosMaxPitch);
          if (currentBarPitches.length > 0) pastBarPitchSeqs.push(currentBarPitches);
          currentBarPitches = [];
          currentPosMaxPitch = -1;
          const r = v.idToRem(nextId);
          if (r !== null) remCur = r;
          curPos = -1;
          notesAtPos = 0;
          lastPitchAtPos = -1;
          state = "AFTER_BAR";
        } else if (nextId >= v.posStart && nextId < v.posStart + v.posCount) {
          if (currentPosMaxPitch >= 0) recentTopPitches.push(currentPosMaxPitch);
          currentPosMaxPitch = -1;
          curPos = nextId - v.posStart;
          notesAtPos = 0;
          lastPitchAtPos = -1;
          state = "AFTER_POS";
        } else if (nextId >= v.velStart && nextId < v.velStart + v.velValues.length) {
          state = "AFTER_VEL";
        } else if (nextId >= v.pitchStart && nextId < v.pitchStart + v.pitchCount) {
          notesAtPos += 1;
          lastPitchAtPos = nextId;
          currentBarPitches.push(nextId);
          if (nextId > currentPosMaxPitch) currentPosMaxPitch = nextId;
          state = "AFTER_NOTE";
        } else if (nextId >= v.durStart && nextId < v.durStart + v.durValues.length) {
          state = "AFTER_DUR";
        }
      }
    }

    const piece = v.decodeMusicReply(replyTokens);
    piece.tokens = replyTokens;
    return piece;
  }

  respondToMusic(recordedNotes = [], options = {}) {
    const o = (options && typeof options === "object") ? options : {};
    const state = o.state === undefined ? "warm" : o.state;
    const temperature = clampFinite(o.temperature, 0.78, 0.05, 2.5);
    const minP = clampFinite(o.minP, 0.04, 0, 0.95);
    const topK = Math.floor(clampFinite(o.topK, 32, 0, this.vocabSize));
    const maxNewTokens = Math.floor(clampFinite(o.maxNewTokens, 300, 1, this.maxSeqLen));
    const rawMode = Boolean(o.rawMode);
    const onStep = typeof o.onStep === "function" ? o.onStep : null;

    const v = this.vocab;
    const userToks = v.encodeUserNotes(recordedNotes);
    const stateId = v.stateToId(state);
    const prompt = [v.bosId];
    if (stateId !== null) prompt.push(stateId);
    if (userToks.length > 0) {
      prompt.push(v.userMusicId, ...userToks, v.replyMusicId);
    } else {
      prompt.push(v.replyMusicId);
    }

    this.resetCache();
    this._prefill(prompt, onStep);
    if (onStep) onStep();
    const music = this._generateMusicFromCache({ temperature, minP, topK, maxNewTokens, rawMode, onStep });
    music.userTokens = userToks;
    music.state = stateId !== null ? String(state).toLowerCase() : "warm";
    this.resetCache();
    return music;
  }

  respondToText(userText = "", options = {}) {
    const o = (options && typeof options === "object") ? options : {};
    const state = o.state === undefined ? "warm" : o.state;
    const textTemp = clampFinite(o.textTemp, 0.48, 0.05, 2.5);
    const textMinP = clampFinite(o.textMinP, 0.14, 0, 0.95);
    const textTopK = Math.floor(clampFinite(o.textTopK, 28, 0, this.vocabSize));
    const repPen = clampFinite(o.repPen, 1.16, 1.0, 2.5);
    const musicTemp = clampFinite(o.musicTemp, 0.78, 0.05, 2.5);
    const musicMinP = clampFinite(o.musicMinP, 0.04, 0, 0.95);
    const musicTopK = Math.floor(clampFinite(o.musicTopK, 32, 0, this.vocabSize));
    const maxPoemTokens = Math.floor(clampFinite(o.maxPoemTokens, 140, 1, 200));
    const maxMusicTokens = Math.floor(clampFinite(o.maxMusicTokens, 300, 1, 340));
    const rawMode = Boolean(o.rawMode);

    const v = this.vocab;
    const trimmed = String(userText ?? "").trim();
    if (!trimmed) {
      const music = this.composeMiniature({ state, temperature: musicTemp, rawMode });
      return { poem: "", music, poemTokens: [], musicTokens: music.tokens || [], state: state || "warm", rawTransitionOk: true };
    }

    // 64 prompt tokens leaves 512 - 3 - 64 - 140 = 305 tokens for 4-bar classical piano!
    const userIds = v.encodeText(trimmed).slice(0, 64);
    const stateId = v.stateToId(state);
    const prompt = [v.bosId];
    if (stateId !== null) prompt.push(stateId);
    prompt.push(v.userTextId, ...userIds, v.replyTextId);

    this.resetCache();
    const onPhase = typeof o.onPhase === "function" ? o.onPhase : null;
    const onStep = typeof o.onStep === "function" ? o.onStep : null;
    if (onPhase) onPhase("verse");
    this._prefill(prompt, onStep);

    const poemTokens = [];
    const allowedText = rawMode ? null : new Uint8Array(this.vocabSize);
    if (allowedText) {
      for (let i = 5; i < v.textVocabSize; i++) allowedText[i] = 1;
      allowedText[v.replyMusicId] = 1;
    }

    let transitioned = false;
    for (let step = 0; step < maxPoemTokens && this.cachedTokens.length < this.maxSeqLen - 20; step++) {
      if (onStep && (step % 12) === 0) onStep();
      const workLogits = this.workLogits;
      workLogits.set(this.logits);

      if (!rawMode) {
        if (poemTokens.length > 0 && v.decodeText(poemTokens.slice(-2)).trim().toLowerCase().endsWith("co")) {
          const ckId = v.vocab["ck"];
          if (ckId !== undefined) workLogits[ckId] = -1e30;
        }
        if (repPen !== 1.0 && poemTokens.length > 0) {
          const seen = new Set(poemTokens.slice(-48));
          for (const tid of seen) {
            if (tid < 5 || tid >= v.textVocabSize) continue;
            workLogits[tid] = workLogits[tid] > 0 ? workLogits[tid] / repPen : workLogits[tid] * repPen;
          }
        }
        // Guard against consecutive subword loops (e.g., unseen non-Latin UTF-8 byte inputs)
        const plen = poemTokens.length;
        if (plen >= 2 && poemTokens[plen - 1] === poemTokens[plen - 2]) {
          workLogits[poemTokens[plen - 1]] -= 6.5;
        }
        if (plen >= 4 && poemTokens[plen - 1] === poemTokens[plen - 3] && poemTokens[plen - 2] === poemTokens[plen - 4]) {
          workLogits[poemTokens[plen - 2]] -= 6.5;
        }
      }

      const nextId = this._sampleFromLogits(
        workLogits,
        allowedText,
        textTemp,
        textTopK,
        textMinP,
        v.replyMusicId
      );

      if (nextId === v.replyMusicId) {
        transitioned = true;
        this._advance(v.replyMusicId);
        break;
      }
      if (nextId === v.eosId) {
        break;
      }
      poemTokens.push(nextId);
      this._advance(nextId);
    }

    if (!transitioned && !rawMode) {
      this._advance(v.replyMusicId);
    }

    const poem = v.decodeText(poemTokens).trim();
    if (onPhase) onPhase("music");
    const music = (transitioned || !rawMode)
      ? this._generateMusicFromCache({
          temperature: musicTemp,
          minP: musicMinP,
          topK: musicTopK,
          maxNewTokens: maxMusicTokens,
          rawMode,
          onStep,
        })
      : { meter: "4/4", stepsPerBar: 16, bpm: 84, bars: 0, firstRem: null, totalSec: 0, barStartSecs: [], notes: [], tokens: [] };

    this.resetCache();
    return {
      poem,
      music,
      poemTokens,
      musicTokens: music.tokens,
      state: stateId !== null ? String(state).toLowerCase() : "warm",
      rawTransitionOk: transitioned,
    };
  }

  composeMiniature(options = {}) {
    return this.respondToMusic([], options);
  }

  async _prefillAsync(tokens, shouldCancel = null) {
    this.cachedTokens = [];
    for (let i = 0; i < tokens.length && i < this.maxSeqLen; i++) {
      if (shouldCancel && shouldCancel()) throw new Error("Cancelled");
      if (i > 0 && (i % 10) === 0) await new Promise((r) => setTimeout(r, 0));
      this.forward(tokens[i], i);
      this.cachedTokens.push(tokens[i]);
    }
  }

  async _generateMusicFromCacheAsync(opts = {}) {
    const o = (opts && typeof opts === "object") ? opts : {};
    const shouldCancel = typeof o.shouldCancel === "function" ? o.shouldCancel : null;
    const yieldEvery = Math.max(4, Math.floor(clampFinite(o.yieldEvery, 10, 4, 64)));
    const temperature = clampFinite(o.temperature, 0.78, 0.05, 2.5);
    const minP = clampFinite(o.minP, 0.04, 0, 0.95);
    const topK = Math.floor(clampFinite(o.topK, 32, 0, this.vocabSize));
    const maxNewTokens = Math.floor(clampFinite(o.maxNewTokens, 300, 1, this.maxSeqLen));
    const rawMode = Boolean(o.rawMode);

    const v = this.vocab;
    const replyTokens = [];
    const allowed = rawMode ? null : new Uint8Array(this.vocabSize);
    let state = "EXPECT_METER";
    let spb = 16;
    let remCur = 0;
    let curPos = -1;
    let notesAtPos = 0;
    let lastPitchAtPos = -1;
    const recentTopPitches = [];
    let currentPosMaxPitch = -1;
    const pastBarPitchSeqs = [];
    let currentBarPitches = [];

    for (let step = 0; step < maxNewTokens && this.cachedTokens.length < this.maxSeqLen; step++) {
      if (shouldCancel && shouldCancel()) throw new Error("Cancelled");
      if (step > 0 && (step % yieldEvery) === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      let nextId;
      if (rawMode) {
        nextId = this._sampleFromLogits(this.logits, null, temperature, topK, minP, v.eosId);
      } else {
        allowed.fill(0);
        if (state === "EXPECT_METER") {
          allowed[v.meter34Id] = 1;
          allowed[v.meter44Id] = 1;
        } else if (state === "EXPECT_BPM") {
          for (let i = 0; i < v.bpmValues.length; i++) allowed[v.bpmStart + i] = 1;
        } else if (state === "EXPECT_FIRST_BAR") {
          for (let i = 0; i < v.remMax; i++) allowed[v.remStart + i] = 1;
        } else if (state === "AFTER_BAR") {
          for (let i = 0; i < spb; i++) allowed[v.posStart + i] = 1;
        } else if (state === "AFTER_POS") {
          for (let i = 0; i < v.velValues.length; i++) allowed[v.velStart + i] = 1;
          for (let i = 0; i < v.pitchCount; i++) allowed[v.pitchStart + i] = 1;
        } else if (state === "AFTER_VEL") {
          const lo = lastPitchAtPos < 0 ? v.pitchStart : lastPitchAtPos + 1;
          if (lo < v.pitchStart + v.pitchCount) {
            for (let i = lo; i < v.pitchStart + v.pitchCount; i++) allowed[i] = 1;
          } else {
            allowed[remCur > 1 ? v.remToId(remCur - 1) : v.eosId] = 1;
          }
        } else if (state === "AFTER_NOTE") {
          for (let i = 0; i < v.durValues.length; i++) allowed[v.durStart + i] = 1;
        } else if (state === "AFTER_DUR") {
          if (notesAtPos < 6 && lastPitchAtPos + 1 < v.pitchStart + v.pitchCount) {
            for (let i = lastPitchAtPos + 1; i < v.pitchStart + v.pitchCount; i++) allowed[i] = 1;
            for (let i = 0; i < v.velValues.length; i++) allowed[v.velStart + i] = 1;
          }
          for (let i = curPos + 1; i < spb; i++) allowed[v.posStart + i] = 1;
          if (remCur > 1) allowed[v.remToId(remCur - 1)] = 1;
          else allowed[v.eosId] = 1;
        }
        const workLogits = this.workLogits;
        workLogits.set(this.logits);
        if (recentTopPitches.length >= 2) {
          const pLast = recentTopPitches[recentTopPitches.length - 1];
          let run = 0;
          for (let k = recentTopPitches.length - 1; k >= 0 && recentTopPitches[k] === pLast; k--) run++;
          if (run >= 4) workLogits[pLast] -= 5.2;
          else if (run === 3) workLogits[pLast] -= 2.8;
          else if (run === 2) workLogits[pLast] -= 1.0;
        }
        if (pastBarPitchSeqs.length >= 2 && (state === "AFTER_POS" || state === "AFTER_VEL" || state === "AFTER_DUR")) {
          const prev1 = pastBarPitchSeqs[pastBarPitchSeqs.length - 1];
          const prev2 = pastBarPitchSeqs[pastBarPitchSeqs.length - 2];
          const idx = currentBarPitches.length;
          const prevBarsIdentical = prev1.length === prev2.length && prev1.every((p, i) => p === prev2[i]);
          if (prevBarsIdentical && idx < prev1.length && currentBarPitches.every((p, i) => p === prev1[i])) {
            workLogits[prev1[idx]] -= 3.6;
          }
        }
        nextId = this._sampleFromLogits(workLogits, allowed, temperature, topK, minP, remCur === 1 ? v.eosId : -1);
      }

      replyTokens.push(nextId);
      if (nextId === v.eosId) break;
      this._advance(nextId);

      if (!rawMode) {
        if (state === "EXPECT_METER") {
          spb = nextId === v.meter34Id ? 12 : 16;
          state = "EXPECT_BPM";
        } else if (state === "EXPECT_BPM") {
          state = "EXPECT_FIRST_BAR";
        } else if (v.isBarOrRem(nextId)) {
          if (currentPosMaxPitch >= 0) recentTopPitches.push(currentPosMaxPitch);
          if (currentBarPitches.length > 0) pastBarPitchSeqs.push(currentBarPitches);
          currentBarPitches = [];
          currentPosMaxPitch = -1;
          const r = v.idToRem(nextId);
          if (r !== null) remCur = r;
          curPos = -1;
          notesAtPos = 0;
          lastPitchAtPos = -1;
          state = "AFTER_BAR";
        } else if (nextId >= v.posStart && nextId < v.posStart + v.posCount) {
          if (currentPosMaxPitch >= 0) recentTopPitches.push(currentPosMaxPitch);
          currentPosMaxPitch = -1;
          curPos = nextId - v.posStart;
          notesAtPos = 0;
          lastPitchAtPos = -1;
          state = "AFTER_POS";
        } else if (nextId >= v.velStart && nextId < v.velStart + v.velValues.length) {
          state = "AFTER_VEL";
        } else if (nextId >= v.pitchStart && nextId < v.pitchStart + v.pitchCount) {
          notesAtPos += 1;
          lastPitchAtPos = nextId;
          currentBarPitches.push(nextId);
          if (nextId > currentPosMaxPitch) currentPosMaxPitch = nextId;
          state = "AFTER_NOTE";
        } else if (nextId >= v.durStart && nextId < v.durStart + v.durValues.length) {
          state = "AFTER_DUR";
        }
      }
    }

    const piece = v.decodeMusicReply(replyTokens);
    piece.tokens = replyTokens;
    return piece;
  }

  async respondToMusicAsync(recordedNotes = [], options = {}) {
    const o = (options && typeof options === "object") ? options : {};
    const state = o.state === undefined ? "warm" : o.state;
    const temperature = clampFinite(o.temperature, 0.78, 0.05, 2.5);
    const minP = clampFinite(o.minP, 0.04, 0, 0.95);
    const topK = Math.floor(clampFinite(o.topK, 32, 0, this.vocabSize));
    const maxNewTokens = Math.floor(clampFinite(o.maxNewTokens, 300, 1, this.maxSeqLen));
    const rawMode = Boolean(o.rawMode);

    const v = this.vocab;
    const userToks = v.encodeUserNotes(recordedNotes);
    const stateId = v.stateToId(state);
    const prompt = [v.bosId];
    if (stateId !== null) prompt.push(stateId);
    if (userToks.length > 0) prompt.push(v.userMusicId, ...userToks, v.replyMusicId);
    else prompt.push(v.replyMusicId);

    this.resetCache();
    await this._prefillAsync(prompt, o.shouldCancel);
    await new Promise((r) => setTimeout(r, 0));
    const music = await this._generateMusicFromCacheAsync({ temperature, minP, topK, maxNewTokens, rawMode, shouldCancel: o.shouldCancel });
    music.userTokens = userToks;
    music.state = stateId !== null ? String(state).toLowerCase() : "warm";
    this.resetCache();
    return music;
  }

  async respondToTextAsync(userText = "", options = {}) {
    const o = (options && typeof options === "object") ? options : {};
    const onPhase = typeof o.onPhase === "function" ? o.onPhase : null;
    const state = o.state === undefined ? "warm" : o.state;
    const textTemp = clampFinite(o.textTemp, 0.48, 0.05, 2.5);
    const textMinP = clampFinite(o.textMinP, 0.14, 0, 0.95);
    const textTopK = Math.floor(clampFinite(o.textTopK, 28, 0, this.vocabSize));
    const repPen = clampFinite(o.repPen, 1.16, 1.0, 2.5);
    const musicTemp = clampFinite(o.musicTemp, 0.78, 0.05, 2.5);
    const musicMinP = clampFinite(o.musicMinP, 0.04, 0, 0.95);
    const musicTopK = Math.floor(clampFinite(o.musicTopK, 32, 0, this.vocabSize));
    const maxPoemTokens = Math.floor(clampFinite(o.maxPoemTokens, 140, 1, 200));
    const maxMusicTokens = Math.floor(clampFinite(o.maxMusicTokens, 300, 1, 340));
    const rawMode = Boolean(o.rawMode);

    const v = this.vocab;
    const trimmed = String(userText ?? "").trim();
    if (!trimmed) {
      const music = await this.respondToMusicAsync([], { state, temperature: musicTemp, rawMode, shouldCancel: o.shouldCancel });
      return { poem: "", music, poemTokens: [], musicTokens: music.tokens || [], state: state || "warm", rawTransitionOk: true };
    }

    const userIds = v.encodeText(trimmed).slice(0, 64);
    const stateId = v.stateToId(state);
    const prompt = [v.bosId];
    if (stateId !== null) prompt.push(stateId);
    prompt.push(v.userTextId, ...userIds, v.replyTextId);

    this.resetCache();
    await this._prefillAsync(prompt, o.shouldCancel);
    if (onPhase) onPhase("verse");

    const poemTokens = [];
    const allowedText = rawMode ? null : new Uint8Array(this.vocabSize);
    if (allowedText) {
      for (let i = 5; i < v.textVocabSize; i++) allowedText[i] = 1;
      allowedText[v.replyMusicId] = 1;
    }

    let transitioned = false;
    for (let step = 0; step < maxPoemTokens && this.cachedTokens.length < this.maxSeqLen - 20; step++) {
      if (o.shouldCancel && o.shouldCancel()) throw new Error("Cancelled");
      if (step > 0 && (step % 10) === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      const workLogits = this.workLogits;
      workLogits.set(this.logits);

      if (!rawMode) {
        if (poemTokens.length > 0 && v.decodeText(poemTokens.slice(-2)).trim().toLowerCase().endsWith("co")) {
          const ckId = v.vocab["ck"];
          if (ckId !== undefined) workLogits[ckId] = -1e30;
        }
        if (repPen !== 1.0 && poemTokens.length > 0) {
          const seen = new Set(poemTokens.slice(-48));
          for (const tid of seen) {
            if (tid < 5 || tid >= v.textVocabSize) continue;
            workLogits[tid] = workLogits[tid] > 0 ? workLogits[tid] / repPen : workLogits[tid] * repPen;
          }
        }
        const plen = poemTokens.length;
        if (plen >= 2 && poemTokens[plen - 1] === poemTokens[plen - 2]) workLogits[poemTokens[plen - 1]] -= 6.5;
        if (plen >= 4 && poemTokens[plen - 1] === poemTokens[plen - 3] && poemTokens[plen - 2] === poemTokens[plen - 4]) {
          workLogits[poemTokens[plen - 2]] -= 6.5;
        }
      }

      const nextId = this._sampleFromLogits(workLogits, allowedText, textTemp, textTopK, textMinP, v.replyMusicId);
      if (nextId === v.replyMusicId) {
        transitioned = true;
        this._advance(v.replyMusicId);
        break;
      }
      if (nextId === v.eosId) break;
      poemTokens.push(nextId);
      this._advance(nextId);
    }

    if (!transitioned && !rawMode) this._advance(v.replyMusicId);
    const poem = v.decodeText(poemTokens).trim();
    if (onPhase) onPhase("music");
    await new Promise((r) => setTimeout(r, 0));

    const music = (transitioned || !rawMode)
      ? await this._generateMusicFromCacheAsync({ temperature: musicTemp, minP: musicMinP, topK: musicTopK, maxNewTokens: maxMusicTokens, rawMode, shouldCancel: o.shouldCancel })
      : { meter: "4/4", stepsPerBar: 16, bpm: 84, bars: 0, firstRem: null, totalSec: 0, barStartSecs: [], notes: [], tokens: [] };

    this.resetCache();
    return {
      poem,
      music,
      poemTokens,
      musicTokens: music.tokens,
      state: stateId !== null ? String(state).toLowerCase() : "warm",
      rawTransitionOk: transitioned,
    };
  }
}
