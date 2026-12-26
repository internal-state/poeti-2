"""
Unified Multimodal Vocabulary (1,144 tokens) for Poeti 2 (Poetry + Classical Piano).

Token layout:
  0..1023   : Poeti byte-level BPE text vocabulary
                0 = <|bos|>, 1 = <|eos|>, 2 = <|pad|>,
                3 = <|reply_text|>, 4 = <|user_text|>,
                5..1023 = 1,019 byte-level BPE tokens
  1024..1031: Multimodal & vitality state tokens
                1024 = <|user_music|>, 1025 = <|reply_music|>,
                1026 = <|state_warm|>, 1027 = <|state_quiet|>, 1028 = <|state_fading|>
  1032..1138: Classical piano REMI-lite tokens
                1032 = <BAR>, 1033 = <3/4>, 1034 = <4/4>,
                1035..1039 = BPM_[60,72,84,98,114],
                1040..1043 = VEL_[PP,P,MP,MF],
                1044..1059 = POS_0..POS_15,
                1060..1069 = DUR_[1,2,3,4,6,8,12,16,24,32],
                1070..1130 = NOTE_36..NOTE_96 (C2..C7),
                1131..1138 = <REM_1>..<REM_8> (native bar countdown)
  1139..1143: Reserved alignment padding (vocab_size = 1,144)
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

BOS_ID = 0
EOS_ID = 1
PAD_ID = 2
REPLY_TEXT_ID = 3
USER_TEXT_ID = 4
TEXT_VOCAB_SIZE = 1024

USER_MUSIC_ID = 1024
REPLY_MUSIC_ID = 1025
STATE_WARM_ID = 1026
STATE_QUIET_ID = 1027
STATE_FADING_ID = 1028
STATE_IDS = (STATE_WARM_ID, STATE_QUIET_ID, STATE_FADING_ID)

MUSIC_SHIFT = 1027
BAR_ID = 1032
METER_3_4_ID = 1033
METER_4_4_ID = 1034

BPM_VALUES = [60, 72, 84, 98, 114]
BPM_START = 1035

VEL_VALUES = [42, 60, 78, 96]
VEL_NAMES = ["VEL_PP", "VEL_P", "VEL_MP", "VEL_MF"]
VEL_START = 1040

POS_COUNT = 16
POS_START = 1044

DUR_VALUES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
DUR_START = 1060

PITCH_MIN = 36
PITCH_MAX = 96
PITCH_COUNT = PITCH_MAX - PITCH_MIN + 1
PITCH_START = 1070

REM_MAX = 8
REM_START = 1131
MUSIC_END = REM_START + REM_MAX  # 1139

VOCAB_SIZE = 1144

_BPE_PAT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


def state_to_id(state: str | None) -> int | None:
    if state is None:
        return None
    s = str(state).strip().lower()
    if s == "warm":
        return STATE_WARM_ID
    if s == "quiet":
        return STATE_QUIET_ID
    if s == "fading":
        return STATE_FADING_ID
    if s in ("", "none", "default"):
        return None
    raise ValueError(f"Unknown state {state!r}; expected 'warm', 'quiet', 'fading', or None")


def rem_to_id(bars_remaining: int) -> int:
    r = max(1, min(REM_MAX, int(bars_remaining)))
    return REM_START + (r - 1)


def id_to_rem(tid: int) -> int | None:
    if REM_START <= tid < REM_START + REM_MAX:
        return (tid - REM_START) + 1
    return None


def is_text_token(tid: int) -> bool:
    return 5 <= tid < TEXT_VOCAB_SIZE


def is_music_token(tid: int) -> bool:
    return BAR_ID <= tid < MUSIC_END


def nearest_bpm_id(bpm: float) -> int:
    idx = min(range(len(BPM_VALUES)), key=lambda i: abs(BPM_VALUES[i] - bpm))
    return BPM_START + idx


def nearest_dur_id(ticks_16th: float) -> int:
    idx = min(range(len(DUR_VALUES)), key=lambda i: abs(DUR_VALUES[i] - ticks_16th))
    return DUR_START + idx


def pitch_to_id(midi_pitch: int) -> int:
    p = max(PITCH_MIN, min(PITCH_MAX, int(midi_pitch)))
    return PITCH_START + (p - PITCH_MIN)


def encode_user_notes(recorded_notes: list[dict]) -> list[int]:
    """Encode a list of {'pitch': midi, 'time_ms': ms, 'dur_ms': ms} notes into unified music prompt tokens."""
    if not recorded_notes:
        return []
    clean = []
    for n in recorded_notes:
        if not isinstance(n, dict):
            continue
        p = n.get("pitch")
        t = n.get("time_ms", n.get("timeMs"))
        d = n.get("dur_ms", n.get("durMs", 420))
        if p is None or t is None:
            continue
        try:
            pf, tf, df = float(p), float(t), float(d)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(pf) and math.isfinite(tf)):
            continue
        clean.append({
            "pitch": max(PITCH_MIN, min(PITCH_MAX, round(pf))),
            "time_ms": tf,
            "dur_ms": max(120.0, min(4000.0, df if math.isfinite(df) else 420.0)),
        })
    if not clean:
        return []
    clean.sort(key=lambda x: (x["time_ms"], x["pitch"]))
    trimmed = clean[-24:]
    t0 = trimmed[0]["time_ms"]

    chosen_bpm = 84
    iois = [
        trimmed[i]["time_ms"] - trimmed[i - 1]["time_ms"]
        for i in range(1, len(trimmed))
        if 65 <= trimmed[i]["time_ms"] - trimmed[i - 1]["time_ms"] <= 2400
    ]
    if iois:
        iois.sort()
        med = iois[len(iois) // 2]
        if med >= 850:
            chosen_bpm = 60
        elif med >= 620:
            chosen_bpm = 72
        elif med >= 420:
            chosen_bpm = 84
        elif med >= 270:
            chosen_bpm = 98
        else:
            chosen_bpm = 114
    else:
        avg_dur = sum(x["dur_ms"] for x in trimmed) / len(trimmed)
        chosen_bpm = 60 if avg_dur >= 700 else (72 if avg_dur >= 380 else 84)

    spb = 16
    step_ms = 60000.0 / (chosen_bpm * 4.0)
    max_steps = spb - 1 if len(trimmed) <= 6 else spb * 2 - 1
    span_ms = trimmed[-1]["time_ms"] - t0
    if span_ms > 0 and span_ms / step_ms > max_steps - 2:
        step_ms = span_ms / max(1, max_steps - 2)

    norm = []
    for i, n in enumerate(trimmed):
        st = min(max_steps, max(0, round((n["time_ms"] - t0) / step_ms)))
        next_gap = min(1200.0, trimmed[i + 1]["time_ms"] - n["time_ms"]) if i + 1 < len(trimmed) else min(900.0, step_ms * 4.0)
        eff_dur = max(n["dur_ms"], next_gap * 0.72)
        dur = max(2, min(16, round(eff_dur / step_ms)))
        norm.append((st, n["pitch"], dur))
    norm.sort(key=lambda x: (x[0], x[1]))

    dedup = []
    for st, pitch, dur in norm:
        if dedup and dedup[-1][0] == st and dedup[-1][1] == pitch:
            if st < max_steps:
                st += 1
            else:
                if dur > dedup[-1][2]:
                    dedup[-1] = (st, pitch, dur)
                continue
        dedup.append((st, pitch, dur))

    by_bar: dict[int, list[tuple[int, int, int]]] = {}
    for st, pitch, dur in dedup:
        by_bar.setdefault(st // spb, []).append((st % spb, pitch, dur))

    tokens = [nearest_bpm_id(chosen_bpm)]
    max_bar = max(by_bar.keys())
    for b in range(max_bar + 1):
        bar_notes = by_bar.get(b)
        if not bar_notes:
            if len(tokens) > 1 and tokens[-1] != BAR_ID:
                tokens.append(BAR_ID)
            continue
        tokens.append(BAR_ID)
        cur_pos = -1
        for pos, pitch, dur in sorted(bar_notes):
            if pos != cur_pos:
                tokens.append(POS_START + pos)
                cur_pos = pos
            tokens.append(pitch_to_id(pitch))
            tokens.append(nearest_dur_id(dur))
            if len(tokens) >= 83:
                break
        if len(tokens) >= 83:
            break
    return tokens


def decode_music_tokens(token_ids: list[int]) -> dict:
    """Decode unified music tokens (from <METER>/<BPM>/<REM_k>.. to <EOS>) into note dicts."""
    meter = "4/4"
    spb = 16
    bpm = 84
    bar_idx = -1
    cur_pos = 0
    cur_vel = 68
    notes = []
    first_rem = None

    i = 0
    n = len(token_ids)
    while i < n:
        tid = int(token_ids[i])
        if tid == EOS_ID:
            break
        elif tid == METER_3_4_ID:
            meter = "3/4"
            spb = 12
        elif tid == METER_4_4_ID:
            meter = "4/4"
            spb = 16
        elif BPM_START <= tid < BPM_START + len(BPM_VALUES):
            bpm = BPM_VALUES[tid - BPM_START]
        elif tid == BAR_ID or (REM_START <= tid < REM_START + REM_MAX):
            if first_rem is None and REM_START <= tid < REM_START + REM_MAX:
                first_rem = id_to_rem(tid)
            bar_idx += 1
            cur_pos = 0
        elif POS_START <= tid < POS_START + POS_COUNT:
            if bar_idx < 0:
                bar_idx = 0
            cur_pos = min(tid - POS_START, spb - 1)
        elif VEL_START <= tid < VEL_START + len(VEL_VALUES):
            cur_vel = VEL_VALUES[tid - VEL_START]
        elif PITCH_START <= tid < PITCH_START + PITCH_COUNT:
            if bar_idx < 0:
                bar_idx = 0
            pitch = PITCH_MIN + (tid - PITCH_START)
            dur_steps = 4
            if i + 1 < n and DUR_START <= int(token_ids[i + 1]) < DUR_START + len(DUR_VALUES):
                dur_steps = DUR_VALUES[int(token_ids[i + 1]) - DUR_START]
                i += 1
            step = bar_idx * spb + cur_pos
            notes.append({
                "step": step,
                "dur_steps": dur_steps,
                "pitch": pitch,
                "velocity": cur_vel,
                "voice": "rh" if pitch >= 60 else "lh",
            })
        i += 1

    step_sec = 60.0 / (bpm * 4.0)
    total_sec = 0.0
    for nd in notes:
        nd["time_sec"] = round(nd["step"] * step_sec, 4)
        nd["dur_sec"] = round(nd["dur_steps"] * step_sec, 4)
        total_sec = max(total_sec, nd["time_sec"] + nd["dur_sec"])

    return {
        "meter": meter,
        "steps_per_bar": spb,
        "bpm": bpm,
        "bars": max(0, bar_idx + 1),
        "first_rem": first_rem,
        "total_sec": round(total_sec, 3),
        "notes": notes,
    }


def build_midi_bytes(piece: dict) -> bytes:
    """Export a decoded music piece to a standard Type-1 single-track MIDI file (accepts snake_case & camelCase note keys)."""
    safe = piece if isinstance(piece, dict) else {}
    tpb = 480
    step_ticks = tpb // 4

    def _safe_int(val, fallback: int, lo: int, hi: int) -> int:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return fallback
        if not math.isfinite(f):
            return fallback
        return max(lo, min(hi, round(f)))

    bpm = _safe_int(safe.get("bpm", 84), 84, 40, 200)
    tempo_us = round(60_000_000 / bpm)

    raw_notes = safe.get("notes")
    note_iter = raw_notes[:2048] if isinstance(raw_notes, list) else []
    events = []
    for nd in note_iter:
        if not isinstance(nd, dict):
            continue
        step = _safe_int(nd.get("step", 0), 0, 0, 4096)
        raw_dur = nd.get("dur_steps") if "dur_steps" in nd else nd.get("durSteps", 4)
        dur_steps = _safe_int(raw_dur, 4, 1, 64)
        pitch = _safe_int(nd.get("pitch", 60), 60, 0, 127)
        vel = _safe_int(nd.get("velocity", 68), 68, 1, 127)
        st = step * step_ticks
        en = st + max(30, dur_steps * step_ticks)
        events.append((st, 1, bytes([0x90, pitch, vel])))
        events.append((en, 0, bytes([0x80, pitch, 0])))
    events.sort(key=lambda e: (e[0], e[1]))

    track = bytearray()

    def push_vlq(val: int) -> None:
        v = max(0, min(0x0FFFFFFF, int(val)))
        buf = [v & 0x7F]
        v >>= 7
        while v > 0:
            buf.insert(0, (v & 0x7F) | 0x80)
            v >>= 7
        track.extend(buf)

    push_vlq(0)
    track.extend([0xFF, 0x51, 0x03, (tempo_us >> 16) & 0xFF, (tempo_us >> 8) & 0xFF, tempo_us & 0xFF])
    num = 3 if safe.get("meter") == "3/4" else 4
    push_vlq(0)
    track.extend([0xFF, 0x58, 0x04, num, 2, 24, 8])
    push_vlq(0)
    track.extend([0xC0, 0])

    cur_tick = 0
    for tick, _, msg in events:
        push_vlq(max(0, tick - cur_tick))
        cur_tick = tick
        track.extend(msg)

    push_vlq(step_ticks * 4)
    track.extend([0xFF, 0x2F, 0x00])

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpb)
    trk_hdr = b"MTrk" + struct.pack(">I", len(track))
    return header + trk_hdr + bytes(track)


class Poeti2Tokenizer:
    """Loads Poeti 2's shipped unified `poeti_2_vocab.json` (1,144 tokens) with zero external deps."""

    def __init__(self, vocab_json: dict):
        vsize = int(vocab_json.get("vocab_size", 0))
        tsize = int(vocab_json.get("text_vocab_size", TEXT_VOCAB_SIZE))
        if vsize not in (VOCAB_SIZE, TEXT_VOCAB_SIZE):
            raise ValueError(f"Unsupported vocab_size={vsize}; expected {VOCAB_SIZE}")
        if tsize != TEXT_VOCAB_SIZE:
            raise ValueError(f"Unsupported text_vocab_size={tsize}; expected {TEXT_VOCAB_SIZE}")

        id_to_bytes_raw = vocab_json.get("id_to_bytes")
        merges_raw = vocab_json.get("merges")
        vocab_map = vocab_json.get("vocab")
        if not isinstance(id_to_bytes_raw, list) or len(id_to_bytes_raw) < tsize:
            raise ValueError("Invalid vocab JSON: id_to_bytes missing or shorter than text_vocab_size")
        if not isinstance(merges_raw, list) or not isinstance(vocab_map, dict):
            raise ValueError("Invalid vocab JSON: merges or vocab missing")

        self.vocab_size = vsize
        self.text_vocab_size = tsize
        self.vocab: dict[str, int] = dict(vocab_map)
        for k, v in self.vocab.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v >= tsize:
                raise ValueError(f"Invalid vocab JSON: token {k!r} has out-of-range id {v!r}")
        self.merges: list[list[str]] = merges_raw
        self.id_to_bytes: list[bytes] = [bytes(arr) for arr in id_to_bytes_raw]
        self.ranks: dict[tuple[str, str], int] = {(a, b): i for i, (a, b) in enumerate(self.merges)}

        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self._bpe_cache: dict[str, list[int]] = {}

    @classmethod
    def from_json(cls, path: str | Path) -> "Poeti2Tokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def encode_text(self, text: str) -> list[int]:
        if text is None:
            return []
        text = str(text)
        if not text:
            return []
        ids: list[int] = []
        for ch in _BPE_PAT.findall(text):
            cached = self._bpe_cache.get(ch)
            if cached is not None:
                ids.extend(cached)
                continue
            word = [self.b2u[b] for b in ch.encode("utf-8", errors="replace")]
            while len(word) > 1:
                best_rank = 10**9
                best_pair = None
                for i in range(len(word) - 1):
                    r = self.ranks.get((word[i], word[i + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = (word[i], word[i + 1])
                if best_pair is None:
                    break
                a, b = best_pair
                merged = a + b
                nxt = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        nxt.append(merged)
                        i += 2
                    else:
                        nxt.append(word[i])
                        i += 1
                word = nxt
            ch_ids = [self.vocab[t] for t in word if t in self.vocab]
            if len(self._bpe_cache) < 20000:
                self._bpe_cache[ch] = ch_ids
            ids.extend(ch_ids)
        return ids

    def decode_text(self, ids: list[int]) -> str:
        buf = bytearray()
        for tid in ids:
            t = int(tid)
            if 5 <= t < self.text_vocab_size:
                buf.extend(self.id_to_bytes[t])
        return buf.decode("utf-8", errors="replace")


# Backwards-compatible alias
UnifiedTokenizer = Poeti2Tokenizer

if __name__ == "__main__":
    default_vocab = Path(__file__).resolve().parent.parent / "checkpoints" / "poeti_2_vocab.json"
    tok = Poeti2Tokenizer.from_json(default_vocab)
    sample = "Hello, like morning mist\nsoftly spoken across the sky."
    ids = tok.encode_text(sample)
    assert tok.decode_text(ids) == sample
    print(f"Poeti2Tokenizer OK! vocab_size={tok.vocab_size}, encoded_len={len(ids)}")
