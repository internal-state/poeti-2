#!/usr/bin/env python3
"""
talk.py - Sit quietly with Poeti 2 in your terminal (5.13M Poetry + Classical Piano).
Zero external Python dependencies (compiles src/poeti2_infer.c on first run).

Usage:
  python3 talk.py                                 # interactive mode (Enter = miniature, text = poem + piano)
  python3 talk.py "It is raining tonight"         # one-shot poem + piano summary
  python3 talk.py "Hello" --midi-out hello.mid    # save classical piano accompaniment to MIDI
  python3 talk.py --miniature --state fading --midi-out lullaby.mid
  python3 talk.py "Hello" --raw                   # raw zero-mask verification
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import vocab as pv  # noqa: E402

CKPT_DIR = (ROOT / "checkpoints") if (ROOT / "checkpoints" / "poeti_2_f16.bin").exists() else ROOT
SRC_C = ROOT / "src" / "poeti2_infer.c"


def _lib_ext() -> str:
    return ".dylib" if sys.platform == "darwin" else ".so"


def _compile_lib(out_path: Path) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError(
            "No C compiler (cc/gcc/clang) found. Install cc/gcc/clang or serve the browser UI:\n"
            "  python3 -m http.server 8080 --directory web"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-dynamiclib", "-fPIC"] if sys.platform == "darwin" else ["-O3", "-shared", "-fPIC"]
    subprocess.run([cc, *flags, str(SRC_C), "-lm", "-o", str(out_path)], check=True)
    return out_path


def ensure_lib() -> ctypes.CDLL:
    arch_tag = f"{sys.platform}-{platform.machine()}"
    uid = getattr(os, "getuid", lambda: "user")()
    default_lib = ROOT / "src" / f"libpoeti2_{arch_tag}{_lib_ext()}"
    cache_lib = Path(tempfile.gettempdir()) / f"libpoeti2_{arch_tag}_{uid}{_lib_ext()}"

    lib = None
    for candidate in (default_lib, cache_lib):
        if candidate.exists() and candidate.stat().st_mtime >= SRC_C.stat().st_mtime:
            try:
                lib = ctypes.CDLL(str(candidate))
                break
            except OSError:
                continue

    if lib is None:
        try:
            lib_path = _compile_lib(default_lib) if os.access(default_lib.parent, os.W_OK) else _compile_lib(cache_lib)
        except (OSError, PermissionError, subprocess.CalledProcessError):
            lib_path = _compile_lib(cache_lib)
        lib = ctypes.CDLL(str(lib_path))

    lib.poeti2_load.argtypes = [ctypes.c_char_p]
    lib.poeti2_load.restype = ctypes.c_void_p
    lib.poeti2_free.argtypes = [ctypes.c_void_p]
    lib.poeti2_free.restype = None
    lib.poeti2_forward.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.poeti2_forward.restype = ctypes.POINTER(ctypes.c_float)
    lib.poeti2_vocab_size.argtypes = [ctypes.c_void_p]
    lib.poeti2_vocab_size.restype = ctypes.c_uint32
    lib.poeti2_max_seq_len.argtypes = [ctypes.c_void_p]
    lib.poeti2_max_seq_len.restype = ctypes.c_uint32
    return lib


class Poeti2Engine:
    def __init__(self, weights_path: Path, vocab_path: Path):
        self.lib = ensure_lib()
        self.tok = pv.Poeti2Tokenizer.from_json(vocab_path)
        self.ctx = self.lib.poeti2_load(str(weights_path).encode("utf-8"))
        if not self.ctx:
            raise RuntimeError(f"Failed to load weights from {weights_path}")
        self.vocab_size = int(self.lib.poeti2_vocab_size(self.ctx))
        self.max_seq_len = int(self.lib.poeti2_max_seq_len(self.ctx))
        self.pos = 0
        self.last_logits: list[float] = []

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.poeti2_free(self.ctx)
            self.ctx = None

    def _prefill(self, tokens: list[int]):
        self.pos = 0
        for tid in tokens:
            if self.pos >= self.max_seq_len:
                break
            ptr = self.lib.poeti2_forward(self.ctx, tid, self.pos)
            if not ptr:
                raise RuntimeError(f"Inference error: token id {tid} out of range for vocab_size={self.vocab_size}")
            self.last_logits = [ptr[i] for i in range(self.vocab_size)]
            self.pos += 1

    def _advance(self, tid: int):
        if self.pos >= self.max_seq_len:
            return
        ptr = self.lib.poeti2_forward(self.ctx, tid, self.pos)
        if not ptr:
            raise RuntimeError(f"Inference error: token id {tid} out of range for vocab_size={self.vocab_size}")
        self.last_logits = [ptr[i] for i in range(self.vocab_size)]
        self.pos += 1

    def _sample(self, logits: list[float], allowed: set[int] | None, temperature: float, top_k: int, min_p: float, protect_id: int = -1) -> int:
        inv_t = 1.0 / max(1e-4, temperature)
        cands = [(logits[i] * inv_t, i) for i in range(self.vocab_size) if (allowed is None or i in allowed)]
        if not cands:
            return pv.EOS_ID
        cands.sort(key=lambda x: x[0], reverse=True)
        if top_k > 0:
            cands = cands[:top_k]
        max_l = cands[0][0]
        exps = [(math.exp(v - max_l), idx) for v, idx in cands]
        s = sum(e for e, _ in exps) or 1.0
        probs = [(e / s, idx) for e, idx in exps]
        thresh = probs[0][0] * min_p
        kept = [(p, idx) for p, idx in probs if p >= thresh or (protect_id >= 0 and idx == protect_id)] or [probs[0]]
        tot = sum(p for p, _ in kept)
        r = random.random() * tot
        for p, idx in kept:
            r -= p
            if r <= 0:
                return idx
        return kept[-1][1]

    def _generate_music(self, temperature: float = 0.78, min_p: float = 0.04, top_k: int = 32, max_new: int = 300, raw_mode: bool = False) -> dict:
        reply: list[int] = []
        state = "EXPECT_METER"
        spb, rem_cur, cur_pos, notes_at_pos, last_pitch = 16, 0, -1, 0, -1
        for _ in range(max_new):
            if self.pos >= self.max_seq_len:
                break
            if raw_mode:
                allowed = None
            elif state == "EXPECT_METER":
                allowed = {pv.METER_3_4_ID, pv.METER_4_4_ID}
            elif state == "EXPECT_BPM":
                allowed = set(range(pv.BPM_START, pv.BPM_START + len(pv.BPM_VALUES)))
            elif state == "EXPECT_FIRST_BAR":
                allowed = set(range(pv.REM_START, pv.REM_START + pv.REM_MAX))
            elif state == "AFTER_BAR":
                allowed = set(range(pv.POS_START, pv.POS_START + spb))
            elif state == "AFTER_POS":
                allowed = set(range(pv.VEL_START, pv.VEL_START + len(pv.VEL_VALUES))) | set(range(pv.PITCH_START, pv.PITCH_START + pv.PITCH_COUNT))
            elif state == "AFTER_VEL":
                lo = pv.PITCH_START if last_pitch < 0 else last_pitch + 1
                allowed = set(range(lo, pv.PITCH_START + pv.PITCH_COUNT)) if lo < pv.PITCH_START + pv.PITCH_COUNT else {pv.rem_to_id(rem_cur - 1) if rem_cur > 1 else pv.EOS_ID}
            elif state == "AFTER_NOTE":
                allowed = set(range(pv.DUR_START, pv.DUR_START + len(pv.DUR_VALUES)))
            else:
                allowed = set(range(pv.POS_START + cur_pos + 1, pv.POS_START + spb))
                if notes_at_pos < 6 and last_pitch + 1 < pv.PITCH_START + pv.PITCH_COUNT:
                    allowed |= set(range(last_pitch + 1, pv.PITCH_START + pv.PITCH_COUNT))
                    allowed |= set(range(pv.VEL_START, pv.VEL_START + len(pv.VEL_VALUES)))
                allowed.add(pv.rem_to_id(rem_cur - 1) if rem_cur > 1 else pv.EOS_ID)

            nxt = self._sample(self.last_logits, allowed, temperature, top_k, min_p, protect_id=pv.EOS_ID if (raw_mode or rem_cur == 1) else -1)
            reply.append(nxt)
            if nxt == pv.EOS_ID:
                break
            self._advance(nxt)
            if not raw_mode:
                if state == "EXPECT_METER":
                    spb = 12 if nxt == pv.METER_3_4_ID else 16
                    state = "EXPECT_BPM"
                elif state == "EXPECT_BPM":
                    state = "EXPECT_FIRST_BAR"
                elif nxt == pv.BAR_ID or pv.id_to_rem(nxt) is not None:
                    r = pv.id_to_rem(nxt)
                    if r is not None:
                        rem_cur = r
                    cur_pos, notes_at_pos, last_pitch = -1, 0, -1
                    state = "AFTER_BAR"
                elif pv.POS_START <= nxt < pv.POS_START + pv.POS_COUNT:
                    cur_pos, notes_at_pos, last_pitch = nxt - pv.POS_START, 0, -1
                    state = "AFTER_POS"
                elif pv.VEL_START <= nxt < pv.VEL_START + len(pv.VEL_VALUES):
                    state = "AFTER_VEL"
                elif pv.PITCH_START <= nxt < pv.PITCH_START + pv.PITCH_COUNT:
                    notes_at_pos += 1
                    last_pitch = nxt
                    state = "AFTER_NOTE"
                elif pv.DUR_START <= nxt < pv.DUR_START + len(pv.DUR_VALUES):
                    state = "AFTER_DUR"

        piece = pv.decode_music_tokens(reply)
        piece["tokens"] = reply
        return piece

    def respond_to_text(self, text: str, state: str | None = "warm", raw_mode: bool = False) -> dict:
        sid = pv.state_to_id(state)
        u_ids = self.tok.encode_text(text.strip())[:64]
        if not u_ids:
            return {"poem": "", "music": self.compose_miniature(state=state, raw_mode=raw_mode), "raw_transition_ok": True}
        prompt = [pv.BOS_ID] + ([sid] if sid is not None else []) + [pv.USER_TEXT_ID] + u_ids + [pv.REPLY_TEXT_ID]
        self._prefill(prompt)

        allowed = None if raw_mode else (set(range(5, pv.TEXT_VOCAB_SIZE)) | {pv.REPLY_MUSIC_ID})
        poem_toks: list[int] = []
        transitioned = False
        for _ in range(140):
            if self.pos >= self.max_seq_len - 20:
                break
            logits = list(self.last_logits)
            if not raw_mode:
                if poem_toks and self.tok.decode_text(poem_toks[-2:]).strip().lower().endswith("co"):
                    ck = self.tok.vocab.get("ck")
                    if ck is not None:
                        logits[ck] = -1e30
                for tid in set(poem_toks[-48:]):
                    if 5 <= tid < pv.TEXT_VOCAB_SIZE:
                        logits[tid] = logits[tid] / 1.16 if logits[tid] > 0 else logits[tid] * 1.16
                # Prevent 3x repeating token loops (e.g. non-Latin unseen byte inputs)
                if len(poem_toks) >= 2 and poem_toks[-1] == poem_toks[-2]:
                    logits[poem_toks[-1]] -= 6.0

            nxt = self._sample(logits, allowed, 0.48, 28, 0.14, protect_id=pv.REPLY_MUSIC_ID)
            if nxt == pv.REPLY_MUSIC_ID:
                transitioned = True
                self._advance(nxt)
                break
            if nxt == pv.EOS_ID:
                break
            poem_toks.append(nxt)
            self._advance(nxt)

        if not transitioned and not raw_mode:
            self._advance(pv.REPLY_MUSIC_ID)

        music = self._generate_music(raw_mode=raw_mode) if (transitioned or not raw_mode) else {"bpm": 84, "meter": "4/4", "bars": 0, "notes": [], "total_sec": 0.0}
        return {"poem": self.tok.decode_text(poem_toks).strip(), "music": music, "raw_transition_ok": transitioned}

    def compose_miniature(self, state: str | None = "warm", raw_mode: bool = False) -> dict:
        sid = pv.state_to_id(state)
        prompt = [pv.BOS_ID] + ([sid] if sid is not None else []) + [pv.REPLY_MUSIC_ID]
        self._prefill(prompt)
        return self._generate_music(temperature=0.80, raw_mode=raw_mode)


def main():
    parser = argparse.ArgumentParser(description="Sit quietly with Poeti 2 (5.13M Poetry + Classical Piano).")
    parser.add_argument("prompt", nargs="*", help="Optional text prompt (omit for interactive mode).")
    parser.add_argument("--state", default="warm", choices=["warm", "quiet", "fading", "none"], help="Vitality state token (default: warm).")
    parser.add_argument("--miniature", action="store_true", help="Compose a pure 4-bar classical piano miniature.")
    parser.add_argument("--midi-out", type=Path, default=None, help="Save generated piano accompaniment as a .mid file.")
    parser.add_argument("--raw", action="store_true", help="Decode with zero grammar masks (verify native open-weight behavior).")
    args = parser.parse_args()

    state = None if args.state == "none" else args.state
    eng = Poeti2Engine(CKPT_DIR / "poeti_2_f16.bin", CKPT_DIR / "poeti_2_vocab.json")
    signal.signal(signal.SIGINT, lambda *_: (eng.close(), print("\n"), sys.exit(0)))

    def _write_midi(path: Path, piece: dict):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pv.build_midi_bytes(piece))
            print(f"Saved MIDI -> {path}")
        except OSError as exc:
            print(f"Error: could not write MIDI to {path}: {exc}", file=sys.stderr)
            sys.exit(1)

    try:
        if args.miniature:
            m = eng.compose_miniature(state=state, raw_mode=args.raw)
            print(f"♪ Miniature ({args.state}): {m['bpm']} BPM | {m['meter']} | {m['bars']} bars | {len(m['notes'])} notes ({m['total_sec']}s)")
            if args.midi_out:
                _write_midi(args.midi_out, m)
            return

        if args.prompt:
            res = eng.respond_to_text(" ".join(args.prompt), state=state, raw_mode=args.raw)
            print(res["poem"])
            m = res["music"]
            print(f"\n♪ {m['bpm']} BPM | {m['meter']} | {m['bars']} bars | {len(m['notes'])} notes ({m['total_sec']}s)")
            if args.midi_out:
                _write_midi(args.midi_out, m)
            return

        print("Poeti 2 (5.13M Poetry + Classical Piano, 100% local CPU)")
        print("Type a line to hear a poem + piano, or press Enter for a miniature. Ctrl+C to leave.\n")
        while True:
            try:
                line = input("  > ").strip()
            except EOFError:
                break
            if not line:
                m = eng.compose_miniature(state=state, raw_mode=args.raw)
                print(f"\n  ♪ {m['bpm']} BPM | {m['meter']} | {m['bars']} bars | {len(m['notes'])} notes ({m['total_sec']}s)\n")
            else:
                res = eng.respond_to_text(line, state=state, raw_mode=args.raw)
                print()
                for pl in res["poem"].splitlines():
                    print("  " + pl)
                m = res["music"]
                print(f"  ♪ {m['bpm']} BPM | {m['meter']} | {m['bars']} bars | {len(m['notes'])} notes ({m['total_sec']}s)\n")
    finally:
        eng.close()


if __name__ == "__main__":
    main()
