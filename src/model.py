"""
Poeti 2 — 5,134,304-parameter Unified Multimodal Poetry & Classical Piano Transformer.

Architecture:
  - vocab_size = 1,144 (1,024 Poeti BPE text + 8 multimodal/vitality + 107 classical piano + 5 pad)
  - n_layer = 8, n_head = 8, d_model = 224, d_ff = 608, max_seq_len = 512 (head_dim = 28)
  - Tied embeddings, RoPE, Pre-norm RMSNorm, SwiGLU, zero bias terms

Includes:
  - `load_fp16_binary(path)`  -> loads `poeti_2_f16.bin` (COMP v1 q16) directly into PyTorch
  - `load_safetensors(path, config_path)` -> loads `poeti_2.safetensors`
  - `export_fp16_binary(model, out_path)` -> exports compact 10.27 MB FP16 binary
  - `generate_text_reply()`, `generate_music_reply()`, `generate_miniature()`
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import vocab as pv
except ImportError:
    import vocab as pv  # type: ignore


@dataclass
class Poeti2Config:
    vocab_size: int = 1144
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 224
    d_ff: int = 608
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    reply_text_token_id: int = 3
    user_text_token_id: int = 4
    user_music_token_id: int = 1024
    reply_music_token_id: int = 1025
    model_type: str = "poeti2"
    architectures: list[str] = field(default_factory=lambda: ["Poeti2LM"])
    torch_dtype: str = "float16"

    def __post_init__(self):
        if self.vocab_size < 1 or self.n_layer < 1 or self.n_head < 1 or self.d_model < 2 or self.d_ff < 1 or self.max_seq_len < 1:
            raise ValueError("Invalid Poeti2Config dimensions")
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError(f"head_dim ({self.d_model // self.n_head}) must be even for RoPE")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta ({self.rope_theta}) must be positive and finite")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Poeti2Config":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_json(cls, path: str | Path) -> "Poeti2Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Poeti2Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.wo(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Poeti2Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Poeti2Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class Poeti2LM(nn.Module):
    def __init__(self, cfg: Poeti2Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)

        cos, sin = precompute_rope(cfg.d_model // cfg.n_head, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        res_scale = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=res_scale)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=res_scale)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        return_hidden_layer: int | None = None,
    ):
        x = self.emb_drop(self.tok_emb(idx))
        mid_h = None
        for li, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin)
            if return_hidden_layer is not None and (li + 1) == return_hidden_layer:
                mid_h = x
        x = self.norm_f(x)
        logits = F.linear(x, self.tok_emb.weight)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
        if return_hidden_layer is not None:
            return logits, loss, mid_h
        return logits, loss

    @torch.no_grad()
    def _sample_next(
        self,
        logits_1d: torch.Tensor,
        allowed: list[int] | None,
        temperature: float,
        top_k: int,
        min_p: float,
        protect_id: int = -1,
    ) -> int:
        temp = max(1e-4, float(temperature))
        scores = logits_1d.float().clone()
        if allowed is not None:
            mask = torch.full_like(scores, -1e30)
            mask[allowed] = scores[allowed]
            scores = mask
        scores = scores / temp
        k = min(top_k, scores.numel()) if top_k > 0 else scores.numel()
        top_vals, top_idx = torch.topk(scores, k)
        probs = F.softmax(top_vals, dim=-1)
        p_max = probs[0]
        keep = probs >= (p_max * min_p)
        if protect_id >= 0:
            keep = keep | (top_idx == protect_id)
        keep[0] = True
        kept_probs = probs[keep]
        kept_idx = top_idx[keep]
        kept_probs = kept_probs / kept_probs.sum()
        choice = int(torch.multinomial(kept_probs, 1).item())
        return int(kept_idx[choice].item())

    @torch.no_grad()
    def _generate_music_tokens(
        self,
        seq: list[int],
        temperature: float = 0.78,
        min_p: float = 0.04,
        top_k: int = 32,
        max_new_tokens: int = 300,
        raw_mode: bool = False,
    ) -> list[int]:
        device = next(self.parameters()).device
        reply: list[int] = []
        state = "EXPECT_METER"
        spb = 16
        rem_cur = 0
        cur_pos = -1
        notes_at_pos = 0
        last_pitch = -1

        for _ in range(max_new_tokens):
            if len(seq) >= self.cfg.max_seq_len:
                break
            idx = torch.tensor([seq], dtype=torch.long, device=device)
            logits, _ = self(idx)
            last_logits = logits[0, -1]

            if raw_mode:
                allowed = None
            else:
                allowed = []
                if state == "EXPECT_METER":
                    allowed = [pv.METER_3_4_ID, pv.METER_4_4_ID]
                elif state == "EXPECT_BPM":
                    allowed = list(range(pv.BPM_START, pv.BPM_START + len(pv.BPM_VALUES)))
                elif state == "EXPECT_FIRST_BAR":
                    allowed = list(range(pv.REM_START, pv.REM_START + pv.REM_MAX))
                elif state == "AFTER_BAR":
                    allowed = list(range(pv.POS_START, pv.POS_START + spb))
                elif state == "AFTER_POS":
                    allowed = (
                        list(range(pv.VEL_START, pv.VEL_START + len(pv.VEL_VALUES)))
                        + list(range(pv.PITCH_START, pv.PITCH_START + pv.PITCH_COUNT))
                    )
                elif state == "AFTER_VEL":
                    lo = pv.PITCH_START if last_pitch < 0 else last_pitch + 1
                    if lo < pv.PITCH_START + pv.PITCH_COUNT:
                        allowed = list(range(lo, pv.PITCH_START + pv.PITCH_COUNT))
                    else:
                        allowed = [pv.rem_to_id(rem_cur - 1) if rem_cur > 1 else pv.EOS_ID]
                elif state == "AFTER_NOTE":
                    allowed = list(range(pv.DUR_START, pv.DUR_START + len(pv.DUR_VALUES)))
                elif state == "AFTER_DUR":
                    if notes_at_pos < 6 and last_pitch + 1 < pv.PITCH_START + pv.PITCH_COUNT:
                        allowed.extend(range(last_pitch + 1, pv.PITCH_START + pv.PITCH_COUNT))
                        allowed.extend(range(pv.VEL_START, pv.VEL_START + len(pv.VEL_VALUES)))
                    allowed.extend(range(pv.POS_START + cur_pos + 1, pv.POS_START + spb))
                    allowed.append(pv.rem_to_id(rem_cur - 1) if rem_cur > 1 else pv.EOS_ID)

            nxt = self._sample_next(
                last_logits,
                allowed,
                temperature,
                top_k,
                min_p,
                protect_id=pv.EOS_ID if (raw_mode or rem_cur == 1) else -1,
            )
            reply.append(nxt)
            seq.append(nxt)
            if nxt == pv.EOS_ID:
                break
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
                    cur_pos = nxt - pv.POS_START
                    notes_at_pos, last_pitch = 0, -1
                    state = "AFTER_POS"
                elif pv.VEL_START <= nxt < pv.VEL_START + len(pv.VEL_VALUES):
                    state = "AFTER_VEL"
                elif pv.PITCH_START <= nxt < pv.PITCH_START + pv.PITCH_COUNT:
                    notes_at_pos += 1
                    last_pitch = nxt
                    state = "AFTER_NOTE"
                elif pv.DUR_START <= nxt < pv.DUR_START + len(pv.DUR_VALUES):
                    state = "AFTER_DUR"
        return reply

    @torch.no_grad()
    def generate_text_reply(
        self,
        tok: pv.Poeti2Tokenizer,
        user_text: str,
        state: str | None = "warm",
        text_temp: float = 0.48,
        text_min_p: float = 0.14,
        text_top_k: int = 28,
        rep_pen: float = 1.16,
        music_temp: float = 0.78,
        raw_mode: bool = False,
    ) -> dict:
        self.eval()
        device = next(self.parameters()).device
        sid = pv.state_to_id(state)
        u_ids = tok.encode_text(str("" if user_text is None else user_text).strip())[:64]
        if not u_ids:
            return {"poem": "", "music": self.generate_miniature(state=state, temperature=music_temp, raw_mode=raw_mode)}

        seq = [pv.BOS_ID] + ([sid] if sid is not None else []) + [pv.USER_TEXT_ID] + u_ids + [pv.REPLY_TEXT_ID]
        allowed_text = None if raw_mode else (list(range(5, pv.TEXT_VOCAB_SIZE)) + [pv.REPLY_MUSIC_ID])
        poem_tokens: list[int] = []
        transitioned = False

        for _ in range(140):
            if len(seq) >= self.cfg.max_seq_len - 20:
                break
            idx = torch.tensor([seq], dtype=torch.long, device=device)
            logits, _ = self(idx)
            last_logits = logits[0, -1].float().clone()

            if not raw_mode:
                if poem_tokens and tok.decode_text(poem_tokens[-2:]).strip().lower().endswith("co"):
                    ck_id = tok.vocab.get("ck")
                    if ck_id is not None:
                        last_logits[ck_id] = -1e30
                if rep_pen != 1.0 and poem_tokens:
                    for tid in set(poem_tokens[-48:]):
                        if 5 <= tid < pv.TEXT_VOCAB_SIZE:
                            last_logits[tid] = last_logits[tid] / rep_pen if last_logits[tid] > 0 else last_logits[tid] * rep_pen
                # Match JS/C subword-loop guards on unusual/non-Latin inputs
                plen = len(poem_tokens)
                if plen >= 2 and poem_tokens[plen - 1] == poem_tokens[plen - 2]:
                    last_logits[poem_tokens[plen - 1]] -= 6.5
                if plen >= 4 and poem_tokens[plen - 1] == poem_tokens[plen - 3] and poem_tokens[plen - 2] == poem_tokens[plen - 4]:
                    last_logits[poem_tokens[plen - 2]] -= 6.5

            nxt = self._sample_next(last_logits, allowed_text, text_temp, text_top_k, text_min_p, protect_id=pv.REPLY_MUSIC_ID)
            if nxt == pv.REPLY_MUSIC_ID:
                transitioned = True
                seq.append(nxt)
                break
            if nxt == pv.EOS_ID:
                break
            poem_tokens.append(nxt)
            seq.append(nxt)

        if not transitioned and not raw_mode:
            seq.append(pv.REPLY_MUSIC_ID)

        music_tokens = (
            self._generate_music_tokens(seq, temperature=music_temp, raw_mode=raw_mode)
            if (transitioned or not raw_mode)
            else []
        )
        return {
            "poem": tok.decode_text(poem_tokens).strip(),
            "music": pv.decode_music_tokens(music_tokens),
            "poem_tokens": poem_tokens,
            "music_tokens": music_tokens,
            "raw_transition_ok": transitioned,
        }

    @torch.no_grad()
    def generate_music_reply(
        self,
        recorded_notes: list[dict],
        state: str | None = "warm",
        temperature: float = 0.78,
        raw_mode: bool = False,
    ) -> dict:
        self.eval()
        sid = pv.state_to_id(state)
        u_toks = pv.encode_user_notes(recorded_notes)
        seq = [pv.BOS_ID] + ([sid] if sid is not None else [])
        if u_toks:
            seq.extend([pv.USER_MUSIC_ID, *u_toks, pv.REPLY_MUSIC_ID])
        else:
            seq.append(pv.REPLY_MUSIC_ID)
        m_toks = self._generate_music_tokens(seq, temperature=temperature, raw_mode=raw_mode)
        piece = pv.decode_music_tokens(m_toks)
        piece["tokens"] = m_toks
        return piece

    @torch.no_grad()
    def generate_miniature(self, state: str | None = "warm", temperature: float = 0.80, raw_mode: bool = False) -> dict:
        return self.generate_music_reply([], state=state, temperature=temperature, raw_mode=raw_mode)


def export_fp16_binary(model: Poeti2LM, out_path: str | Path) -> int:
    """Export weights into compact FP16 binary (40-byte header 'COMP' v1 q16 + flat FP16 tensors)."""
    cfg = model.cfg
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIIIIIIIIf",
        b"COMP",
        1,
        16,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.d_model,
        cfg.d_ff,
        cfg.max_seq_len,
        float(cfg.rope_theta),
    )
    tensors = [model.tok_emb.weight.detach().cpu().to(torch.float16).contiguous()]
    for b in model.blocks:
        tensors.extend([
            b.norm1.weight.detach().cpu().to(torch.float16).contiguous(),
            b.attn.wq.weight.detach().cpu().to(torch.float16).contiguous(),
            b.attn.wk.weight.detach().cpu().to(torch.float16).contiguous(),
            b.attn.wv.weight.detach().cpu().to(torch.float16).contiguous(),
            b.attn.wo.weight.detach().cpu().to(torch.float16).contiguous(),
            b.norm2.weight.detach().cpu().to(torch.float16).contiguous(),
            b.mlp.w_gate.weight.detach().cpu().to(torch.float16).contiguous(),
            b.mlp.w_up.weight.detach().cpu().to(torch.float16).contiguous(),
            b.mlp.w_down.weight.detach().cpu().to(torch.float16).contiguous(),
        ])
    tensors.append(model.norm_f.weight.detach().cpu().to(torch.float16).contiguous())

    with out_path.open("wb") as f:
        f.write(header)
        for t in tensors:
            f.write(t.numpy().tobytes())
    return out_path.stat().st_size


def load_fp16_binary(bin_path: str | Path, device: str | torch.device = "cpu") -> Poeti2LM:
    """Load `poeti_2_f16.bin` (COMP v1 q16) directly into a PyTorch `Poeti2LM` instance."""
    raw = Path(bin_path).read_bytes()
    if len(raw) < 40:
        raise ValueError("Truncated Poeti 2 binary file (header < 40 bytes)")
    magic, ver, quant, V, L, H, D, F_dim, T, theta = struct.unpack("<4sIIIIIIIIf", raw[:40])
    if magic != b"COMP" or ver != 1 or quant != 16:
        raise ValueError(f"Unsupported Poeti 2 binary header: magic={magic!r}, v={ver}, q={quant}")
    cfg = Poeti2Config(vocab_size=V, n_layer=L, n_head=H, d_model=D, d_ff=F_dim, max_seq_len=T, rope_theta=float(theta))
    expected_elems = V * D + L * (2 * D + 4 * D * D + 3 * F_dim * D) + D
    if len(raw) != 40 + expected_elems * 2:
        raise ValueError(f"Unexpected binary size: expected {40 + expected_elems * 2}, got {len(raw)}")

    arr = np.frombuffer(raw, dtype=np.float16, offset=40).astype(np.float32)
    cur = 0

    def take(*shape: int) -> torch.Tensor:
        nonlocal cur
        n = 1
        for s in shape:
            n *= s
        t = torch.from_numpy(arr[cur : cur + n].copy()).view(*shape)
        cur += n
        return t

    model = Poeti2LM(cfg)
    sd = {"tok_emb.weight": take(V, D)}
    for l in range(L):
        sd[f"blocks.{l}.norm1.weight"] = take(D)
        sd[f"blocks.{l}.attn.wq.weight"] = take(D, D)
        sd[f"blocks.{l}.attn.wk.weight"] = take(D, D)
        sd[f"blocks.{l}.attn.wv.weight"] = take(D, D)
        sd[f"blocks.{l}.attn.wo.weight"] = take(D, D)
        sd[f"blocks.{l}.norm2.weight"] = take(D)
        sd[f"blocks.{l}.mlp.w_gate.weight"] = take(F_dim, D)
        sd[f"blocks.{l}.mlp.w_up.weight"] = take(F_dim, D)
        sd[f"blocks.{l}.mlp.w_down.weight"] = take(D, F_dim)
    sd["norm_f.weight"] = take(D)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def load_safetensors(weights_path: str | Path, config_path: str | Path, device: str | torch.device = "cpu") -> Poeti2LM:
    """Load `poeti_2.safetensors` + `config.json` into a PyTorch `Poeti2LM` instance (float32 compute)."""
    from safetensors.torch import load_file

    cfg = Poeti2Config.from_json(config_path)
    model = Poeti2LM(cfg)
    sd = {k: v.float() for k, v in load_file(str(weights_path), device="cpu").items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()
