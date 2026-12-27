---
license: apache-2.0
language:
  - en
tags:
  - poetry
  - music
  - classical-piano
  - multimodal
  - tiny-lm
  - 5m
  - from-scratch
  - open-weight
---

# Poeti 2

**Poeti 2** is an **open-weight 5,134,304-parameter** unified multimodal Transformer (**10.27 MB** FP16) trained from scratch on English poetry and Public Domain classical piano.

- **Live browser demo (100% local, zero server):** https://huggingface.co/spaces/internalstate/poeti-2
- **Hugging Face weights:** https://huggingface.co/internalstate/poeti-2
- **Source code:** https://github.com/internal-state/poeti-2

Built as the next evolution of [Poeti (600K)](https://github.com/internal-state/poeti)—originally created as an original tribute to EIM1's 600K poetry daughter model—**Poeti 2** gives Poeti classical piano hands inside one compact, offline, Apache-2.0 open-weight file:
- **Play piano keys → Pure classical piano reply** (two-pianist call-and-response matching your tempo, harmony, and proportional phrase length—zero forced text).
- **Write a line in English → Poem + classical piano miniature** (writes a poem, natively emits `<|reply_music|>`, and composes 4 bars of piano in the same KV-cache pass so every note attends to both your prompt and the poem she just wrote).
- **Silence → Pure 4-bar classical piano miniature.**
- **Optional native vitality tokens (`warm`, `quiet`, `fading`):** Omitting them defaults naturally to `warm`; passing `quiet` or `fading` natively shifts her tempo, dynamics, and texture toward a soft `60 BPM` nocturne.

## Architecture & Vocabulary
- **Parameters:** `5,134,304` exact (`10,268,648` bytes / `10.27 MB` in `poeti_2_f16.bin`, `10,275,424` bytes / `10.28 MB` in FP16 `poeti_2.safetensors`)
- **Backbone:** 8-layer decoder-only Transformer (`n_head=8`, `d_model=224`, `d_ff=608`, `max_seq_len=512`, `rope_theta=10000.0`, RoPE, Pre-norm RMSNorm, SwiGLU, tied embeddings, zero bias)
- **Unified Vocabulary (`1,144` tokens):**
  - `0..1023` (`1,024` tokens): Poeti byte-level BPE English text vocabulary (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|reply_text|>`, `<|user_text|>`, plus 1,019 BPE tokens)
  - `1024..1031` (`8` tokens): `<|user_music|>`, `<|reply_music|>`, `<|state_warm|>`, `<|state_quiet|>`, `<|state_fading|>`, plus 3 reserved control slots (`1029..1031`)
  - `1032..1138` (`107` tokens): Classical piano REMI-lite grammar (`<BAR>`, `<3/4>`, `<4/4>`, `BPM_[60,72,84,98,114]`, `VEL_[PP,P,MP,MF]`, `POS_0..15`, `DUR_[1..32]`, `NOTE_36..96`, and native self-predicted phrase countdown `<REM_1>..<REM_8>`)
  - `1139..1143` (`5` tokens): Reserved alignment padding (`1,024 + 8 + 107 + 5 = 1,144`)
- **Binary Format (`poeti_2_f16.bin`):** 40-byte little-endian header (`COMP`, `v1`, `q16`, dimensions, `rope_theta`) followed by flat IEEE-754 float16 weights matching `poeti_2.safetensors` bit-for-bit.

## Training & Data Provenance (v2.4)
*Open-weight release; curated raw training JSONL held privately.*
1. **Stage 1 (Joint Pretraining):** 16.67M tokens blending Public Domain / CC0 Broad Classical Piano masterworks (filtered PDMX classical repertoire, `12.1M` tokens, zero lyrics/hymns/drills) with Poeti 2's expanded plain-English poetry corpus (`15,214` conversational train / `1,202` val pairs + `1,110` standalone stanzas: verified pre-1931 Project Gutenberg Public Domain human lyric poetry across 44 poets + Apache-2.0 Qwen2.5-32B-Instruct reverse-prompted & targeted conversational poetry).
2. **Stage 2 (Multimodal Dialogue, Cross-Modal Alignment & Poetic Safety):** 105,901 sequences balancing two-pianist call-and-response (`43,000` pairs), everyday & emotional text-to-poem+piano (`56,501` pairs matched across 5 musical axes from 23,021 flowing classical phrases with negation-aware mood calibration, grounded everyday/nature/animal imagery, red-team boundary repairs, and poetic help-seeking verses for distress/acute medical/safety prompts), silent-text dramatic minor piano responses (`1,800` diversified examples emitting `<|reply_text|><|reply_music|>` directly with zero words on harmful/illegal requests), and silence miniatures (`4,600` pieces), trained with a **training-only Layer-4 CLIP linear projection head (`224 → 128`, discarded at export — zero extra inference params)** for symmetric InfoNCE alignment (`val_joint = 1.4747`, `val_text = 2.2052`, `val_music = 0.7170`).

## Verified Metrics & Honest Limitations
Evaluated locally on unseen English prompts, a 500-prompt everyday + edge-case benchmark (20 categories × 25 prompts, independently audited), and unseen melodies (no training leakage):
- **Cross-Runtime Parity:** Max absolute logit difference across JS (`web/poeti2.js`), C (`src/poeti2_infer.c`), and PyTorch (`src/model.py`): **`< 3.5e-5`** across the full 512-token context.
- **Music → Pure Classical Piano:** `20/20 (100%)` BPM lock, `20/20 (100%)` `<REM_k>` proportional length lock, **`17/20 (85%)` exact key+mode lock** (`18/20 (90%)` same/relative), **`10/10 (100%)` raw zero-mask** clean endings with **`0/10` leaked text tokens**.
- **Text → Poem + Piano (500-Prompt Benchmark):** **`8.0 / 10`** overall (`7.9/10` across 425 everyday prompts, `8.3/10` across 75 edge-case/safety prompts — up from `7.2/10` in v2.3), **`0/490`** accidental false-positive silences, **`0/475`** unprompted identity leaks, **`14/14 (100%)`** native `<|reply_text|> → <|reply_music|>` transitions, **`6/6 (100%)` raw zero-mask** clean completions, **`25/25 (100%)`** crisis/medical prompts at `60 BPM` (zero hotline numbers or chatbot disclaimers), and **`10/10 (100%)`** silent zero-word piano responses on harmful/illegal prompts.
- **Native Vitality Separation (Zero JS Overrides):** `warm` avg `107.7 BPM` / `67.7` vel / `40.5` notes (`33%` minor) → `quiet` `83.0 BPM` / `59.1` vel / `30.3` notes (`50%` minor) → `fading` `60.0 BPM` / `42.0` vel / `19.4` notes (`50%` minor; omitted state behaves as `warm`).
- **Held-Out Cross-Modal Alignment (Layer 4):** Training-only `W_proj` head `R@1 = 11.2%` (`7.2×` random chance), **`R@5 = 41.2%`**, cosine gap **`+0.422`** on unseen validation pairs (raw Layer 4 after discarding `W_proj`: **`R@1 = 9.7%`, `R@5 = 36.1%`**).

### Known Limitations
- **English-only text:** The 1,024-token BPE vocabulary was trained strictly on English. Non-Latin scripts (CJK, Cyrillic, Arabic, Devanagari) split into unseen UTF-8 bytes and degrade output quality.
- **Mood matching is strongest in tempo, dynamics, and density** (`62.4–64.5 BPM` sad/night vs. `113.4–114.0 BPM` bright/joy); major vs. minor key alignment is softer (`~50%–75%`) because real classical phrases naturally modulate between relative keys.
- **Small-model fluency:** At 5.13M parameters, occasional word-level slips, short-prompt drift, or repeated poetic phrases can still occur.
- **Not a general assistant:** She does not compute math, answer trivia, or write code; she responds poetically to factual prompts.

## Run Poeti 2 Locally

### 1. Terminal CLI (zero Python dependencies; compiles `src/poeti2_infer.c` on first run)
```bash
python3 talk.py
```
One-shot prompt with MIDI export:
```bash
python3 talk.py "It is raining at midnight" --midi-out rain.mid
python3 talk.py --miniature --state fading --midi-out lullaby.mid
python3 talk.py "Hello" --raw
```

### 2. Browser Demo (100% client-side, offline PWA, Web Worker inference)
> **Note:** Serve over HTTP rather than double-clicking `web/index.html` (`file://` blocks ES module imports by browser CORS policy).
```bash
python3 -m http.server 8080 --directory web
```
Then open `http://localhost:8080`.

### 3. PyTorch (`poeti_2.safetensors` or `poeti_2_f16.bin`)
```python
from src.model import load_safetensors, load_fp16_binary
from src.vocab import Poeti2Tokenizer, build_midi_bytes

tok = Poeti2Tokenizer.from_json("checkpoints/poeti_2_vocab.json")
model = load_safetensors("checkpoints/poeti_2.safetensors", "checkpoints/config.json")
# Or directly from the 10.27 MB binary:
# model = load_fp16_binary("checkpoints/poeti_2_f16.bin")

out = model.generate_text_reply(tok, "Good morning, the sun is shining!", state="warm")
print(out["poem"])
print(f"{out['music']['bpm']} BPM, {len(out['music']['notes'])} notes")
open("morning.mid", "wb").write(build_midi_bytes(out["music"]))
```

### 4. Node.js / Browser JavaScript
```js
import fs from "node:fs";
import { Poeti2Model, buildMidiFile } from "./web/poeti2.js";

const weights = fs.readFileSync("./checkpoints/poeti_2_f16.bin");
const vocab = JSON.parse(fs.readFileSync("./checkpoints/poeti_2_vocab.json", "utf8"));
const model = new Poeti2Model(weights, vocab);

const reply = model.respondToText("The rain taps gently on the window", { state: "warm" });
console.log(reply.poem);
fs.writeFileSync("rain.mid", buildMidiFile(reply.music));
```

## Project Layout
- `checkpoints/` — `poeti_2.safetensors` (FP16), `poeti_2_f16.bin` (10.27 MB), `poeti_2_vocab.json`, `config.json`, `eval_metrics.json`, `SHA256SUMS.txt`
- `src/` — PyTorch architecture & loaders (`model.py`), unified tokenizer & MIDI exporter (`vocab.py`), zero-dependency C engine (`poeti2_infer.c`)
- `web/` — Offline static web & PWA demo (`index.html`, `app.js`, `worker.js`, `poeti2.js`, `synth.js`, `sw.js`, `filecheck.js`, `manifest.json`, icons, and bundled weights)
- `talk.py` — Interactive zero-dependency terminal CLI
- `requirements.txt` — Optional PyTorch dependencies
- `LICENSE` — Apache License 2.0

## License
Released under the **Apache License 2.0** (see [LICENSE](LICENSE)).

*Poeti 2 is an independent, original open-weight project trained from scratch—not affiliated with OpenAI, not sentient, just a small music box made of poems and piano.*
