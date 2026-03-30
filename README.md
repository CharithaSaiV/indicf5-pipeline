# IndicF5 Pipeline — AI4Bharat ASR + TTS

A working Streamlit pipeline and standalone script for:
- **ASR** — `ai4bharat/indic-conformer-600m-multilingual` (11 Indic languages)
- **TTS / Voice Cloning** — `ai4bharat/IndicF5` (F5-TTS based)
- **WER scoring** — via `jiwer`

---

## Bugs Fixed

Three bugs in the original `ai4bharat/IndicF5` HuggingFace model card prevented it from running out-of-the-box on a standard Python environment.

### 1. Meta Tensor Crash (`Tensor.item() cannot be called on meta tensors`)

**Cause:** `AutoModel.from_pretrained()` wraps `__init__` inside accelerate's `init_empty_weights()` context manager. This makes every tensor a *meta tensor* (shape/dtype only, no data). The original `model.py` called `load_vocoder()` and `load_model()` inside `__init__`, which ran `torchaudio.transforms.MelSpectrogram` — which internally calls `.item()` — crashing immediately.

**Fix (in `patches/model.py`):**
- Moved `load_vocoder` and `load_model` calls out of `__init__` into a `_load_components()` method
- `_load_components()` is called lazily on the **first** `forward()` call, outside any meta-device context
- Also bypassed `AutoModel.from_pretrained()` entirely — the model is directly instantiated via `INF5Model(config)`, avoiding the meta-device context altogether

**Fix (in `patches/torchaudio_melscale_fix.py`):**
- Wrapped the `.any()` check in `torchaudio/functional/functional.py` in a `try/except RuntimeError` so it is silently skipped on meta device (it is just a warning check — safe to skip)

### 2. Weights Not Loaded (random output audio)

**Cause:** `load_checkpoint()` was commented out inside `f5_tts/infer/utils_infer.py`, so the DiT model ran with random weights.

**Fix (in `patches/model.py`):**
- Manually download `model.safetensors` via `hf_hub_download`
- Strip key prefixes (`ema_model._orig_mod.` and `vocoder._orig_mod.`) and load into the respective submodules via `load_state_dict(strict=False)`

### 3. `torch.compile` Triton ImportError on CPU

**Cause:** `torch.compile` requires triton, which is not available on CPU-only environments.

**Fix:**
- Removed `torch.compile()` wrappers from `_load_components()`
- Added global no-op patch at script start: `torch.compile = lambda fn, *a, **kw: fn`

### 4. `transformers` Version Incompatibility

**Cause:** `transformers 5.x` introduced `all_tied_weights_keys` which `INF5Model` doesn't implement, causing `AttributeError` at model load time.

**Fix:** Pinned `transformers==4.44.0` in `requirements.txt`.

---

## Setup

```bash
# 1. Clone
git clone https://github.com/CharithaSaiV/indicf5-pipeline.git
cd indicf5-pipeline

# 2. Run setup script (installs Python 3.10, venv, deps, applies patches)
bash setup.sh

# 3. Activate env
source indicf5_env/bin/activate

# 4. Set HF tokens
cp .env.example .env
# Edit .env and add your HuggingFace tokens:
#   HF_TOKEN_ASR=hf_...
#   HF_TOKEN_TTS=hf_...

# 5. First run (downloads model ~2GB)
streamlit run ai4bharat_pipeline.py

# 6. Apply model patch (after first download)
bash patches/apply_model_patch.sh
```

---

## Standalone TTS Script

```bash
# Edit run_indicf5.py to set your ref_audio_path, ref_text, and text_to_speak
python run_indicf5.py
# Output saved to output.wav
```

---

## Streamlit UI

```bash
streamlit run ai4bharat_pipeline.py
```

**Three tabs:**
| Tab | Description |
|-----|-------------|
| 🚀 Complete Pipeline | Single button: ASR → WER → TTS with timing |
| 🎤 ASR Only | Transcribe + WER, then optionally clone voice |
| 🔊 TTS Only | Upload/record reference voice, synthesise any text |

**Speed controls (sidebar):**
| Setting | Default | Recommended (CPU) |
|---------|---------|------------------|
| NFE steps | 8 | 4–8 (4× faster than 32) |
| CFG strength | 2.0 | 1.5–2.0 |
| Sway sampling | 0.0 | 0.0 (disabled) |
| Speech speed | 1.0 | 1.1 |
| CPU threads | 16 | max available |

---

## Supported Languages

| Language | Code |
|----------|------|
| Hindi | hi |
| Tamil | ta |
| Telugu | te |
| Kannada | kn |
| Malayalam | ml |
| Bengali | bn |
| Gujarati | gu |
| Marathi | mr |
| Odia | or |
| Punjabi | pa |
| Assamese | as |

---

## Environment

- Python 3.10
- torch 2.4.0+cpu / torchaudio 2.4.0+cpu
- transformers 4.44.0
- f5_tts 0.1.0
- ffmpeg (for MP3→WAV conversion)

> **GPU:** If a CUDA GPU is available, torch will use it automatically. Replace the `+cpu` wheel with the appropriate CUDA version in `requirements.txt`.
