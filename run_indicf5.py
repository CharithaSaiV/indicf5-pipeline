import sys
import numpy as np
import soundfile as sf
import os
from dotenv import load_dotenv

load_dotenv()  # reads HF_TOKEN from .env file

# -------- SETTINGS --------
repo_id = "ai4bharat/IndicF5"

text_to_speak = "నమస్కారం, మీరు ఎలా ఉన్నారు?"

ref_audio_path = "prompts/PAN_F_HAPPY_00001.wav"  # update to your WAV file

ref_text = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ ਹਨ।"

output_path = "output.wav"

# -------- CHECK FILE --------
if not os.path.exists(ref_audio_path):
    raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

print("Loading model...")

# -------- LOAD MODEL --------
# Bypass AutoModel.from_pretrained() — it wraps __init__ in init_empty_weights()
# which makes all tensors meta tensors, crashing torchaudio's MelScale.
# Instead, directly instantiate from the HF cache after patching model.py.
import glob as _glob
_cache_base = os.path.expanduser(
    "~/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5"
)
_snapshots = sorted(_glob.glob(os.path.join(_cache_base, "*")))
if not _snapshots:
    raise RuntimeError(
        "IndicF5 model not cached. Run `python -c \"from transformers import AutoModel; "
        "AutoModel.from_pretrained('ai4bharat/IndicF5', trust_remote_code=True)\"` once, "
        "then apply patches/apply_model_patch.sh"
    )
_model_dir = _snapshots[-1]
sys.path.insert(0, _model_dir)
from model import INF5Model, INF5Config  # noqa: E402

config = INF5Config()
config.name_or_path = repo_id
model = INF5Model(config)
model.eval()

print("Generating audio... (may take several minutes on CPU)")

# -------- GENERATE AUDIO --------
audio = model(
    text_to_speak,
    ref_audio_path=ref_audio_path,
    ref_text=ref_text,
)

# -------- NORMALIZE --------
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0

# -------- SAVE --------
sf.write(output_path, np.array(audio, dtype=np.float32), samplerate=24000)
print(f"Audio saved at: {output_path}")
