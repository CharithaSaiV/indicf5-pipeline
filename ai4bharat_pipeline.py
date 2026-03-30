"""
AI4Bharat Full Pipeline — Streamlit UI
  ASR : ai4bharat/indic-conformer-600m-multilingual (CTC or RNNT)
  TTS : ai4bharat/IndicF5  (voice cloning via reference audio)
  WER : jiwer

Install:
    pip install streamlit torch torchaudio transformers soundfile jiwer numpy huggingface_hub
    pip install git+https://github.com/ai4bharat/IndicF5.git

Run:
    streamlit run ai4bharat_pipeline.py
"""

import glob as _glob
import io
import os
import sys
import tempfile
import time
from dotenv import load_dotenv
load_dotenv()  # reads HF_TOKEN_ASR / HF_TOKEN_TTS from .env

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["ACCELERATE_DISABLE_RICH"] = "1"
import numpy as np
import soundfile as sf
import torch
import torchaudio
torch.compile = lambda fn, *a, **kw: fn  # global no-op patch

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Tokens — set these in a .env file (see .env.example)
# ─────────────────────────────────────────────────────────────────────────────
HF_TOKEN_ASR = os.getenv("HF_TOKEN_ASR", "")
HF_TOKEN_TTS = os.getenv("HF_TOKEN_TTS", "")

TARGET_SR = 16_000

# IndicF5 cached module path — auto-detected from HF cache
_cache_base = os.path.expanduser(
    "~/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5"
)
_snapshots = sorted(_glob.glob(os.path.join(_cache_base, "*")))
_TTS_MODEL_DIR = _snapshots[-1] if _snapshots else ""

LANGUAGE_CODES = {
    "Hindi (hi)":      "hi",
    "Tamil (ta)":      "ta",
    "Telugu (te)":     "te",
    "Kannada (kn)":    "kn",
    "Malayalam (ml)":  "ml",
    "Bengali (bn)":    "bn",
    "Gujarati (gu)":   "gu",
    "Marathi (mr)":    "mr",
    "Odia (or)":       "or",
    "Punjabi (pa)":    "pa",
    "Assamese (as)":   "as",
}

SAMPLE_PHRASES = {
    "Hindi":     "नमस्ते, आप कैसे हैं? मुझे उम्मीद है कि आप ठीक हैं।",
    "Tamil":     "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
    "Telugu":    "నమస్కారం, మీరు ఎలా ఉన్నారు?",
    "Kannada":   "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?",
    "Malayalam": "നമസ്കാരം, നിങ്ങൾ എങ്ങനെ ഉണ്ട്?",
    "Bengali":   "নমস্কার, আপনি কেমন আছেন?",
    "Gujarati":  "નમસ્તે, તમે કેમ છો?",
    "Marathi":   "नमस्कार, तुम्ही कसे आहात?",
    "Odia":      "ନମସ୍କାର, ଆପଣ କେମିତି ଅଛନ୍ତି?",
    "Punjabi":   "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    "Assamese":  "নমস্কাৰ, আপুনি কেনে আছে?",
}

# ─────────────────────────────────────────────────────────────────────────────
# Model singletons stored in st.session_state
# (avoids @st.cache_resource which wraps __init__ in a meta-device context,
#  causing torchaudio MelScale to crash with "Tensor.item() on meta tensors")
# ─────────────────────────────────────────────────────────────────────────────

def get_asr_model():
    if "asr_model" not in st.session_state:
        with st.spinner("Loading IndicConformer ASR model…"):
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                "ai4bharat/indic-conformer-600m-multilingual",
                trust_remote_code=True,
                token=HF_TOKEN_ASR,
            )
            model.eval()
            st.session_state["asr_model"] = model
    return st.session_state["asr_model"]


def get_tts_model():
    if "tts_model" not in st.session_state:
        with st.spinner("Loading IndicF5 TTS model (first load ~2 min)…"):
            # Direct instantiation — bypasses AutoModel.from_pretrained which
            # causes meta-tensor crash ("Tensor.item() on meta tensor").
            if _TTS_MODEL_DIR not in sys.path:
                sys.path.insert(0, _TTS_MODEL_DIR)
            from model import INF5Model, INF5Config  # noqa: E402
            config = INF5Model.__init__.__module__ and INF5Config()
            config.name_or_path = "ai4bharat/IndicF5"
            model = INF5Model(config)
            model.eval()
            st.session_state["tts_model"] = model
    return st.session_state["tts_model"]


# ─────────────────────────────────────────────────────────────────────────────
# Audio helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_audio_bytes(audio_bytes: bytes) -> torch.Tensor:
    buf = io.BytesIO(audio_bytes)
    wav, sr = torchaudio.load(buf)
    wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != TARGET_SR:
        wav = torchaudio.transforms.Resample(sr, TARGET_SR)(wav)
    return wav


def run_asr(model, wav: torch.Tensor, lang_code: str, decode: str) -> str:
    with torch.no_grad():
        result = model(wav, lang_code, decode)
    return result if isinstance(result, str) else str(result)


def compute_wer(reference: str, hypothesis: str) -> float:
    try:
        from jiwer import wer
        return wer(reference.strip(), hypothesis.strip())
    except ImportError:
        st.warning("`jiwer` not installed — run `pip install jiwer`")
        return -1.0


def set_tts_speed_params(nfe_step: int, cfg_strength: float,
                          sway_coef: float, speed: float):
    """Monkey-patch f5_tts module-level defaults before each inference call.
    model.forward() doesn't expose these args, so patching the module is the
    only way to change them without modifying the model source."""
    import f5_tts.infer.utils_infer as _u
    _u.nfe_step           = nfe_step
    _u.cfg_strength       = cfg_strength
    _u.sway_sampling_coef = sway_coef
    _u.speed              = speed


def run_tts(model, text: str, ref_wav: torch.Tensor, ref_text: str,
            nfe_step: int = 32, cfg_strength: float = 2.0,
            sway_coef: float = -1.0, tts_speed: float = 1.0) -> np.ndarray:
    """Write ref audio to a temp file, call IndicF5 exactly as per HF model card."""
    set_tts_speed_params(nfe_step, cfg_strength, sway_coef, tts_speed)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
        sf.write(tmp_path, ref_wav.squeeze().numpy(), TARGET_SR)
    try:
        audio_out = model(text, ref_audio_path=tmp_path, ref_text=ref_text)
    finally:
        os.unlink(tmp_path)

    if isinstance(audio_out, np.ndarray) and audio_out.dtype == np.int16:
        audio_out = audio_out.astype(np.float32) / 32768.0
    elif isinstance(audio_out, torch.Tensor):
        audio_out = audio_out.squeeze().cpu().numpy()

    return np.array(audio_out, dtype=np.float32)


def audio_to_bytes(audio: np.ndarray, sr: int = 24_000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


def render_wer(wer_score: float, ref_phrase: str, hypothesis: str):
    if wer_score >= 0:
        pct   = wer_score * 100
        color = "green" if pct < 20 else "orange" if pct < 50 else "red"
        st.markdown(
            f"**Word Error Rate (WER):** "
            f"<span style='color:{color}; font-size:1.4em'><b>{pct:.1f}%</b></span>",
            unsafe_allow_html=True,
        )
        if pct < 20:   st.success("Excellent transcription quality!")
        elif pct < 50: st.warning("Moderate — check audio clarity.")
        else:          st.error("High WER — try cleaner audio or verify language.")
    st.caption(f"Reference: _{ref_phrase}_")


# ─────────────────────────────────────────────────────────────────────────────
# Page
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="AI4Bharat Pipeline", page_icon="🇮🇳", layout="wide")
st.title("🇮🇳 AI4Bharat Speech Pipeline")
st.caption("ASR → WER → TTS  |  Models: **IndicConformer-600M** · **IndicF5**")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    lang_display = st.selectbox("Language", list(LANGUAGE_CODES.keys()), index=2)
    lang_code    = LANGUAGE_CODES[lang_display]
    lang_name    = lang_display.split(" ")[0]
    decode_mode  = st.radio("ASR Decode Strategy", ["ctc", "rnnt"], index=0)

    st.divider()
    st.subheader("📝 Reference Phrase")
    use_sample = st.checkbox("Use sample phrase", value=True)
    if use_sample:
        ref_phrase = SAMPLE_PHRASES.get(lang_name, SAMPLE_PHRASES["Hindi"])
        st.info(ref_phrase)
    else:
        ref_phrase = st.text_area(
            "Type the phrase to speak / synthesise",
            value=SAMPLE_PHRASES.get(lang_name, ""),
            height=100,
        )

    st.divider()
    st.subheader("⚡ TTS Speed")
    nfe_step = st.select_slider(
        "NFE steps (fewer = faster)",
        options=[4, 8, 16, 24, 32],
        value=8,
        help="Flow-matching ODE steps. 8 = fastest (~4× faster than 32). Try 4 for max speed.",
    )
    cfg_strength = st.slider(
        "CFG strength", min_value=1.0, max_value=3.0, value=2.0, step=0.5,
        help="Lower = faster. 1.5 is a good balance.",
    )
    sway_coef = st.select_slider(
        "Sway sampling",
        options=[-1.0, -0.5, 0.0],
        value=0.0,
        help="0.0 disables sway sampling (faster). -1.0 is the quality default.",
    )
    tts_speed = st.slider(
        "Speech speed", min_value=0.8, max_value=1.5, value=1.0, step=0.1,
        help="Faster speech → shorter output → less compute.",
    )
    cpu_threads = st.slider(
        "CPU threads", min_value=1, max_value=16, value=16, step=1,
        help="Torch CPU threads. Server has 16 cores — was defaulting to 8.",
    )
    torch.set_num_threads(cpu_threads)
    torch.set_flush_denormal(True)  # skip subnormal floats, small speedup on x86

    st.divider()
    st.markdown("""
**Pipeline flow**
1. 🎤 Record / upload audio
2. 🔤 Transcribe with IndicConformer
3. 📊 Compute WER vs reference phrase
4. 🔊 Clone your voice with IndicF5
""")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pipeline, tab_asr, tab_tts = st.tabs([
    "🚀 Complete Pipeline",
    "🎤 ASR Only",
    "🔊 TTS Only",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — COMPLETE PIPELINE
# ═════════════════════════════════════════════════════════════════════════════
with tab_pipeline:
    st.subheader("🚀 Complete Pipeline — one click: ASR → WER → TTS")
    st.markdown(
        "Upload or record audio, provide the text you want synthesised, then hit "
        "**Run Full Pipeline** to transcribe, score, and clone your voice in one go."
    )

    # ── Input ────────────────────────────────────────────────────────────────
    col_in, col_cfg = st.columns([2, 1])

    with col_in:
        input_mode_pl = st.radio(
            "Input method",
            ["🎙️ Record (microphone)", "📁 Upload file"],
            horizontal=True,
            key="pl_input_mode",
        )
        audio_bytes_pl = None

        if input_mode_pl == "🎙️ Record (microphone)":
            recorded_pl = st.audio_input("Click to record", key="pl_recorder")
            if recorded_pl:
                audio_bytes_pl = recorded_pl.read()
        else:
            uploaded_pl = st.file_uploader(
                "Upload WAV / MP3 / FLAC",
                type=["wav", "mp3", "flac", "ogg", "m4a"],
                key="pl_uploader",
            )
            if uploaded_pl:
                audio_bytes_pl = uploaded_pl.read()

        if audio_bytes_pl:
            st.audio(audio_bytes_pl, format="audio/wav")

    with col_cfg:
        tts_text_pl = st.text_area(
            "Text to synthesise",
            value=ref_phrase,
            height=120,
            key="pl_tts_text",
            help="What IndicF5 will say in your cloned voice.",
        )

    # ── Run button ────────────────────────────────────────────────────────────
    run_disabled = audio_bytes_pl is None
    if st.button(
        "🚀 Run Full Pipeline",
        use_container_width=True,
        disabled=run_disabled,
        type="primary",
    ):
        # ── Step 1: ASR ───────────────────────────────────────────────────────
        progress = st.progress(0, text="Step 1/3 — Transcribing with IndicConformer…")
        asr_model  = get_asr_model()
        wav_tensor = load_audio_bytes(audio_bytes_pl)

        with st.spinner("Transcribing…"):
            _t0 = time.perf_counter()
            hypothesis_pl = run_asr(asr_model, wav_tensor, lang_code, decode_mode)
            asr_time = time.perf_counter() - _t0

        st.session_state["pl_hypothesis"] = hypothesis_pl
        st.session_state["pl_wav_tensor"] = wav_tensor
        st.session_state["pl_asr_time"]   = asr_time
        progress.progress(33, text="Step 2/3 — Computing WER…")

        # ── Step 2: WER ───────────────────────────────────────────────────────
        _t0 = time.perf_counter()
        wer_score_pl = compute_wer(ref_phrase, hypothesis_pl)
        wer_time = time.perf_counter() - _t0
        st.session_state["pl_wer"]      = wer_score_pl
        st.session_state["pl_wer_time"] = wer_time
        progress.progress(66, text="Step 3/3 — Synthesising speech with IndicF5…")

        # ── Step 3: TTS ───────────────────────────────────────────────────────
        try:
            tts_model = get_tts_model()
            _t0 = time.perf_counter()
            audio_out_pl = run_tts(tts_model, tts_text_pl, wav_tensor, ref_phrase,
                                   nfe_step=nfe_step, cfg_strength=cfg_strength,
                                   sway_coef=sway_coef, tts_speed=tts_speed)
            tts_time = time.perf_counter() - _t0
            st.session_state["pl_tts_audio"] = audio_out_pl
            st.session_state["pl_tts_time"]  = tts_time
            progress.progress(100, text="Done!")
        except Exception as e:
            progress.progress(100, text="TTS failed — see error below.")
            st.error(f"TTS failed: {e}")
            st.exception(e)

    # ── Results ───────────────────────────────────────────────────────────────
    if "pl_hypothesis" in st.session_state:
        st.divider()
        res_asr, res_wer, res_tts = st.columns(3)

        with res_asr:
            asr_t = st.session_state.get("pl_asr_time")
            label = f"🔤 Transcription — ⏱ {asr_t:.1f}s" if asr_t else "🔤 Transcription"
            st.markdown(f"#### {label}")
            st.info(st.session_state["pl_hypothesis"])

        with res_wer:
            wer_t = st.session_state.get("pl_wer_time")
            label = f"📊 WER — ⏱ {wer_t*1000:.0f}ms" if wer_t else "📊 WER"
            st.markdown(f"#### {label}")
            render_wer(st.session_state["pl_wer"], ref_phrase,
                       st.session_state["pl_hypothesis"])

        with res_tts:
            tts_t = st.session_state.get("pl_tts_time")
            label = f"🔊 Synthesised Audio — ⏱ {tts_t:.1f}s" if tts_t else "🔊 Synthesised Audio"
            st.markdown(f"#### {label}")
            if "pl_tts_audio" in st.session_state:
                out_bytes_pl = audio_to_bytes(st.session_state["pl_tts_audio"])
                st.audio(out_bytes_pl, format="audio/wav")
                st.download_button(
                    "⬇️ Download",
                    data=out_bytes_pl,
                    file_name="pipeline_output.wav",
                    mime="audio/wav",
                    use_container_width=True,
                )
            else:
                st.warning("TTS did not produce output.")

    if run_disabled:
        st.info("⬆️ Record or upload audio above to enable the pipeline.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASR ONLY
# ═════════════════════════════════════════════════════════════════════════════
with tab_asr:
    col_asr, col_tts = st.columns(2, gap="large")

    with col_asr:
        st.subheader("🎤 Input Audio")
        input_mode  = st.radio(
            "Input method",
            ["🎙️ Record (microphone)", "📁 Upload file"],
            horizontal=True,
            key="asr_input_mode",
        )
        audio_bytes = None

        if input_mode == "🎙️ Record (microphone)":
            recorded = st.audio_input("Click to record", key="asr_recorder")
            if recorded:
                audio_bytes = recorded.read()
        else:
            uploaded = st.file_uploader(
                "Upload WAV / MP3 / FLAC",
                type=["wav", "mp3", "flac", "ogg", "m4a"],
                key="asr_uploader",
            )
            if uploaded:
                audio_bytes = uploaded.read()

        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")

            if st.button("🔤 Transcribe with IndicConformer", use_container_width=True):
                asr_model  = get_asr_model()
                wav_tensor = load_audio_bytes(audio_bytes)
                with st.spinner(f"Transcribing ({decode_mode.upper()})…"):
                    _t0 = time.perf_counter()
                    hypothesis = run_asr(asr_model, wav_tensor, lang_code, decode_mode)
                    st.session_state["asr_time"] = time.perf_counter() - _t0
                st.session_state["hypothesis"] = hypothesis
                st.session_state["wav_tensor"] = wav_tensor
                st.session_state["ref_phrase"] = ref_phrase

        if "hypothesis" in st.session_state:
            asr_t = st.session_state.get("asr_time")
            st.success(f"**Transcription** {'— ⏱ ' + f'{asr_t:.1f}s' if asr_t else ''}")
            st.write(st.session_state["hypothesis"])
            _t0 = time.perf_counter()
            wer_score = compute_wer(st.session_state["ref_phrase"],
                                    st.session_state["hypothesis"])
            wer_t = time.perf_counter() - _t0
            st.caption(f"WER computed in {wer_t*1000:.0f}ms")
            render_wer(wer_score, st.session_state["ref_phrase"],
                       st.session_state["hypothesis"])

    with col_tts:
        st.subheader("🔊 Voice Clone with IndicF5")
        tts_text  = st.text_area("Text to synthesise", value=ref_phrase, height=100,
                                  help="Defaults to the reference phrase. Edit freely.")
        tts_ready = "wav_tensor" in st.session_state

        if not tts_ready:
            st.info("⬅️ Transcribe audio first — your voice will be used as the TTS reference.")

        if tts_ready and st.button("🔊 Synthesise with IndicF5", use_container_width=True):
            try:
                tts_model = get_tts_model()
                with st.spinner("Generating speech (cloning your voice)…"):
                    _t0 = time.perf_counter()
                    audio_out = run_tts(tts_model, tts_text,
                                        st.session_state["wav_tensor"],
                                        st.session_state["ref_phrase"],
                                        nfe_step=nfe_step, cfg_strength=cfg_strength,
                                        sway_coef=sway_coef, tts_speed=tts_speed)
                    st.session_state["tts_time"] = time.perf_counter() - _t0
                st.session_state["tts_audio"] = audio_out
            except Exception as e:
                st.error(f"TTS failed: {e}")
                st.exception(e)

        if "tts_audio" in st.session_state:
            tts_t = st.session_state.get("tts_time")
            if tts_t:
                st.caption(f"⏱ TTS generated in {tts_t:.1f}s")
            out_bytes = audio_to_bytes(st.session_state["tts_audio"])
            st.audio(out_bytes, format="audio/wav")
            st.download_button(
                "⬇️ Download synthesised audio",
                data=out_bytes,
                file_name="indicf5_output.wav",
                mime="audio/wav",
                use_container_width=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — TTS ONLY  (upload a WAV as reference voice, type any text)
# ═════════════════════════════════════════════════════════════════════════════
with tab_tts:
    st.subheader("🔊 TTS Only — voice clone without ASR")
    st.markdown(
        "Upload a reference WAV (3–10 sec, clean speech), provide a transcript "
        "of that clip and the text you want synthesised."
    )

    tts_col1, tts_col2 = st.columns(2)

    with tts_col1:
        st.markdown("**Reference voice**")
        ref_input_mode = st.radio(
            "Input method",
            ["🎙️ Record (microphone)", "📁 Upload file"],
            horizontal=True,
            key="tts_only_input_mode",
        )
        ref_audio_bytes_only = None
        if ref_input_mode == "🎙️ Record (microphone)":
            recorded_tts = st.audio_input("Click to record your voice", key="tts_only_recorder")
            if recorded_tts:
                ref_audio_bytes_only = recorded_tts.read()
        else:
            ref_audio_file = st.file_uploader(
                "Reference voice audio (WAV/MP3)",
                type=["wav", "mp3", "flac"],
                key="tts_ref_audio",
            )
            if ref_audio_file:
                ref_audio_bytes_only = ref_audio_file.read()

        if ref_audio_bytes_only:
            st.audio(ref_audio_bytes_only, format="audio/wav")
            st.session_state["tts_only_ref_wav"] = load_audio_bytes(ref_audio_bytes_only)

    with tts_col2:
        # Sample phrase picker per language
        use_sample_tts = st.checkbox("Use sample phrase", value=True, key="tts_only_sample")
        if use_sample_tts:
            sample_lang = st.selectbox(
                "Sample language",
                list(SAMPLE_PHRASES.keys()),
                index=list(SAMPLE_PHRASES.keys()).index(lang_name)
                      if lang_name in SAMPLE_PHRASES else 0,
                key="tts_only_sample_lang",
            )
            _sample = SAMPLE_PHRASES[sample_lang]
            tts_only_ref_text   = _sample
            tts_only_synth_text = _sample
            st.info(f"**Reference / Synth text:** {_sample}")
        else:
            tts_only_ref_text = st.text_area(
                "Transcript of the reference clip",
                value=ref_phrase,
                height=80,
                key="tts_ref_text",
            )
            tts_only_synth_text = st.text_area(
                "Text to synthesise",
                value=ref_phrase,
                height=80,
                key="tts_synth_text",
            )

    tts_only_ready = "tts_only_ref_wav" in st.session_state

    if not tts_only_ready:
        st.info("⬆️ Record or upload a reference voice clip to enable synthesis.")

    if tts_only_ready and st.button(
        "🔊 Synthesise", use_container_width=True, key="tts_only_btn"
    ):
        try:
            tts_model = get_tts_model()
            with st.spinner("Generating speech…"):
                _t0 = time.perf_counter()
                audio_out_only = run_tts(
                    tts_model,
                    tts_only_synth_text,
                    st.session_state["tts_only_ref_wav"],
                    tts_only_ref_text,
                    nfe_step=nfe_step, cfg_strength=cfg_strength,
                    sway_coef=sway_coef, tts_speed=tts_speed,
                )
                st.session_state["tts_only_time"] = time.perf_counter() - _t0
            st.session_state["tts_only_audio"] = audio_out_only
        except Exception as e:
            st.error(f"TTS failed: {e}")
            st.exception(e)

    if "tts_only_audio" in st.session_state:
        tts_only_t = st.session_state.get("tts_only_time")
        if tts_only_t:
            st.caption(f"⏱ Generated in {tts_only_t:.1f}s")
        out_bytes_only = audio_to_bytes(st.session_state["tts_only_audio"])
        st.audio(out_bytes_only, format="audio/wav")
        st.download_button(
            "⬇️ Download",
            data=out_bytes_only,
            file_name="tts_only_output.wav",
            mime="audio/wav",
            use_container_width=True,
        )


# ── Info ──────────────────────────────────────────────────────────────────────
with st.expander("ℹ️ Model & setup info"):
    st.markdown("""
| Component | Model | HuggingFace ID |
|---|---|---|
| ASR | IndicConformer-600M | `ai4bharat/indic-conformer-600m-multilingual` |
| TTS + Voice Clone | IndicF5 | `ai4bharat/IndicF5` |
| WER | jiwer | pip package |

**Install:**
```bash
pip install streamlit torch torchaudio transformers soundfile jiwer numpy huggingface_hub
```

**Run:**
```bash
streamlit run ai4bharat_pipeline.py
```

**Notes:**
- TTS model loaded via direct instantiation (`INF5Model(config)`) — bypasses the
  meta-tensor crash that occurs when using `AutoModel.from_pretrained` with
  Streamlit's caching context.
- First load downloads ~2–4 GB of weights. Subsequent reruns within the same
  browser session reuse loaded models instantly.
- GPU strongly recommended for IndicF5; CPU works but is slow (~1–2 min/sample).
- Provide 3–10 sec of clean speech for best voice cloning quality.
""")
