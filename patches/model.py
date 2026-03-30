"""
Patched IndicF5 model.py — fixes two issues in the original HuggingFace model card:

1. META TENSOR CRASH:
   AutoModel.from_pretrained() wraps __init__ in accelerate's init_empty_weights()
   context, making all tensors "meta" tensors.  The original __init__ called
   load_vocoder() and load_model() inline, which failed with:
     "Tensor.item() cannot be called on meta tensors"
   Fix: defer both loads to _load_components(), called lazily on first forward().

2. WEIGHTS NOT LOADED:
   load_model() in f5_tts had load_checkpoint() commented out, so the DiT ran
   with random weights.
   Fix: manually download model.safetensors and load ema_model + vocoder weights
   by stripping their key prefixes ("ema_model._orig_mod." / "vocoder._orig_mod.").

3. TORCH.COMPILE REMOVED:
   torch.compile caused triton ImportError on CPU-only environments.
   Fix: removed torch.compile() wrappers (or set torch.compile = lambda fn,*a,**kw: fn).

HOW TO APPLY:
  Copy this file to the HuggingFace cache:
    cp patches/model.py ~/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5/<snapshot_hash>/model.py
  The snapshot hash can be found with:
    ls ~/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5/
"""

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from transformers import PreTrainedModel, PretrainedConfig, AutoConfig
import torch
import numpy as np
from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
)
from f5_tts.model import DiT
import soundfile as sf
import io
from pydub import AudioSegment, silence
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


class INF5Config(PretrainedConfig):
    model_type = "inf5"

    def __init__(
        self,
        ckpt_path: str = "checkpoints/model_best.pt",
        vocab_path: str = "checkpoints/vocab.txt",
        speed: float = 1.0,
        remove_sil: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ckpt_path = ckpt_path
        self.vocab_path = vocab_path
        self.speed = speed
        self.remove_sil = remove_sil


class INF5Model(PreTrainedModel):
    config_class = INF5Config

    def __init__(self, config):
        super().__init__(config)
        # FIX 1: defer loading to avoid meta-tensor crash during from_pretrained.
        # load_vocoder / load_model are called the first time forward() runs.
        self._vocoder = None
        self._ema_model = None

    def _load_components(self):
        """Load vocoder + DiT model and their weights on first call."""
        if self._vocoder is not None:
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading vocoder...")
        # FIX 3: no torch.compile() — avoids triton ImportError on CPU
        self._vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

        print("Building model architecture...")
        vocab_path = hf_hub_download(self.config.name_or_path, filename="checkpoints/vocab.txt")
        self._ema_model = load_model(
            DiT,
            dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            device=device,
        )

        # FIX 2: load actual weights from safetensors (load_checkpoint was commented
        # out upstream, leaving the model with random weights).
        print("Loading model weights from safetensors...")
        safetensors_path = hf_hub_download(
            self.config.name_or_path, filename="model.safetensors"
        )
        state_dict = load_file(safetensors_path, device=str(device))

        ema_prefix = "ema_model._orig_mod."
        ema_sd = {
            k[len(ema_prefix):]: v
            for k, v in state_dict.items()
            if k.startswith(ema_prefix)
        }
        self._ema_model.load_state_dict(ema_sd, strict=False)

        voc_prefix = "vocoder._orig_mod."
        voc_sd = {
            k[len(voc_prefix):]: v
            for k, v in state_dict.items()
            if k.startswith(voc_prefix)
        }
        self._vocoder.load_state_dict(voc_sd, strict=False)
        print("All weights loaded.")

    def forward(self, text: str, ref_audio_path: str, ref_text: str):
        """
        Generate speech given a reference audio & text input.

        Args:
            text (str): Text to synthesise.
            ref_audio_path (str): Path to reference WAV file (3–10 sec, clean speech).
            ref_text (str): Transcript of the reference audio clip.

        Returns:
            np.ndarray: Generated waveform (int16).
        """
        self._load_components()

        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Reference audio file not found: {ref_audio_path}")

        ref_audio, ref_text = preprocess_ref_audio_text(ref_audio_path, ref_text)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._ema_model.to(device)
        self._vocoder.to(device)

        audio, final_sample_rate, _ = infer_process(
            ref_audio,
            ref_text,
            text,
            self._ema_model,
            self._vocoder,
            mel_spec_type="vocos",
            speed=self.config.speed,
            device=device,
        )

        buffer = io.BytesIO()
        sf.write(buffer, audio, samplerate=24000, format="WAV")
        buffer.seek(0)
        audio_segment = AudioSegment.from_file(buffer, format="wav")

        if self.config.remove_sil:
            non_silent_segs = silence.split_on_silence(
                audio_segment,
                min_silence_len=1000,
                silence_thresh=-50,
                keep_silence=500,
                seek_step=10,
            )
            non_silent_wave = sum(non_silent_segs, AudioSegment.silent(duration=0))
            audio_segment = non_silent_wave

        target_dBFS = -20.0
        change_in_dBFS = target_dBFS - audio_segment.dBFS
        audio_segment = audio_segment.apply_gain(change_in_dBFS)

        return np.array(audio_segment.get_array_of_samples())
