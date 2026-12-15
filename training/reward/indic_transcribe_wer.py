"""Word error rate under bodhan-ai/indic-transcribe-core (NeMo), a `Reward` for Tamil RL."""

from __future__ import annotations

import os
import re
import sys
import types
import unicodedata
from functools import partial

import jiwer
import torch


def normalize_tamil_for_wer(text: str) -> str:
    """Normalize Tamil text to NFC and strip punctuation for WER scoring."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\w\s\u0B80-\u0BFF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_indic_transcribe_model(model_dir_or_repo: str, device: torch.device):
    """Load bodhan-ai/indic-transcribe-core NeMo model in bfloat16 from local path or HF Hub."""
    dummy_cuda = types.ModuleType("numba.cuda")
    dummy_cuda.is_available = lambda: False  # type: ignore[attr-defined]
    dummy_cuda.jit = lambda *a, **kw: (lambda f: f)  # type: ignore[attr-defined]
    sys.modules["numba.cuda"] = dummy_cuda
    sys.modules.pop("nemo.collections.common.tokenizers.canary_multilingual_tokenizer", None)

    model_dir = model_dir_or_repo
    if not os.path.exists(model_dir):
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(model_dir_or_repo)
    nemo_loader_dir = os.path.join(model_dir, "nemo")
    if nemo_loader_dir not in sys.path:
        sys.path.insert(0, nemo_loader_dir)

    from load_nemo import load_nemo_model  # type: ignore[import-not-found]

    model = load_nemo_model(model_dir).to(device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(torch.bfloat16)
    model.eval()
    return model


class IndicTranscribeWER:
    """Reward = minus the Indic-Transcribe-core WER against Tamil text, capped at 100%."""

    def __init__(self, asr: str, sample_rate: int, device: torch.device, lang: str = "ta"):
        import torchaudio

        model_ref = asr.removeprefix("indic-transcribe:")
        self.model = load_indic_transcribe_model(model_ref, device)
        self.lang = lang
        self.resample = partial(
            torchaudio.functional.resample, orig_freq=sample_rate, new_freq=16000
        )

    def __call__(self, wavs: list[torch.Tensor], text: str) -> torch.Tensor:
        ref = normalize_tamil_for_wer(text)
        if not ref:
            return torch.zeros(len(wavs))
        arrays = [self.resample(w.float()).cpu().numpy() for w in wavs]
        with torch.inference_mode():
            hyps = self.model.transcribe(
                arrays,
                source_lang=self.lang,
                target_lang=self.lang,
                pnc="yes",
                batch_size=min(32, len(arrays)),
                num_workers=0,
                verbose=False,
            )
        texts = [normalize_tamil_for_wer(h.text if hasattr(h, "text") else str(h)) for h in hyps]
        return -torch.tensor(
            [min(1.0, jiwer.wer(ref, h)) if h else 1.0 for h in texts]
        )
