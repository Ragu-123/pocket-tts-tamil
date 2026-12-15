"""Data loading: jsonl manifests of single utterances (moshi-finetune style).

Each line is {"path": ..., "duration": ..., "transcript": ...}. One sample =
one utterance (cropped to max_duration_sec) + its transcript tokens + a voice
prompt (a random window elsewhere in the same file). Lines are sharded across
ranks by line index.
"""

import io
import logging
import threading
from collections import OrderedDict

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
import soundfile as sf
import sphn
import torch

from pocket_tts.data.audio_utils import convert_audio

logger = logging.getLogger(__name__)

_PQ_CACHE_MAX = 24
_PQ_CACHE: OrderedDict[str, list[bytes]] = OrderedDict()
_PQ_CACHE_LOCK = threading.Lock()
_PQ_LOAD_LOCKS: dict[str, threading.Lock] = {}
_PQ_LOAD_LOCKS_GUARD = threading.Lock()


def _get_parquet_audio_bytes(pq_path: str, row_idx: int) -> bytes:
    """Thread-safe LRU cache of Parquet `audio` column bytes (avoids 192 GB disk extraction)."""
    with _PQ_CACHE_LOCK:
        cached = _PQ_CACHE.get(pq_path)
        if cached is not None:
            _PQ_CACHE.move_to_end(pq_path)
            return cached[row_idx]

    with _PQ_LOAD_LOCKS_GUARD:
        lock = _PQ_LOAD_LOCKS.setdefault(pq_path, threading.Lock())

    with lock:
        with _PQ_CACHE_LOCK:
            cached = _PQ_CACHE.get(pq_path)
            if cached is not None:
                _PQ_CACHE.move_to_end(pq_path)
                return cached[row_idx]

        tab = pq.read_table(pq_path, columns=["audio"])
        rows = [a["bytes"] if a else b"" for a in tab["audio"].to_pylist()]
        with _PQ_CACHE_LOCK:
            _PQ_CACHE[pq_path] = rows
            _PQ_CACHE.move_to_end(pq_path)
            while len(_PQ_CACHE) > _PQ_CACHE_MAX:
                _PQ_CACHE.popitem(last=False)
        return rows[row_idx]


def _load_window_parquet(
    pq_uri: str, start_sec: float, duration_sec: float, sample_rate: int
) -> npt.NDArray[np.float32]:
    pq_path, row_s = pq_uri[len("parquet://") :].rsplit("#", 1)
    raw = _get_parquet_audio_bytes(pq_path, int(row_s))
    with sf.SoundFile(io.BytesIO(raw)) as f:
        sr = int(f.samplerate)
        start_frame = max(0, int(round(start_sec * sr)))
        if start_frame > 0 and start_frame < len(f):
            f.seek(start_frame)
        n_frames = max(1, int(round(duration_sec * sr))) if duration_sec > 0 else -1
        wav = f.read(frames=n_frames, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)  # mono
    if sr != sample_rate:
        resampled = convert_audio(torch.from_numpy(wav)[None], sr, int(sample_rate), 1)
        wav = resampled[0].numpy()
    return wav


def _load_window(
    path: str, start_sec: float, duration_sec: float, sample_rate: int
) -> npt.NDArray[np.float32]:
    if path.startswith("parquet://"):
        return _load_window_parquet(path, start_sec, duration_sec, sample_rate)
    wav, sr = sphn.read(path, start_sec=start_sec, duration_sec=duration_sec)
    wav = wav.mean(axis=0)  # mono
    if sr != sample_rate:
        resampled = convert_audio(torch.from_numpy(wav)[None], int(sr), int(sample_rate), 1)
        wav = resampled[0].numpy()
    return wav
