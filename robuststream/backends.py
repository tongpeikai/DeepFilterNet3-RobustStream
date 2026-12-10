from __future__ import annotations

import threading
from io import BytesIO
from pathlib import Path

import numpy as np
import torch


class IdentityProcessor:
    """Deterministic processor used by engine tests and transport diagnostics."""

    sample_rate = 48_000

    def process(self, samples: np.ndarray) -> np.ndarray:
        return samples.copy()

    def flush(self) -> np.ndarray:
        return np.empty(0, dtype=np.float32)

    def reset(self) -> None:
        return None


class Df3ContextProcessor:
    """Bounded-history DF3 adapter for arbitrary input chunks.

    The upstream PyTorch graph does not expose recurrent hidden states. This adapter
    reconstructs them from a bounded waveform context and returns only the new tail.
    It is intentionally named as a context adapter, not an exact recurrent backend.
    """

    sample_rate = 48_000

    def __init__(
        self,
        model: torch.nn.Module,
        model_dir: str | Path,
        model_lock: threading.Lock,
        *,
        context_samples: int = 48_000,
    ):
        from df.model import ModelParams
        from libdf import DF

        if context_samples < 960:
            raise ValueError("context_samples must cover at least one FFT window")
        self.model = model
        self.model_dir = str(model_dir)
        self.model_lock = model_lock
        self.context_samples = context_samples
        self._history = np.empty(0, dtype=np.float32)
        params = ModelParams()
        # Each session owns DSP normalization and overlap-add state. The neural
        # weights remain shared and are never reloaded per session or per chunk.
        self.df_state = DF(
            sr=params.sr,
            fft_size=params.fft_size,
            hop_size=params.hop_size,
            nb_bands=params.nb_erb,
            min_nb_erb_freqs=params.min_nb_freqs,
        )

    def process(self, samples: np.ndarray) -> np.ndarray:
        from df.enhance import enhance

        samples = np.asarray(samples, dtype=np.float32)
        joined = np.concatenate((self._history, samples))
        audio = torch.from_numpy(joined[None, :])
        # The model is read-only, but a lock avoids CPU thread oversubscription and
        # protects upstream modules that were not documented as re-entrant.
        with self.model_lock, torch.inference_mode():
            enhanced = enhance(self.model, self.df_state, audio, pad=True)
        output = enhanced[0, -samples.size :].cpu().numpy().astype(np.float32, copy=True)
        self._history = joined[-self.context_samples :].copy()
        return output

    def flush(self) -> np.ndarray:
        return np.empty(0, dtype=np.float32)

    def reset(self) -> None:
        self._history = np.empty(0, dtype=np.float32)
        self.df_state.reset()


class Df3ContextFactory:
    """Loads DF3 once and creates session-isolated bounded-history processors."""

    def __init__(self, model_dir: str | Path, *, context_samples: int = 48_000):
        from df.enhance import init_df

        self.model_dir = Path(model_dir)
        self.context_samples = context_samples
        self.model, state, _, self.epoch = init_df(
            str(self.model_dir), log_file=None, log_level="ERROR"
        )
        del state
        self.model.eval()
        self._lock = threading.Lock()

    def __call__(self) -> Df3ContextProcessor:
        return Df3ContextProcessor(
            self.model,
            self.model_dir,
            self._lock,
            context_samples=self.context_samples,
        )


class OfflineDf3Enhancer:
    """Exact upstream offline DF3 enhancement with one shared model load."""

    sample_rate = 48_000
    backend_name = "pytorch-df3-offline"

    def __init__(self, model_dir: str | Path):
        from df.enhance import init_df

        self.model, self._state, _, self.epoch = init_df(
            str(model_dir), log_file=None, log_level="ERROR"
        )
        self.model.eval()
        self._lock = threading.Lock()

    def enhance(self, samples: np.ndarray) -> np.ndarray:
        from df.enhance import enhance

        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("audio must be finite mono samples")
        with self._lock, torch.inference_mode():
            output = enhance(
                self.model, self._state, torch.from_numpy(audio[None, :]), pad=True
            )
        return output[0].cpu().numpy().astype(np.float32, copy=True)
