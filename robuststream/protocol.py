from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np


class ProtocolError(ValueError):
    pass


@dataclass
class StreamProtocolV2:
    sample_rate: int = 48_000
    channels: int = 1
    max_chunk_samples: int = 48_000
    expected_sequence: int = 0
    last_timestamp_us: int | None = None

    VERSION = 2
    HEADER = struct.Struct("<QQ")

    def decode(self, payload: bytes) -> tuple[int, int, np.ndarray]:
        if len(payload) < self.HEADER.size:
            raise ProtocolError("chunk header is incomplete")
        sequence, timestamp_us = self.HEADER.unpack_from(payload)
        raw = payload[self.HEADER.size:]
        if len(raw) % 4:
            raise ProtocolError("audio payload is not float32 aligned")
        audio = np.frombuffer(raw, dtype="<f4")
        if audio.size == 0 or audio.size > self.max_chunk_samples:
            raise ProtocolError("chunk size exceeds protocol limit")
        if not np.isfinite(audio).all():
            raise ProtocolError("audio contains NaN or Inf")
        if sequence < self.expected_sequence:
            raise ProtocolError("duplicate or out-of-order sequence number")
        if sequence > self.expected_sequence:
            raise ProtocolError(f"missing sequence {self.expected_sequence}")
        if self.last_timestamp_us is not None and timestamp_us <= self.last_timestamp_us:
            raise ProtocolError("timestamp must increase")
        self.expected_sequence += 1
        self.last_timestamp_us = timestamp_us
        return sequence, timestamp_us, np.ascontiguousarray(audio)

    def reset(self) -> None:
        self.expected_sequence = 0
        self.last_timestamp_us = None

    @classmethod
    def encode(cls, sequence: int, timestamp_us: int, audio: np.ndarray) -> bytes:
        values = np.asarray(audio, dtype="<f4")
        return cls.HEADER.pack(sequence, timestamp_us) + values.tobytes()
