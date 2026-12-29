"""Lightweight, bounded, privacy-safe audio stream diagnostics.

Aggregates per-frame PCM16 statistics in constant memory using the Python
standard library (``array``, ``math``, ``time``). Never stores, logs, or
transmits raw audio samples.
"""

from __future__ import annotations

import array
import math
import sys
import time
from dataclasses import dataclass

from app.voice.protocol import AUDIO_CHANNELS, AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE

# 16-bit signed PCM clipping threshold (~99.9% of full scale).
_CLIP_THRESHOLD = 32735
# Frame RMS threshold below which a 20 ms frame is considered silence (~-50 dBFS).
_SILENCE_RMS_THRESHOLD = 0.003
# Expected 20 ms frame cadence for 16 kHz mono PCM16 (320 samples / 640 bytes).
_EXPECTED_FRAME_MS = 20.0


@dataclass(slots=True)
class AudioStreamDiagnostics:
    """Aggregates inbound PCM16 audio quality and arrival-timing metrics per session."""

    input_sample_rate: int = AUDIO_IN_SAMPLE_RATE
    output_sample_rate: int = AUDIO_OUT_SAMPLE_RATE
    channel_count: int = AUDIO_CHANNELS
    expected_frame_bytes: int = 640
    enabled: bool = True

    frame_count: int = 0
    bytes_received: int = 0
    dropped_frames: int = 0
    queue_depth_max: int = 0
    sample_count: int = 0
    clipped_samples: int = 0
    silent_frames: int = 0
    _sum_sq: float = 0.0
    _peak_abs: int = 0
    _first_frame_at: float | None = None
    _last_frame_at: float | None = None
    _jitter_sum_ms: float = 0.0
    _jitter_max_ms: float = 0.0
    _jitter_count: int = 0
    _estimated_missing_frames: int = 0
    _invalid_frame_count: int = 0

    def record_frame(
        self,
        pcm: bytes,
        *,
        sample_rate: int | None = None,
        queue_depth: int | None = None,
        now: float | None = None,
    ) -> None:
        """Record one inbound little-endian PCM16 frame with O(N) stdlib math."""
        if not self.enabled or not pcm:
            return
        ts = time.monotonic() if now is None else now
        if sample_rate is not None and sample_rate > 0:
            self.input_sample_rate = sample_rate

        self.frame_count += 1
        self.bytes_received += len(pcm)

        if self._first_frame_at is None:
            self._first_frame_at = ts
        elif self._last_frame_at is not None:
            delta_ms = max(0.0, (ts - self._last_frame_at) * 1000.0)
            jitter = abs(delta_ms - _EXPECTED_FRAME_MS)
            self._jitter_sum_ms += jitter
            if jitter > self._jitter_max_ms:
                self._jitter_max_ms = jitter
            self._jitter_count += 1
            if delta_ms > (_EXPECTED_FRAME_MS * 1.75):
                gap_frames = int(round(delta_ms / _EXPECTED_FRAME_MS)) - 1
                if gap_frames > 0:
                    self._estimated_missing_frames += gap_frames
        self._last_frame_at = ts

        if queue_depth is not None and queue_depth > self.queue_depth_max:
            self.queue_depth_max = queue_depth

        if len(pcm) % 2 != 0:
            self._invalid_frame_count += 1
            return

        samples = array.array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()

        n = len(samples)
        if n == 0:
            return

        frame_sum_sq = 0.0
        frame_peak = 0
        frame_clipped = 0
        for s in samples:
            abs_s = -s if s < 0 else s
            if abs_s > frame_peak:
                frame_peak = abs_s
            if abs_s >= _CLIP_THRESHOLD:
                frame_clipped += 1
            frame_sum_sq += s * s

        self.sample_count += n
        self.clipped_samples += frame_clipped
        self._sum_sq += frame_sum_sq
        if frame_peak > self._peak_abs:
            self._peak_abs = frame_peak

        frame_rms = math.sqrt(frame_sum_sq / n) / 32768.0
        if frame_rms < _SILENCE_RMS_THRESHOLD:
            self.silent_frames += 1

    def record_drop(self, count: int = 1) -> None:
        if count > 0:
            self.dropped_frames += count

    def summary(self) -> dict[str, int | float]:
        """Return a bounded, non-sensitive summary dictionary for session logs."""
        expected_duration_ms = (
            round((self.sample_count / self.input_sample_rate) * 1000.0, 2)
            if self.input_sample_rate > 0 and self.sample_count > 0
            else 0.0
        )
        actual_duration_ms = (
            round(max(0.0, (self._last_frame_at - self._first_frame_at) * 1000.0), 2)
            if self._first_frame_at is not None and self._last_frame_at is not None
            else 0.0
        )
        rms_level = (
            round(math.sqrt(self._sum_sq / self.sample_count) / 32768.0, 5)
            if self.sample_count > 0
            else 0.0
        )
        peak_level = round(self._peak_abs / 32768.0, 5)
        clipped_ratio = (
            round(self.clipped_samples / self.sample_count, 6)
            if self.sample_count > 0
            else 0.0
        )
        silence_ratio = (
            round(self.silent_frames / self.frame_count, 4)
            if self.frame_count > 0
            else 0.0
        )
        jitter_avg_ms = (
            round(self._jitter_sum_ms / self._jitter_count, 2)
            if self._jitter_count > 0
            else 0.0
        )
        return {
            "input_sample_rate": self.input_sample_rate,
            "output_sample_rate": self.output_sample_rate,
            "channel_count": self.channel_count,
            "frame_count": self.frame_count,
            "bytes_received": self.bytes_received,
            "expected_duration_ms": expected_duration_ms,
            "actual_duration_ms": actual_duration_ms,
            "frame_jitter_avg_ms": jitter_avg_ms,
            "frame_jitter_max_ms": round(self._jitter_max_ms, 2),
            "estimated_missing_frames": self._estimated_missing_frames,
            "dropped_frames": self.dropped_frames,
            "invalid_frames": self._invalid_frame_count,
            "queue_depth_max": self.queue_depth_max,
            "clipped_sample_ratio": clipped_ratio,
            "rms_level": rms_level,
            "peak_level": peak_level,
            "silence_ratio": silence_ratio,
        }
