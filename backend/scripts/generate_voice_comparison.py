"""Generate identical short Deepgram Aura-2 voice comparison WAV samples.

Saves 24 kHz mono PCM16 WAV files under:
    backend/.artifacts/audio/voice-comparison/

Usage (from backend/):
    uv run python scripts/generate_voice_comparison.py
"""

from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings

VOICES = (
    "aura-2-vesta-en",
    "aura-2-andromeda-en",
    "aura-2-thalia-en",
)

SAMPLE_TEXT = (
    "Hi, I can book Dr. Rao for tomorrow at 3 PM. "
    "The cleaning costs 1,500 rupees. Should I go ahead under Tufail?"
)

OUT_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "audio" / "voice-comparison"
SAMPLE_RATE = 24000


def _write_wav(path: Path, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)


async def main() -> None:
    settings = get_settings()
    if not settings.deepgram_api_key or not settings.deepgram_api_key.get_secret_value().strip():
        raise SystemExit("DEEPGRAM_API_KEY is not configured.")
    dg_key = settings.deepgram_api_key.get_secret_value().strip()

    async with httpx.AsyncClient(timeout=20.0) as client:
        for voice in VOICES:
            url = (
                f"https://api.deepgram.com/v1/speak"
                f"?model={voice}&encoding=linear16&sample_rate={SAMPLE_RATE}&container=none"
            )
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Token {dg_key}",
                    "Content-Type": "application/json",
                },
                json={"text": SAMPLE_TEXT},
            )
            resp.raise_for_status()
            out_path = OUT_DIR / f"{voice}.wav"
            _write_wav(out_path, resp.content, SAMPLE_RATE)
            duration_s = len(resp.content) / (SAMPLE_RATE * 2)
            print(f"{voice}: {out_path} ({duration_s:.2f}s, {len(resp.content)} bytes)")


if __name__ == "__main__":
    asyncio.run(main())
