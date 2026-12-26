"""Manual backend-only live WebSocket smoke test for AeroVoiceAI Milestone 1.2.

Usage (requires running server on localhost:8000 and a 16 kHz mono PCM16 WAV file):
    uv run python scripts/smoke_voice.py --wav tests/fixtures/audio/turn1_en.wav --output .artifacts/audio/reply_24k.wav
"""

import argparse
import asyncio
import audioop
import json
import struct
import time
import urllib.request
import wave
from pathlib import Path

import websockets

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
AUDIO_HEADER_BYTES = 4
AUDIO_FRAMING = "gen_id_u32_be_pcm16"
CHUNK_MS = 20
CHUNK_SAMPLES = INPUT_SAMPLE_RATE * CHUNK_MS // 1000
CHUNK_BYTES = CHUNK_SAMPLES * 2  # 640 bytes


def unpack_framed_pcm(payload: bytes) -> tuple[int, bytes]:
    if len(payload) < AUDIO_HEADER_BYTES:
        raise ValueError("Outbound audio frame shorter than 4-byte generation header")
    (gen_id,) = struct.unpack(">I", payload[:AUDIO_HEADER_BYTES])
    if gen_id <= 0:
        raise ValueError(f"Invalid generation_id in audio header: {gen_id}")
    pcm = payload[AUDIO_HEADER_BYTES:]
    if len(pcm) % 2 != 0:
        raise ValueError("PCM16 payload must have even byte length")
    return gen_id, pcm


def load_pcm16_16khz_mono(path: Path) -> bytes:
    """Read a WAV file and convert to 16 kHz mono PCM16 LE if needed."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        frames = audioop.lin2lin(frames, sample_width, 2)
    if channels == 2:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    elif channels != 1:
        raise ValueError(f"Unsupported channel count: {channels}")
    if sample_rate != INPUT_SAMPLE_RATE:
        frames, _ = audioop.ratecv(frames, 2, 1, sample_rate, INPUT_SAMPLE_RATE, None)
    return frames


def save_pcm16_wav(path: Path, pcm: bytes, sample_rate: int = OUTPUT_SAMPLE_RATE) -> None:
    """Save raw PCM16 LE mono bytes to a playable WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def check_health(health_url: str) -> dict[str, object]:
    with urllib.request.urlopen(health_url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def send_utterance(ws: websockets.ClientConnection, pcm: bytes, trailing_silence_secs: float) -> float:
    """Stream PCM audio in real-time 20 ms chunks plus trailing silence."""
    for offset in range(0, len(pcm), CHUNK_BYTES):
        chunk = pcm[offset : offset + CHUNK_BYTES]
        if len(chunk) % 2 != 0:
            chunk = chunk[:-1]
        if chunk:
            await ws.send(chunk)
        await asyncio.sleep(CHUNK_MS / 1000.0)

    speech_end_at = time.perf_counter()
    silence_chunks = int(trailing_silence_secs * 1000 / CHUNK_MS)
    silence = b"\x00" * CHUNK_BYTES
    for _ in range(silence_chunks):
        await ws.send(silence)
        await asyncio.sleep(CHUNK_MS / 1000.0)
    return speech_end_at


async def run_smoke(args: argparse.Namespace) -> None:
    import os

    access_token = (args.access_token or os.getenv("SMOKE_ACCESS_TOKEN", "")).strip()
    agent_id = (args.agent_id or os.getenv("SMOKE_AGENT_ID", "")).strip()
    if not access_token or not agent_id:
        raise SystemExit(
            "Authenticated /ws requires --access-token (or SMOKE_ACCESS_TOKEN) and --agent-id (or SMOKE_AGENT_ID)."
        )

    pcm1 = load_pcm16_16khz_mono(Path(args.wav))
    pcm2 = load_pcm16_16khz_mono(Path(args.wav2)) if args.wav2 else None

    print("Health before:", check_health(args.health_url))
    turn_audio: list[bytearray] = [bytearray()]
    turn_completed = asyncio.Event()
    session_ready = asyncio.Event()
    first_audio_at: float | None = None
    embedded_riff_found = False

    async with websockets.connect(args.ws_url, origin=args.origin) as ws:
        # Never log access_token.
        await ws.send(
            json.dumps(
                {
                    "type": "authenticate",
                    "access_token": access_token,
                    "agent_id": agent_id,
                }
            )
        )
        async def reader() -> None:
            nonlocal first_audio_at, embedded_riff_found
            try:
                async for message in ws:
                    if isinstance(message, bytes):
                        gen_id, pcm = unpack_framed_pcm(message)
                        if first_audio_at is None:
                            first_audio_at = time.perf_counter()
                            print(f"First framed audio chunk: generation_id={gen_id}, pcm_bytes={len(pcm)}")
                        if b"RIFF" in pcm[:12]:
                            embedded_riff_found = True
                        turn_audio[-1].extend(pcm)
                    else:
                        event = json.loads(message)
                        print("EVENT:", event)
                        if event.get("type") == "session_ready":
                            framing = event.get("audio_framing")
                            if framing is not None and framing != AUDIO_FRAMING:
                                raise ValueError(f"Unsupported audio_framing: {framing}")
                            session_ready.set()
                        elif event.get("type") == "turn_completed":
                            gen_id = event.get("generation_id")
                            if isinstance(gen_id, int) and gen_id > 0:
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "playback_completed",
                                            "generation_id": gen_id,
                                        }
                                    )
                                )
                            turn_completed.set()
            except websockets.ConnectionClosed:
                pass

        read_task = asyncio.create_task(reader())
        await asyncio.wait_for(session_ready.wait(), timeout=args.ready_timeout)
        print("Health during:", check_health(args.health_url))

        sent_at = await send_utterance(ws, pcm1, args.trailing_silence)
        await asyncio.wait_for(turn_completed.wait(), timeout=20)
        if first_audio_at is not None:
            print(f"Turn 1 approx client first-audio after utterance send: {(first_audio_at - sent_at) * 1000:.1f} ms")

        if pcm2 is not None:
            turn_audio.append(bytearray())
            turn_completed.clear()
            first_audio_at = None
            sent_at = await send_utterance(ws, pcm2, args.trailing_silence)
            await asyncio.wait_for(turn_completed.wait(), timeout=20)
            if first_audio_at is not None:
                print(f"Turn 2 approx client first-audio after utterance send: {(first_audio_at - sent_at) * 1000:.1f} ms")

        await ws.send(json.dumps({"type": "end_session"}))
        await asyncio.wait_for(read_task, timeout=10)

    out_path = Path(args.output)
    combined = bytearray()
    for idx, buf in enumerate(turn_audio, start=1):
        combined.extend(buf)
        if buf and len(turn_audio) > 1:
            per_turn_path = out_path.with_name(f"{out_path.stem}_turn{idx}{out_path.suffix}")
            save_pcm16_wav(per_turn_path, bytes(buf))
            dur = len(buf) / (OUTPUT_SAMPLE_RATE * 2)
            print(f"Turn {idx} saved: {len(buf)} bytes ({dur:.2f}s) -> {per_turn_path}")

    if combined:
        save_pcm16_wav(out_path, bytes(combined))
        dur = len(combined) / (OUTPUT_SAMPLE_RATE * 2)
        print(f"Saved {len(combined)} bytes ({dur:.2f}s) of 24 kHz PCM16 audio to {out_path}")
        print(f"Embedded RIFF header detected: {embedded_riff_found}")
    else:
        print("WARNING: No assistant audio received.")

    print("Health after:", check_health(args.health_url))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backend-only WebSocket voice smoke test.")
    parser.add_argument("--ws-url", default="ws://localhost:8000/ws")
    parser.add_argument("--health-url", default="http://localhost:8000/health")
    parser.add_argument("--origin", default="http://localhost:3000")
    parser.add_argument("--access-token", default="", help="Supabase access token (or SMOKE_ACCESS_TOKEN env)")
    parser.add_argument("--agent-id", default="", help="Authorized agent UUID (or SMOKE_AGENT_ID env)")
    parser.add_argument("--wav", required=True, help="Path to spoken English WAV file")
    parser.add_argument("--wav2", help="Optional second utterance WAV file in same session")
    default_output = Path(__file__).resolve().parent.parent / ".artifacts" / "audio" / "reply_24k.wav"
    parser.add_argument("--output", default=str(default_output), help="Output WAV path")
    parser.add_argument("--trailing-silence", type=float, default=1.5)
    parser.add_argument("--ready-timeout", type=float, default=45.0, help="Seconds to wait for session_ready")
    asyncio.run(run_smoke(parser.parse_args()))


if __name__ == "__main__":
    main()
