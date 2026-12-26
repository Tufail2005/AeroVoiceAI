"""Tests for PCMWebSocketSerializer audio/control framing and validation."""

import json

import pytest
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TextFrame,
)

from app.voice.serializer import (
    AUDIO_CHANNELS,
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    PCMWebSocketSerializer,
    make_control_event,
)


@pytest.mark.asyncio
async def test_binary_pcm_deserialization() -> None:
    errors: list[tuple[str, str]] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        on_error=lambda code, msg: errors.append((code, msg)),
    )
    pcm = b"\x00\x01" * 320  # 640 bytes (20 ms @ 16 kHz mono PCM16)
    frames = await serializer.deserialize(pcm)

    assert len(frames) == 1
    assert isinstance(frames[0], InputAudioRawFrame)
    assert frames[0].audio == pcm
    assert frames[0].sample_rate == AUDIO_IN_SAMPLE_RATE
    assert frames[0].num_channels == AUDIO_CHANNELS
    assert errors == []


@pytest.mark.asyncio
async def test_binary_pcm_serialization_raw_no_wav_header() -> None:
    from app.voice.serializer import pack_audio_envelope, unpack_audio_envelope

    sent_bytes = 0

    def on_audio_sent(num_bytes: int) -> None:
        nonlocal sent_bytes
        sent_bytes += num_bytes

    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        on_audio_sent=on_audio_sent,
    )
    pcm = b"\x01\x02" * 240
    frame = OutputAudioRawFrame(
        audio=pcm,
        sample_rate=AUDIO_OUT_SAMPLE_RATE,
        num_channels=AUDIO_CHANNELS,
    )
    frame.metadata = {"generation_id": 7}
    payloads = await serializer.serialize(frame)

    assert len(payloads) == 1
    assert payloads[0] == pack_audio_envelope(7, pcm)
    gen_id, decoded_pcm = unpack_audio_envelope(payloads[0])
    assert gen_id == 7
    assert decoded_pcm == pcm
    assert not decoded_pcm.startswith(b"RIFF")
    assert sent_bytes == len(pcm)


@pytest.mark.asyncio
async def test_unattributed_and_cancelled_audio_dropped_at_serializer() -> None:
    stale: list[tuple[int | None, int, str]] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        is_generation_valid=lambda gid: gid == 2,
        on_stale_audio=lambda gid, nb, reason: stale.append((gid, nb, reason)),
    )
    pcm = b"\x01\x02" * 100

    untagged = OutputAudioRawFrame(
        audio=pcm,
        sample_rate=AUDIO_OUT_SAMPLE_RATE,
        num_channels=AUDIO_CHANNELS,
    )
    assert await serializer.serialize(untagged) == []
    assert stale[-1][2] == "missing_generation_id"

    cancelled = OutputAudioRawFrame(
        audio=pcm,
        sample_rate=AUDIO_OUT_SAMPLE_RATE,
        num_channels=AUDIO_CHANNELS,
    )
    cancelled.metadata = {"generation_id": 1}
    assert await serializer.serialize(cancelled) == []
    assert stale[-1] == (1, len(pcm), "cancelled_generation")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_payload,expected_code",
    [
        (b"", "invalid_audio"),
        (b"\x00\x01\x02", "invalid_audio"),
    ],
)
async def test_invalid_pcm_payload_rejected(bad_payload: bytes, expected_code: str) -> None:
    errors: list[tuple[str, str]] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        on_error=lambda code, msg: errors.append((code, msg)),
    )
    frames = await serializer.deserialize(bad_payload)
    assert frames == []
    assert len(errors) == 1
    assert errors[0][0] == expected_code


@pytest.mark.asyncio
async def test_oversized_message_rejected() -> None:
    errors: list[tuple[str, str]] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        max_message_bytes=128,
        on_error=lambda code, msg: errors.append((code, msg)),
    )
    assert await serializer.deserialize(b"\x00" * 130) == []
    assert errors[-1][0] == "message_too_large"

    assert await serializer.deserialize('{"type":"end_session","pad":"' + "a" * 200 + '"}') == []
    assert errors[-1][0] == "message_too_large"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_text,expected_code",
    [
        ("{not-json", "invalid_json"),
        ('["array"]', "invalid_message"),
        ('{"type":"unknown_event"}', "unsupported_message"),
    ],
)
async def test_malformed_and_unsupported_json_rejected(
    bad_text: str, expected_code: str
) -> None:
    errors: list[tuple[str, str]] = []
    serializer = PCMWebSocketSerializer(
        session_id="sess-1",
        on_error=lambda code, msg: errors.append((code, msg)),
    )
    assert await serializer.deserialize(bad_text) == []
    assert len(errors) == 1
    assert errors[0][0] == expected_code


@pytest.mark.asyncio
async def test_end_session_control_event_deserializes_to_end_frame() -> None:
    serializer = PCMWebSocketSerializer(session_id="sess-1")
    frames = await serializer.deserialize('{"type":"end_session"}')
    assert len(frames) == 1
    assert isinstance(frames[0], EndFrame)


@pytest.mark.asyncio
async def test_end_session_callback_avoids_end_frame_hang() -> None:
    called = False

    def on_end() -> None:
        nonlocal called
        called = True

    serializer = PCMWebSocketSerializer(session_id="sess-1", on_end_session=on_end)
    frames = await serializer.deserialize('{"type":"end_session"}')
    assert frames == []
    assert called is True


@pytest.mark.asyncio
async def test_control_event_serialization_and_internal_frame_suppression() -> None:
    serializer = PCMWebSocketSerializer(session_id="sess-1")
    event = make_control_event(
        "transcript",
        session_id="sess-1",
        turn_id=2,
        role="user",
        text="Hello",
        is_final=True,
    )
    out = await serializer.serialize(OutputTransportMessageUrgentFrame(message=event))
    assert len(out) == 1
    assert json.loads(out[0]) == event

    # Non-allowlisted event dicts and internal frames are never exposed.
    assert await serializer.serialize(
        OutputTransportMessageFrame(message={"type": "internal_debug"})
    ) == []
    assert await serializer.serialize(StartFrame()) == []
    assert await serializer.serialize(TextFrame(text="internal")) == []
