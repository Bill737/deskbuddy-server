import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("GEMINI_CHAT_API_KEY", "test-chat-key")
os.environ.setdefault("GEMINI_AUDIO_API_KEY", "test-audio-key")
os.environ.setdefault("DEVICE_TOKEN", "test-device-token")

spec = importlib.util.spec_from_file_location("deskbuddy_server", Path(__file__).with_name("server.py"))
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_extracts_gemini_inline_audio():
    response = {
        "candidates": [{
            "content": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "AQID"}}]}
        }]
    }
    assert server.extract_gemini_audio(response) == b"\x01\x02\x03"


def test_builds_gemini_audio_request_with_inline_wav():
    body = server.build_gemini_audio_request(b"wav-bytes", "Transcribe this audio")
    assert body["contents"][0]["parts"][0]["text"] == "Transcribe this audio"
    audio = body["contents"][0]["parts"][1]["inline_data"]
    assert audio["mime_type"] == "audio/wav"
    assert audio["data"] == "d2F2LWJ5dGVz"
