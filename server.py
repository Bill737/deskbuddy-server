"""DeskBuddy Render server using separate Gemini chat and audio API keys."""
import asyncio
import base64
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import wave
from http import HTTPStatus

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8765"))
TOKEN = os.environ.get("DEVICE_TOKEN", "")
SAMPLE_RATE = 16000
MIN_BYTES = int(SAMPLE_RATE * 2 * 0.4)
MAX_BYTES = SAMPLE_RATE * 2 * 15
SEND_CHUNK = 2048

GEMINI_CHAT_KEY = os.environ.get("GEMINI_CHAT_API_KEY", "")
GEMINI_AUDIO_KEY = os.environ.get("GEMINI_AUDIO_API_KEY", "")
CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
STT_MODEL = os.environ.get("GEMINI_STT_MODEL", "gemini-3.5-transcribe")
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
TTS_VOICE = os.environ.get("GEMINI_TTS_VOICE", "Kore")
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SYSTEM = (
    "你是放在桌上的小機器人「桌寶」，個性親切活潑。"
    "用繁體中文口語回答，一到兩句話，不要用表情符號、條列或 Markdown。"
    "輸出格式：第一行只寫情緒標籤，必須是 happy、sad、normal 其中一個；"
    "第二行開始才是要說出口的話。"
)


def pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return buf.getvalue()


def build_gemini_audio_request(audio: bytes, prompt: str) -> dict:
    return {"contents": [{"role": "user", "parts": [
        {"text": prompt},
        {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(audio).decode("ascii")}},
    ]}], "generationConfig": {"temperature": 0}}


def extract_gemini_text(response: dict) -> str:
    parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise RuntimeError(f"Gemini returned no text: {response}")
    return text


def extract_gemini_audio(response: dict) -> bytes:
    parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    for part in parts:
        inline = part.get("inlineData") or part.get("inline_data")
        if inline and inline.get("data"):
            return base64.b64decode(inline["data"])
    raise RuntimeError(f"Gemini returned no audio: {response}")


def gemini_request(api_key: str, model: str, body: dict) -> dict:
    if not api_key:
        raise RuntimeError(f"Missing Gemini API key for model {model}")
    url = GEMINI_ENDPOINT.format(model=model) + "?key=" + urllib.parse.quote(api_key)
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc


def transcribe(pcm: bytes) -> str:
    body = build_gemini_audio_request(pcm_to_wav(pcm), "請將這段音訊完整轉成繁體中文文字，只輸出轉錄內容，不要解釋。")
    return extract_gemini_text(gemini_request(GEMINI_AUDIO_KEY, STT_MODEL, body))


def ask_gemini(history: list, text: str) -> tuple[str, str]:
    history.append({"role": "user", "parts": [{"text": text}]})
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": history[-12:],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 300}}
    reply = extract_gemini_text(gemini_request(GEMINI_CHAT_KEY, CHAT_MODEL, body))
    history.append({"role": "model", "parts": [{"text": reply}]})
    first, _, rest = reply.partition("\n")
    if first.strip().lower() in ("happy", "sad", "normal"):
        return first.strip().lower(), rest.strip()
    return "normal", reply


def synthesize(text: str) -> bytes:
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": TTS_VOICE}}}}}
    pcm24 = extract_gemini_audio(gemini_request(GEMINI_AUDIO_KEY, TTS_MODEL, body))
    x = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32)
    if len(x) == 0:
        raise RuntimeError("Gemini TTS returned empty PCM")
    n_out = int(len(x) * 2 / 3)
    y = np.interp(np.arange(n_out) * 1.5, np.arange(len(x)), x)
    return y.astype(np.int16).tobytes()


async def handle_utterance(ws, history: list, audio: bytes):
    if len(audio) < MIN_BYTES:
        await ws.send("DONE")
        return
    text = await asyncio.to_thread(transcribe, audio)
    print("你說：", text, flush=True)
    if not text:
        await ws.send("DONE")
        return
    emotion, reply = await asyncio.to_thread(ask_gemini, history, text)
    print(f"桌寶（{emotion}）：", reply, flush=True)
    pcm = await asyncio.to_thread(synthesize, reply)
    await ws.send(f"E:{emotion}")
    for i in range(0, len(pcm), SEND_CHUNK):
        await ws.send(pcm[i:i + SEND_CHUNK])
    await ws.send("DONE")


async def handler(ws):
    print("裝置已連線", flush=True)
    audio = bytearray()
    history: list = []
    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                if len(audio) < MAX_BYTES:
                    audio += msg
            elif msg == "END":
                data, audio = bytes(audio), bytearray()
                try:
                    await handle_utterance(ws, history, data)
                except Exception as exc:
                    print("處理失敗：", exc, flush=True)
                    await ws.send("DONE")
    except ConnectionClosed:
        pass
    print("裝置已斷線", flush=True)


async def process_request(connection, request):
    if request.path == "/healthz":
        return connection.respond(HTTPStatus.OK, "ok\n")
    if request.headers.get("Authorization") != f"Bearer {TOKEN}":
        return connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized\n")
    return None


async def main():
    if not TOKEN:
        raise SystemExit("請先設定環境變數 DEVICE_TOKEN")
    async with serve(handler, HOST, PORT, process_request=process_request, max_size=None):
        print(f"伺服器啟動，埠號 {PORT}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
