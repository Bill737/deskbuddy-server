"""
桌寶 DeskBuddy 伺服器（部署在 Render）
收 ESP32 錄音 -> 語音轉文字 -> Claude 回答 -> 語音合成 -> 送回 ESP32

環境變數（在 Render 的 Environment 頁設定，不要寫進程式）：
  ANTHROPIC_API_KEY  Claude API 金鑰
  OPENAI_API_KEY     語音轉文字與語音合成用
  DEVICE_TOKEN       ESP32 連線用的密碼，要和韌體 app.h 的 DEVICE_TOKEN 一樣
可選：
  CLAUDE_MODEL（預設 claude-sonnet-5-5）、STT_MODEL、TTS_MODEL、TTS_VOICE
"""
import asyncio
import io
import os
import wave
from http import HTTPStatus

import numpy as np
from anthropic import Anthropic
from openai import OpenAI
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8765"))         # Render 會用 PORT 環境變數指定埠號
TOKEN = os.environ.get("DEVICE_TOKEN", "")

SAMPLE_RATE = 16000
MIN_BYTES = int(SAMPLE_RATE * 2 * 0.4)             # 少於 0.4 秒的聲音（拍手、雜音）直接忽略
MAX_BYTES = SAMPLE_RATE * 2 * 15                   # 一句話最多收 15 秒
SEND_CHUNK = 2048

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
STT_MODEL = os.environ.get("STT_MODEL", "gpt-4o-mini-transcribe")
TTS_MODEL = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.environ.get("TTS_VOICE", "alloy")

SYSTEM = (
    "你是放在桌上的小機器人「桌寶」，個性親切活潑。"
    "用繁體中文口語回答，一到兩句話，不要用表情符號、條列或 Markdown。"
    "輸出格式：第一行只寫情緒標籤，必須是 happy、sad、normal 其中一個；"
    "第二行開始才是要說出口的話。"
)

claude = Anthropic()
oai = OpenAI()


def pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def transcribe(pcm: bytes) -> str:
    resp = oai.audio.transcriptions.create(
        model=STT_MODEL,
        file=("speech.wav", pcm_to_wav(pcm)),
        language="zh",
        prompt="以下是繁體中文的句子。",
    )
    return resp.text.strip()


def ask_claude(history: list, text: str) -> tuple[str, str]:
    history.append({"role": "user", "content": text})
    resp = claude.messages.create(
        model=CLAUDE_MODEL, max_tokens=300, system=SYSTEM, messages=history[-12:],
    )
    reply = resp.content[0].text.strip()
    history.append({"role": "assistant", "content": reply})
    first, _, rest = reply.partition("\n")
    if first.strip().lower() in ("happy", "sad", "normal"):
        return first.strip().lower(), rest.strip()
    return "normal", reply                          # 模型沒照格式時的備案


def synthesize(text: str) -> bytes:
    """文字 -> 24 kHz PCM16（OpenAI 的 pcm 格式）-> 重新取樣成 16 kHz 單聲道"""
    resp = oai.audio.speech.create(
        model=TTS_MODEL, voice=TTS_VOICE, input=text, response_format="pcm",
    )
    x = np.frombuffer(resp.content, dtype=np.int16).astype(np.float32)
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
    emotion, reply = await asyncio.to_thread(ask_claude, history, text)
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
                except Exception as e:                      # API 出錯時別讓連線斷掉
                    print("處理失敗：", e, flush=True)
                    await ws.send("DONE")
    except ConnectionClosed:
        pass
    print("裝置已斷線", flush=True)


async def process_request(connection, request):
    """一般 HTTP 請求：/healthz 給 Render 檢查；WebSocket 連線要帶正確的密碼"""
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
