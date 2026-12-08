# DeskBuddy server

Standalone Render WebSocket backend for the DeskBuddy ESP32 device.

It receives PCM audio over WebSocket, transcribes it with OpenAI, generates a reply with Anthropic, synthesizes speech with OpenAI, and streams the response back to the ESP32.

Required Render environment variables: `GEMINI_CHAT_API_KEY`, `GEMINI_AUDIO_API_KEY`, and `DEVICE_TOKEN`.
