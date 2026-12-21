# Voice Bot Pipeline: Vietnamese voice agent on one GPU

A real-time Vietnamese voice bot that listens, thinks and answers out loud. Speech-to-text,
the LLM call with function calling, and text-to-speech run in one server on a single GPU pod,
so there are no network hops between stages.

It is set up as a receptionist for a business: it answers questions about the company, checks
free appointment slots and books appointments by voice.

## How it works

```
Browser / client ── WebSocket (binary WAV) or HTTP ──► all_in_one_server.py (GPU pod)
                                                        ┌──────────────────────────────┐
  user speech ───────────────────────────────────────►  │ DeepFilterNet (optional)     │ noise suppression
                                                        │ Faster-Whisper large-v3      │ speech -> text
                                                        │ LLM + tools                  │ reply, tool calls
                                                        │   Groq llama-3.3-70b default │
                                                        │   or local Qwen / OpenAI     │
  bot voice   ◄───────────────────────────────────────  │ F5-TTS Vietnamese (ViVoice)  │ text -> speech
                                                        └──────────────────────────────┘
```

## Features

- **Streaming conversation over WebSocket:** the browser sends binary audio; the server sends
  the transcript, then speaks the reply sentence by sentence as the LLM streams, so the bot
  starts talking before the whole answer is ready.
- **Barge-in:** the client can send `{"type": "interrupt"}` to cut the bot off mid-sentence.
- **Function calling:** OpenAI-compatible tool schemas in `tools.py`:
  `get_company_info`, `check_schedule` and `book_appointment`, backed by an in-memory store with
  sample data that can be swapped for a real database. Company details come from environment
  variables.
- **Vietnamese text normalisation for TTS:** numbers, phone numbers, abbreviations and English
  words are rewritten so the voice reads them naturally.
- **Guards:** Whisper hallucination filter, low-SNR noise rejection, spoken mute and unmute
  commands, and a cap of 20 turns of history per HTTP request.
- **Optional backchannels:** short clips ("Dạ", "Vâng", "Để em xem") are synthesised at warm-up
  and can be played while the bot thinks (`BACKCHANNEL_PROB`, off by default).
- **Hot reload:** `POST /reload` reloads `handlers.py` while the models stay in GPU memory, so
  prompt and logic changes apply in seconds.
- **Quality metrics:** each call logs STT, LLM, TTS and end-to-end latency plus input SNR to
  `call_metrics.jsonl`. `GET /metrics/dashboard` summarises them and `POST /metrics/wer`
  computes word error rate.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Model and mode status |
| POST | `/chat` | One voice turn: audio in; transcript, reply and audio out |
| WS | `/ws` | Streaming voice conversation with barge-in |
| POST | `/stt` | Speech to text only |
| POST | `/tts/b64` | Text to speech only (`text`, optional `nfe_step`) |
| POST | `/reload` | Reload `handlers.py` without reloading models |
| GET | `/metrics/dashboard` | Latency and quality summary (`?last=100`) |
| POST | `/metrics/wer` | Word error rate for a `reference` and a `hypothesis` |

`POST /chat` request:

```json
{
  "audio_b64": "<base64 WAV>",
  "conversation": [{"role": "user", "content": "..."}]
}
```

Response (the numbers show the shape, they are not a benchmark):

```json
{
  "transcript": "what the user said",
  "response": "the bot's reply",
  "audio_b64": "<base64 WAV>",
  "sample_rate": 24000,
  "muted": false,
  "latency": {"stt": 0.3, "llm": 0.4, "tts": 0.7, "total": 1.4}
}
```

## Run it

The image targets a RunPod GPU pod (PyTorch base image, CUDA 12.4).

```bash
docker build -t voicebot-pipeline .
# On the pod, set GROQ_API_KEY (or LLM_MODE=local, or LLM_MODE=api with OPENAI_API_KEY)
bash start.sh   # installs missing deps, downloads F5-TTS, smoke-tests imports, serves on :5300
```

Browser test client:

```bash
POD_URL=https://<pod-id>-5300.proxy.runpod.net python3 voice_web.py
# open http://localhost:5050
```

### Main settings

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODE` | `groq` | `groq`, `local` (Qwen on the GPU) or `api` (OpenAI) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model used in Groq mode |
| `WHISPER_MODEL` | `large-v3` | Faster-Whisper model size |
| `ENABLE_DEEPFILTER` | `0` | `1` turns on DeepFilterNet noise suppression |
| `LLM_MAX_TOKENS` / `LLM_TEMPERATURE` | `200` / `0.5` | Reply length and style |
| `COMPANY_NAME`, `COMPANY_FIELD`, ... | sample company | What the bot says about the business |

## Project layout

```
all_in_one_server.py  # Model loading and Flask / WebSocket routes (not reloadable)
handlers.py           # STT, LLM agent loop, TTS, text normalisation (hot-reloadable)
tools.py              # Function-calling tools and their schemas
quality_metrics.py    # WER and per-call quality analysis
voice_web.py          # Browser test client
start.sh              # Pod start-up: deps, models, smoke test, server
```

## Version pins

`numpy` stays on 2.x and `scipy` on 1.13 or later so F5-TTS and Faster-Whisper share one ABI
(`constraints.txt`). F5-TTS is installed from the
[F5-TTS-Vietnamese](https://github.com/nguyenthienhy/F5-TTS-Vietnamese) fork, not from PyPI.

## License

[MIT](LICENSE)
