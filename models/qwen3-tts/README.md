# qwen3-tts — Qwen3-TTS 1.7B CustomVoice (ROCm)

OpenAI-compatible TTS server for AMD Strix Halo (gfx1151).

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| rocm    | verified | ~4s per request (warm), ~97ms TTFA streaming | in daily use; verify.sh N/A (no chat endpoint) — health-checked via /health |

## What it is

[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) is Alibaba's
state-of-the-art open-source TTS model. The 1.7B CustomVoice variant provides 9 preset
voices (various genders, ages, dialects) with instruction-based emotion/style control.
Licensed Apache 2.0.

Key specs:
- 1.7B params, ~6 GB VRAM
- 10 languages (EN, ZH, JA, KO, DE, FR, RU, PT, ES, IT)
- Streaming at ~97 ms TTFA (time-to-first-audio)
- OpenAI-compatible API (`POST /v1/audio/speech`)

## Quick start

```bash
# Clone the upstream repo (one-time)
cd models/qwen3-tts   # from the repo root
mkdir -p .build && cd .build
git clone https://github.com/groxaxo/Qwen3-TTS-Openai-Fastapi.git
cd ..

# Build the ROCm image (one-time, ~10-15 min)
docker compose --env-file ../../.env \
  -f docker-compose.rocm.yml build

# Start
docker compose --env-file ../../.env \
  -f docker-compose.rocm.yml up -d

# Test
curl http://localhost:8880/health
curl http://localhost:8880/v1/voices
curl -X POST http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","input":"Hello from Strix Halo.","voice":"Ryan","language":"English"}' \
  --output /tmp/test.wav
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/audio/speech` | Generate speech (OpenAI-compatible) |
| GET | `/v1/models` | List available models |
| GET | `/v1/voices` | List available voices |
| GET | `/health` | Health check |
| GET | `/docs` | Interactive API docs |

### Voices

| Name | Language | Notes |
|------|----------|-------|
| Ryan | English | Male, natural |
| Sohee | English | Female |
| Vivian | Chinese | Female |
| Serena | Chinese | Female |
| Dylan | Chinese | Male |
| Eric | Chinese | Male |
| Uncle_Fu | Chinese | Male, older |
| Aiden | Japanese | Male |
| Ono_Anna | Korean | Female |

### Example: generate speech

```bash
curl -X POST http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "This is a test of the Qwen3 text to speech system.",
    "voice": "Ryan",
    "language": "English",
    "response_format": "wav"
  }' \
  --output output.wav
```

### Example: with emotion instruction

```bash
curl -X POST http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "I cannot believe this just happened! This is incredible!",
    "voice": "Ryan",
    "language": "English",
    "instruct": "Speak with excitement and enthusiasm"
  }' \
  --output excited.wav
```

## GPU sharing

Qwen3-TTS uses ~6 GB VRAM. On the Strix Halo APU (128 GB unified memory), this
coexists with on-demand LLM serving via llama-swap. The TTS service is always-on
(LLM models are swapped in/out around it). If VRAM pressure becomes an issue,
stop qwen3-tts before running large models:

```bash
docker compose --env-file ../../.env \
  -f docker-compose.rocm.yml down
```

## Model variants

The compose file defaults to `1.7B-CustomVoice` (best quality, 9 preset voices).
Other options (set `TTS_MODEL_NAME` env var):

| Model | VRAM | Use case |
|-------|------|----------|
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | ~6 GB | Best quality, 9 voices (default) |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | ~6 GB | Voice cloning from 3s reference |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | ~4 GB | Lighter, faster |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | ~4 GB | Lighter + voice cloning |

## Gateway integration (optional)

If you run an OpenAI-compatible LLM gateway (LiteLLM, etc.), register this
service like any other backend and point it at the container's
`/v1/audio/speech` endpoint on port 8880. To let a gateway on a pre-existing
docker network reach the container by name, add a `docker-compose.local.yml`
overlay (gitignored) declaring those networks and pass both files with `-f` —
see the comment header in `docker-compose.rocm.yml`.

One useful local edit if the upstream Dockerfile's ROCm base image lags:
bump `Dockerfile.rocm` to build `FROM rocm/pytorch:latest` (this recipe was
validated with that change).
