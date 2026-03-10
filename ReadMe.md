# Production LLM Serving with vLLM, FastAPI & Nginx

A production-ready multi-model LLM serving stack with path-based routing, LoRA adapter support, and an OpenAI-compatible API.

## Architecture

```
CLIENT
  │
  ▼
NGINX :80                        ← single entry point
  │
  ├── /v1/base/*  ──►  FastAPI :8000  ──►  vLLM base :8011  [GPU 0 — Mistral-7B]
  │
  └── /v1/lora/*  ──►  FastAPI :8000  ──►  vLLM lora :8012  [GPU 1 — Mistral-7B + LoRA]
```

- **Nginx** — single public entry point, path-based routing, request buffering disabled for LLM responses
- **FastAPI gateway** — lightweight async proxy, forwards requests to the correct vLLM instance based on path prefix
- **vLLM base** — serves the base Mistral-7B-Instruct model on GPU 0
- **vLLM lora** — serves the same base model with a fine-tuned LoRA adapter on GPU 1

## Features

- **Dual model serving** — base and fine-tuned models run simultaneously on separate GPUs
- **OpenAI-compatible API** — drop-in replacement for OpenAI's `/v1/chat/completions` endpoint
- **LoRA hot-loading** — LoRA adapters are loaded at startup without merging into the base model weights
- **4-bit quantization** — GPTQ/Marlin quantization reduces model memory from 14GB to ~4GB per instance
- **Path-based routing** — clients choose the model via URL prefix (`/v1/base/` or `/v1/lora/`)
- **Connection pooling** — FastAPI maintains persistent HTTP connections to vLLM via httpx
- **Docker Compose** — entire stack runs with a single command

## Stack

| Component | Technology |
|-----------|-----------|
| LLM inference | vLLM |
| Base model | Mistral-7B-Instruct-v0.2 |
| Quantization | GPTQ (Marlin kernel) |
| Fine-tuning | QLoRA (PEFT + TRL) |
| Gateway | FastAPI + httpx |
| Reverse proxy | Nginx |
| Containerization | Docker Compose |

## Quick Start

### With Docker Compose

```bash
git clone https://github.com/yourusername/llm-serving
cd llm-serving
docker compose up
```

### Without Docker (bare metal / RunPod)

**1. Start base model (GPU 0)**
```bash
CUDA_VISIBLE_DEVICES=0 \
HF_HOME=/workspace/hf-cache \
python -m vllm.entrypoints.openai.api_server \
  --model TheBloke/Mistral-7B-Instruct-v0.2-GPTQ \
  --port 8011 \
  --served-model-name base-model \
  --quantization marlin
```

**2. Start LoRA model (GPU 1)**
```bash
CUDA_VISIBLE_DEVICES=1 \
HF_HOME=/workspace/hf-cache \
python -m vllm.entrypoints.openai.api_server \
  --model TheBloke/Mistral-7B-Instruct-v0.2-GPTQ \
  --port 8012 \
  --served-model-name lora-model \
  --quantization marlin \
  --enable-lora \
  --lora-modules legal-document-qa=./adapters/legal-document-qa
```

**3. Start FastAPI gateway**
```bash
cd gateway
VLLM_BASE_URL=http://localhost:8011 \
VLLM_LORA_URL=http://localhost:8012 \
uvicorn main:app --host 0.0.0.0 --port 8000
```

**4. Start Nginx**
```bash
nginx -c ./nginx/nginx.conf
```

## Usage

**Query the base model:**
```bash
curl -X POST http://localhost/v1/base/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "base-model",
    "messages": [{"role": "user", "content": "What is a contract?"}],
    "max_tokens": 200
  }'
```

**Query the fine-tuned LoRA model:**
```bash
curl -X POST http://localhost/v1/lora/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "legal-document-qa",
    "messages": [{"role": "user", "content": "What is an NDA?"}],
    "max_tokens": 200
  }'
```

**Health check:**
```bash
curl http://localhost/health
```

## Fine-tuning

The LoRA adapter was trained using QLoRA on a synthetic legal Q&A dataset:

- **Base model** — Mistral-7B-Instruct-v0.2
- **Method** — QLoRA (4-bit base model + bf16 LoRA adapters)
- **LoRA rank** — r=16, alpha=32
- **Dataset** — 500 synthetic legal Q&A pairs generated via Ollama
- **Training** — 3 epochs, loss 1.37 → 0.15, token accuracy 74% → 94%
- **Adapter size** — ~50MB (vs 14GB for the full model)

See the [finetune/](./finetune/) directory for the full training pipeline.

## Project Structure

```
llm-serving/
├── docker-compose.yml       # full stack orchestration
├── nginx/
│   └── nginx.conf           # path-based routing config
├── gateway/
│   ├── main.py              # FastAPI proxy
│   ├── Dockerfile
│   └── requirements.txt
└── finetune/
    ├── config.yaml          # single config for all scripts
    ├── data_gen.py          # synthetic data generation
    ├── data_validate.py     # data cleaning and formatting
    ├── train.py             # QLoRA training
    ├── evaluate.py          # post-training evaluation
    └── export.py            # adapter export for vLLM
```

## Requirements

- 2x NVIDIA GPU (tested on 2x RTX 4090 24GB)
- Docker + Docker Compose (for containerized setup)
- NVIDIA Container Toolkit (for Docker GPU access)
- Python 3.11+

## How It Works

**Path-based routing:** Nginx matches the URL prefix (`/v1/base/` or `/v1/lora/`) and strips it before forwarding to FastAPI. FastAPI then reconstructs the full vLLM path (`/v1/chat/completions`) and proxies the request to the correct instance.

**QLoRA:** The base model is loaded in 4-bit (NF4) quantization to reduce VRAM from 14GB to ~4GB. LoRA adapters remain in full bfloat16 precision since they are actively updated during training. Only 0.57% of total parameters are trained.

**LoRA serving:** vLLM loads the base model once and applies the LoRA adapter at inference time without merging weights. This means you can serve multiple LoRA adapters from a single base model instance.