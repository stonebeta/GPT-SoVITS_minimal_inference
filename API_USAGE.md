# GPT-SoVITS Minimal Inference API Usage

[简体中文](./API_USAGE_zh.md) | English

This project provides three OpenAI-compatible streaming API servers with the same API and configuration format:

| Service | Command | Default Port | Notes |
|---------|---------|--------------|-------|
| PyTorch | `python api_server.py` | 8000 | Stable version, loads GPT / SoVITS weights directly |
| ONNX | `python api_server_onnx.py` | 8001 | Uses an exported ONNX directory, CPU / GPU supported |
| TensorRT | `python api_server_trt.py` | 8002 | Uses a TensorRT engine directory, NVIDIA GPU only |

Common CLI options include `--host`, `--port`, `--voices_config` (default `config/voices.json`); the ONNX server also supports `--device cpu|cuda`. In Docker, set `API_SERVER=pytorch|onnx|trt` to choose the server (port 8000 inside the container by default).

---

## voices.json configuration

`voices.json` uses a `models` section with nested `voices` presets: `models` defines character models and model paths, and each model's `voices` defines selectable tone presets (reference audio).

```json
{
  "models": {
    "firefly": {
      "gpt_path": "pretrained_models/GPT_weights_v2ProPlus/firefly_v2_pp-e25.ckpt",
      "sovits_path": "pretrained_models/SoVITS_weights_v2ProPlus/firefly_v2_pp_e10_s590.pth",
      "onnx_path": "onnx_export/firefly_v2_proplus_fp16",
      "trt_path": "onnx_export/firefly_v2_proplus_fp16",
      "default_voice": "neutral",
      "description": "Firefly (V2 Pro Plus)",
      "voices": {
        "neutral": {
          "ref_audio": "pretrained_models/看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物钟表小子.wav",
          "ref_text": "看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物“钟表小子",
          "ref_lang": "zh",
          "description": "Firefly - neutral",
          "defaults": {
            "speed": 1.0,
            "top_k": 15,
            "top_p": 1.0,
            "temperature": 1.0,
            "pause_length": 0.3
          }
        }
      }
    }
  }
}
```

Fields:

- `models.<model_id>`
  - `gpt_path` / `sovits_path`: GPT and SoVITS weights used by the PyTorch server;
  - `onnx_path`: ONNX model directory used by the ONNX server (contains 8 `.onnx` files and `config.json`);
  - `trt_path`: TensorRT engine directory used by the TRT server (contains 8 `.engine` files and `config.json`);
  - `default_voice`: voice preset used when `voice` is omitted or set to `"default"`; falls back to `neutral` or the first voice under the model;
  - `description`: model description;
  - `voices.<voice_id>`: tone preset containing `ref_audio` (reference audio), `ref_text` (reference transcript), `ref_lang` (default `zh`), `description`, and optional `defaults` (`speed`, `top_k`, `top_p`, `temperature`, `noise_scale`, `pause_length`).
- Paths can be absolute or relative to the server working directory (`/app`).
- A model can define multiple tone presets (e.g. `neutral`, `happy`, `angry`); they share the same loaded engine and do not consume extra persistent VRAM.
- Request resolution rules:
  - `model` selects a model from `models`, and `voice` selects a preset under that model;
  - when `model` is omitted, the current `active_model` is used if set; with a single configured model it is selected automatically;
  - when multiple models exist and `model` is omitted, the server returns `400`;
  - `voice="default"` resolves to the model's `default_voice` (falling back to `neutral` or the only voice).
- Legacy flat `voices.json` files are still accepted and normalized in memory.

---

## Speech synthesis

### `POST /v1/audio/speech`

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly", "voice": "neutral", "input": "Hello, this is a deployment test.", "response_format": "wav"}' \
  -o out.wav
```

Request fields:

| Field | Type | Description |
|-------|------|-------------|
| `input` | string | Required text to synthesize |
| `model` | string | Optional model ID; when omitted uses the active model or resolves from the voice's model |
| `voice` | string | Voice preset ID, default `default` (resolves to model `default_voice` / `neutral`) |
| `response_format` | string | Response format, default `wav` |
| `speed` | float | Speech speed, defaults to preset `defaults.speed` or `1.0` |
| `top_k` / `top_p` / `temperature` | int/float | Sampling parameters, default from voice preset `defaults` |
| `noise_scale` | float | Noise scale, defaults to preset `defaults.noise_scale` or `0.35` |
| `pause_length` | float | Pause between segments in seconds, defaults to preset `defaults.pause_length` or `0.3` |
| `text_lang` | string | Target text language, default `auto` |
| `chunk_length` | int | Streaming chunk length in tokens, default `24` |
| `ref_audio` / `ref_text` / `ref_lang` | string | Optional overrides for the voice preset reference audio |

---

## Model and voice queries

### `GET /v1/models`

Returns configured models from `voices.json` in OpenAI model list format:

```bash
curl -s http://127.0.0.1:8000/v1/models
```

### `GET /v1/voices`

Returns all voice presets flattened into objects containing `id`, `model`, and `object`:

```bash
curl -s http://127.0.0.1:8000/v1/voices
```

### `POST /v1/voices/reload`

Reloads `voices.json` without restarting the container (loaded engines remain in memory):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/voices/reload
```

---

## Model management API

All three servers support the following endpoints; replace the URL/port with your server.

### `GET /v1/models/loaded`

List loaded models, active model, estimated per-model VRAM and current GPU memory:

```bash
curl -s http://127.0.0.1:8000/v1/models/loaded
```

### `POST /v1/models/load`

Preload a model without unloading other loaded models:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

### `POST /v1/models/switch`

Unload other loaded models first, then load and activate the target model:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/switch \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

### `POST /v1/models/unload`

Unload a specific model:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/unload \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

Unload all loaded models:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/unload \
  -H 'Content-Type: application/json' \
  -d '{"all": true}'
```

On success, the response contains the current model status, for example:

```json
{
  "backend": "trt",
  "device": "cuda",
  "active_model": "firefly",
  "loaded_model_count": 1,
  "loaded_models": [
    {
      "cache_key": "/models/firefly/trt16m",
      "models": ["firefly"],
      "loaded_at": "2027-01-01T12:00:00+08:00",
      "last_used_at": "2027-01-01T12:00:00+08:00",
      "estimated_vram_mb": 3800.0,
      "trt_path": "/models/firefly/trt16m"
    }
  ],
  "gpu_memory": {
    "cuda_available": true,
    "device": "cuda:0",
    "device_name": "NVIDIA GeForce RTX 5060 Ti",
    "total_mb": 16303.5,
    "used_mb": 4900.0,
    "free_mb": 11403.5,
    "torch_allocated_mb": 95.0,
    "torch_reserved_mb": 194.0
  }
}
```

Notes:

- Speech requests without `model` use the current `active_model`;
- Multiple voice presets under the same model share one engine; only different model paths consume additional VRAM;
- VRAM figures are estimates; unloading releases engine memory, while process-level CUDA context overhead may remain;
- `AUTO_LOAD_MODEL` is handled by the Docker entrypoint only (calls `/v1/models/load` at container startup; supports comma-separated multiple model IDs).
