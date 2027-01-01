# GPT-SoVITS Minimal Inference API 使用文档

[English](./API_USAGE.md) | 简体中文

本项目提供三个兼容 OpenAI 协议的流式 API 服务，接口和配置格式一致：

| 服务 | 启动命令 | 默认端口 | 说明 |
|------|----------|----------|------|
| PyTorch | `python api_server.py` | 8000 | 稳定版，直接加载 GPT / SoVITS 权重 |
| ONNX | `python api_server_onnx.py` | 8001 | 使用导出的 ONNX 模型目录，CPU / GPU 均可 |
| TensorRT | `python api_server_trt.py` | 8002 | 使用 TensorRT 引擎目录，仅 NVIDIA GPU |

通用启动参数包括 `--host`、`--port`、`--voices_config`（默认 `config/voices.json`）；ONNX 服务还支持 `--device cpu|cuda`。Docker 容器内设置 `API_SERVER=pytorch|onnx|trt` 切换（容器内默认监听 8000 端口）。

---

## 配置文件 voices.json

`voices.json` 使用 `models` + 嵌套 `voices` 结构：`models` 定义角色模型及模型文件路径，每个模型下的 `voices` 定义可选语气预设（参考音频）。

```json
{
  "models": {
    "firefly": {
      "gpt_path": "pretrained_models/GPT_weights_v2ProPlus/firefly_v2_pp-e25.ckpt",
      "sovits_path": "pretrained_models/SoVITS_weights_v2ProPlus/firefly_v2_pp_e10_s590.pth",
      "onnx_path": "onnx_export/firefly_v2_proplus_fp16",
      "trt_path": "onnx_export/firefly_v2_proplus_fp16",
      "default_voice": "neutral",
      "description": "流萤 (V2 Pro Plus)",
      "voices": {
        "neutral": {
          "ref_audio": "pretrained_models/看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物钟表小子.wav",
          "ref_text": "看，这尊雕像就是匹诺康尼大名鼎鼎的卡通人物“钟表小子",
          "ref_lang": "zh",
          "description": "流萤-默认",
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

字段说明：

- `models.<model_id>`
  - `gpt_path` / `sovits_path`：PyTorch 服务使用的 GPT 与 SoVITS 权重路径；
  - `onnx_path`：ONNX 服务使用的模型目录（包含 8 个 `.onnx` 与 `config.json`）；
  - `trt_path`：TensorRT 服务使用的引擎目录（包含 8 个 `.engine` 与 `config.json`）；
  - `default_voice`：省略 `voice` 或 `voice="default"` 时使用的语气预设名，默认回退到 `neutral` 或该模型第一个语气；
  - `description`：模型描述；
  - `voices.<voice_id>`：语气预设，包含 `ref_audio`（参考音频）、`ref_text`（参考音频文本）、`ref_lang`（默认 `zh`）、`description` 及可选 `defaults`（`speed`、`top_k`、`top_p`、`temperature`、`noise_scale`、`pause_length`）。
- 路径可以是绝对路径，也可以是相对服务工作目录（`/app`）的路径。
- 一个模型下可以有多个语气，例如 `neutral`、`happy`、`angry`，它们共享同一套模型引擎，不额外占用常驻显存。
- 请求解析规则：
  - `model` 选择 `models` 中的模型，`voice` 选择该模型下的语气预设；
  - 省略 `model` 时优先使用当前激活模型（`active_model`），单模型配置下可自动确定；
  - 多模型且未指定 `model` 时会返回 `400`；
  - `voice="default"` 时使用模型的 `default_voice`（未配置则回退 `neutral` 或唯一语气）。
- 兼容旧版扁平 `voices.json`，加载时会自动转换为嵌套结构。

---

## 语音合成

### `POST /v1/audio/speech`

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly", "voice": "neutral", "input": "你好，这是一次部署测试。", "response_format": "wav"}' \
  -o out.wav
```

请求参数：

| 字段 | 类型 | 说明 |
|------|------|------|
| `input` | string | 必填，待合成文本 |
| `model` | string | 可选，模型 id；省略时使用当前激活模型或按 voice 所属模型解析 |
| `voice` | string | 语气预设 id，默认 `default`（解析为模型的 `default_voice` / `neutral`） |
| `response_format` | string | 返回格式，默认 `wav` |
| `speed` | float | 语速，默认取语气预设 `defaults.speed` 或 `1.0` |
| `top_k` / `top_p` / `temperature` | int/float | 采样参数，默认取语气预设 `defaults` |
| `noise_scale` | float | 噪声比例，默认取语气预设 `defaults.noise_scale` 或 `0.35` |
| `pause_length` | float | 分句停顿秒数，默认取语气预设 `defaults.pause_length` 或 `0.3` |
| `text_lang` | string | 目标文本语言，默认 `auto` |
| `chunk_length` | int | 流式分块 token 长度，默认 `24` |
| `ref_audio` / `ref_text` / `ref_lang` | string | 可选，覆盖语气预设中的参考音频配置 |

---

## 模型与语气查询

### `GET /v1/models`

返回 `voices.json` 中配置的模型列表（OpenAI 模型列表格式）：

```bash
curl -s http://127.0.0.1:8000/v1/models
```

### `GET /v1/voices`

返回所有模型下的语气预设列表（展开为带 `id`、`model`、`object` 的对象）：

```bash
curl -s http://127.0.0.1:8000/v1/voices
```

### `POST /v1/voices/reload`

重新加载 `voices.json`（无需重启容器；已加载引擎不会卸载）：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/voices/reload
```

---

## 模型管理 API

三个服务端均支持以下接口；请求地址按实际服务端口替换。

### `GET /v1/models/loaded`

查看当前已加载模型、激活模型、各模型估算显存和 GPU 显存占用：

```bash
curl -s http://127.0.0.1:8000/v1/models/loaded
```

### `POST /v1/models/load`

预加载模型，不卸载其他已加载模型：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

### `POST /v1/models/switch`

先卸载其他已加载模型，再加载并激活目标模型：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/switch \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

### `POST /v1/models/unload`

卸载指定模型：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/unload \
  -H 'Content-Type: application/json' \
  -d '{"model": "firefly"}'
```

卸载全部已加载模型：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/models/unload \
  -H 'Content-Type: application/json' \
  -d '{"all": true}'
```

调用成功会返回当前模型状态，例如：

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

说明：

- 语音请求省略 `model` 时使用当前 `active_model`；
- 同一模型下多个语气预设共享同一套引擎，只有不同模型路径才会新增显存占用；
- 显存数字为估算值；卸载会释放引擎显存，但进程级 CUDA 上下文开销可能不会完全回落；
- `AUTO_LOAD_MODEL` 仅由 Docker 启动脚本处理（容器启动时调用 `/v1/models/load` 预加载，支持逗号分隔多个模型 id）。
