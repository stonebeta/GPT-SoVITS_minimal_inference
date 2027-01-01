import os
import sys
import torch
import numpy as np
import io
import json
import wave
import logging
import argparse
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from voice_config import VoiceConfigManager
from model_runtime import RuntimeModelManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gpt-sovits-api")

# Add current and GPT_SoVITS paths
cwd = os.path.dirname(os.path.abspath(__file__))
sys.path.append(cwd)
sys.path.append(os.path.join(cwd, "GPT_SoVITS"))

try:
    from run_optimized_inference import GPTSoVITSOptimizedInference
except ImportError:
    logger.error("Failed to import GPTSoVITSOptimizedInference. Ensure run_optimized_inference.py exists.")
    raise

# --- Config Management ---
parser = argparse.ArgumentParser(description="GPT-SoVITS API Server", add_help=False)
parser.add_argument("--cnhubert_path", default=os.environ.get("CNHUBERT_PATH", "pretrained_models/chinese-hubert-base"))
parser.add_argument("--bert_path", default=os.environ.get("BERT_PATH", "pretrained_models/chinese-roberta-wwm-ext-large"))
parser.add_argument("--voices_config", default=os.environ.get("VOICES_CONFIG", "config/voices.json"))
args, _ = parser.parse_known_args()

class ModelManager(RuntimeModelManager):
    """Manages loading, caching and lifecycle of GPT-SoVITS model engines."""
    backend = "pytorch"

    def __init__(self, cnhubert_base_path: str, bert_path: str):
        super().__init__()
        self.device = "cuda"
        self.cnhubert_base_path = cnhubert_base_path
        self.bert_path = bert_path

    def _cache_key(self, model_config: Dict[str, Any]) -> str:
        gpt_path = model_config.get("gpt_path")
        sovits_path = model_config.get("sovits_path")
        if not gpt_path or not sovits_path:
            raise ValueError("gpt_path or sovits_path is missing in model config.")
        return f"{gpt_path}|{sovits_path}"

    def _entry_info(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "gpt_path": model_config.get("gpt_path"),
            "sovits_path": model_config.get("sovits_path"),
        }

    def _create_engine(self, model_config: Dict[str, Any]) -> GPTSoVITSOptimizedInference:
        gpt_path = model_config.get("gpt_path")
        sovits_path = model_config.get("sovits_path")
        if not gpt_path or not sovits_path:
            raise ValueError("gpt_path or sovits_path is missing in model config.")
        logger.info(f"Loading new model engine: GPT={gpt_path}, SoVITS={sovits_path}")
        full_gpt_path = gpt_path if os.path.isabs(gpt_path) else os.path.normpath(os.path.join(cwd, gpt_path))
        full_sovits_path = sovits_path if os.path.isabs(sovits_path) else os.path.normpath(os.path.join(cwd, sovits_path))
        return GPTSoVITSOptimizedInference(
            gpt_path=full_gpt_path,
            sovits_path=full_sovits_path,
            cnhubert_base_path=os.path.normpath(os.path.join(cwd, self.cnhubert_base_path)),
            bert_path=os.path.normpath(os.path.join(cwd, self.bert_path))
        )

# Initialize global managers using parsed args or env
model_manager = ModelManager(args.cnhubert_path, args.bert_path)
voice_manager = VoiceConfigManager(args.voices_config, cwd=cwd, logger=logger)

app = FastAPI(title="GPT-SoVITS Optimized OpenAI API")

class SpeechRequest(BaseModel):
    input: str
    voice: str = "default"
    model: Optional[str] = None
    response_format: str = "wav"
    speed: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    temperature: Optional[float] = None
    text_lang: str = "auto"
    chunk_length: int = 24
    history_window: int = 4
    pause_length: Optional[float] = None
    noise_scale: Optional[float] = None
    sid: Optional[int] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    ref_lang: Optional[str] = None

def audio_array_to_wav_chunk(audio_data: np.ndarray, sr: int):
    audio_int16 = (audio_data * 32767).astype(np.int16)
    return audio_int16.tobytes()

@app.post("/v1/audio/speech")
async def text_to_speech(request: SpeechRequest):
    model_name, model_config, voice_name, voice_config = voice_manager.resolve(
        request.model or model_manager.active_model, request.voice
    )
    defaults = voice_config.get("defaults", {})
    
    speed = request.speed if request.speed is not None else defaults.get("speed", 1.0)
    top_k = request.top_k if request.top_k is not None else defaults.get("top_k", 15)
    top_p = request.top_p if request.top_p is not None else defaults.get("top_p", 1.0)
    temperature = request.temperature if request.temperature is not None else defaults.get("temperature", 1.0)
    pause_length = request.pause_length if request.pause_length is not None else defaults.get("pause_length", 0.3)
    noise_scale = request.noise_scale if request.noise_scale is not None else defaults.get("noise_scale", 0.35)
    
    ref_audio = request.ref_audio or voice_config.get("ref_audio")
    ref_text = request.ref_text or voice_config.get("ref_text")
    ref_lang = request.ref_lang or voice_config.get("ref_lang", "zh")

    if not ref_audio:
        raise HTTPException(status_code=400, detail="Reference audio path is missing.")

    gpt_path = model_config.get("gpt_path")
    sovits_path = model_config.get("sovits_path")
    if not gpt_path or not sovits_path:
        raise HTTPException(
            status_code=400,
            detail=f"gpt_path or sovits_path is missing in model config '{model_name}'.",
        )

    try:
        engine = model_manager.get_engine(model_name, model_config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error loading engine: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

    def generate_audio():
        try:
            abs_ref_audio = ref_audio if os.path.isabs(ref_audio) else os.path.join(cwd, ref_audio)
            gen = engine.infer_optimized(
                ref_wav_path=abs_ref_audio, prompt_text=ref_text, prompt_lang=ref_lang,
                text=request.input, text_lang=request.text_lang, top_k=top_k, top_p=top_p,
                temperature=temperature, speed=speed, chunk_length=request.chunk_length,
                noise_scale=noise_scale, history_window=request.history_window, pause_length=pause_length
            )
            sr = engine.hps.data.sampling_rate
            if request.response_format == "wav":
                header = io.BytesIO()
                with wave.open(header, "wb") as wav_file:
                    wav_file.setnchannels(1); wav_file.setsampwidth(2); wav_file.setframerate(sr); wav_file.writeframes(b"")
                yield header.getvalue()
            for chunk in gen:
                if chunk is not None and len(chunk) > 0:
                    yield audio_array_to_wav_chunk(chunk, sr)
        except Exception as e:
            logger.error(f"Inference error: {e}")

    return StreamingResponse(generate_audio(), media_type="audio/wav" if request.response_format == "wav" else "audio/mpeg")

class ModelManageRequest(BaseModel):
    model: Optional[str] = None
    all: bool = False

@app.get("/v1/models/loaded")
async def list_loaded_models():
    return model_manager.status()

@app.post("/v1/models/load")
async def load_model(request: ModelManageRequest):
    if not request.model:
        raise HTTPException(status_code=400, detail="'model' is required.")
    model_name, model_config = voice_manager.get_model(request.model)
    try:
        model_manager.load(model_name, model_config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error loading model '{model_name}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model '{model_name}': {str(e)}")
    return model_manager.status()

@app.post("/v1/models/switch")
async def switch_model(request: ModelManageRequest):
    if not request.model:
        raise HTTPException(status_code=400, detail="'model' is required.")
    model_name, model_config = voice_manager.get_model(request.model)
    try:
        model_manager.switch(model_name, model_config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error switching to model '{model_name}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to switch to model '{model_name}': {str(e)}")
    return model_manager.status()

@app.post("/v1/models/unload")
async def unload_model(request: ModelManageRequest):
    if request.all:
        model_manager.unload_all()
    elif request.model:
        model_manager.unload(request.model)
    else:
        raise HTTPException(status_code=400, detail="Specify 'model' or set 'all': true.")
    return model_manager.status()

@app.get("/v1/models")
async def list_models():
    models_list = [{"id": name, "object": "model", "created": 1700000000, "owned_by": "gpt-sovits", "description": config.get("description", "")} 
                   for name, config in voice_manager.models.items()]
    return {"object": "list", "data": models_list}

@app.get("/v1/voices")
async def list_voices():
    return voice_manager.list_voice_presets()

@app.post("/v1/voices/reload")
async def reload_voices():
    voice_manager.load_configs()
    if model_manager.active_model and model_manager.active_model not in voice_manager.models:
        model_manager.active_model = None
    return {
        "status": "success",
        "models": len(voice_manager.models),
        "voices": voice_manager.voice_count(),
        "count": voice_manager.voice_count(),
    }

if __name__ == "__main__":
    import uvicorn
    final_parser = argparse.ArgumentParser(description="GPT-SoVITS API Server (OpenAI Compatible)")
    final_parser.add_argument("--host", default="0.0.0.0")
    final_parser.add_argument("--port", type=int, default=8000)
    final_parser.add_argument("--reload", action="store_true")
    final_parser.add_argument("--cnhubert_path", help="Path to CNHubert model")
    final_parser.add_argument("--bert_path", help="Path to BERT model")
    final_parser.add_argument("--voices_config", help="Path to voices configuration file")
    
    final_args = final_parser.parse_args()
    uvicorn.run("api_server:app", host=final_args.host, port=final_args.port, reload=final_args.reload)