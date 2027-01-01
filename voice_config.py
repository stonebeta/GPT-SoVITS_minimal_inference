import json
import os
import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException


class VoiceConfigManager:
    """Loads model definitions and their voice presets from voices.json.

    Canonical format:
        {
          "models": {
            "<model_id>": {
              "gpt_path": ..., "sovits_path": ..., "onnx_path": ..., "trt_path": ...,
              "default_voice": "neutral",
              "description": "...",
              "voices": {
                "neutral": {
                  "ref_audio": ..., "ref_text": ..., "ref_lang": "zh",
                  "description": "...", "defaults": {...}
                }
              }
            }
          }
        }

    Legacy flat configs and the earlier top-level {"models": ..., "voices": ...} format are
    normalized in memory.
    """

    def __init__(self, config_path: str, cwd: Optional[str] = None, logger: Optional[logging.Logger] = None):
        self.cwd = cwd or os.path.dirname(os.path.abspath(__file__))
        self.config_path = os.path.normpath(os.path.join(self.cwd, config_path))
        self.logger = logger or logging.getLogger(__name__)
        self.models: Dict[str, Any] = {}
        self.load_configs()

    def load_configs(self):
        if not os.path.exists(self.config_path):
            self.logger.warning(f"Config file {self.config_path} not found.")
            self.models = {}
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Invalid voices config in {self.config_path}: expected a JSON object")

        if "models" in data:
            models = data.get("models", {})
            if not isinstance(models, dict):
                raise ValueError(f"Invalid voices config in {self.config_path}: 'models' must be an object")
            normalized: Dict[str, Any] = {}
            for model_name, model_cfg in models.items():
                if not isinstance(model_cfg, dict):
                    continue
                model_cfg = dict(model_cfg)
                if not isinstance(model_cfg.get("voices"), dict):
                    model_cfg["voices"] = {}
                normalized[model_name] = model_cfg

            top_voices = data.get("voices", {})
            if isinstance(top_voices, dict):
                for voice_name, voice_cfg in top_voices.items():
                    if not isinstance(voice_cfg, dict):
                        continue
                    model_name = voice_cfg.get("model")
                    if not model_name and len(normalized) == 1:
                        model_name = next(iter(normalized))
                    if not model_name or model_name not in normalized:
                        self.logger.warning(
                            f"Top-level voice '{voice_name}' references unknown model '{model_name}', skipping."
                        )
                        continue
                    voice_key = voice_name
                    prefix = f"{model_name}-"
                    if voice_key.startswith(prefix) and len(voice_key) > len(prefix):
                        voice_key = voice_key[len(prefix):]
                    nested_voices = normalized[model_name]["voices"]
                    if voice_key not in nested_voices:
                        nested_voices[voice_key] = {
                            key: value for key, value in voice_cfg.items() if key != "model"
                        }
            self.models = normalized
        else:
            self.logger.warning(
                "Legacy flat voices.json detected; use {'models': {'<id>': {..., 'voices': {...}}}} format."
            )
            self.models = {}
            for name, cfg in data.items():
                if not isinstance(cfg, dict):
                    continue
                model_cfg = {
                    key: cfg[key]
                    for key in ("gpt_path", "sovits_path", "onnx_path", "trt_path", "description")
                    if key in cfg
                }
                voice_cfg = {
                    key: value
                    for key, value in cfg.items()
                    if key not in ("gpt_path", "sovits_path", "onnx_path", "trt_path")
                }
                model_cfg["default_voice"] = name
                model_cfg["voices"] = {name: voice_cfg}
                self.models[name] = model_cfg

        self.logger.info(
            f"Loaded {len(self.models)} model configurations and {self.voice_count()} voice configurations."
        )

    def voice_count(self) -> int:
        return sum(
            len(model_cfg.get("voices", {}))
            for model_cfg in self.models.values()
            if isinstance(model_cfg, dict) and isinstance(model_cfg.get("voices"), dict)
        )

    def list_voice_presets(self) -> Dict[str, Any]:
        presets = []
        for model_name, model_cfg in self.models.items():
            if not isinstance(model_cfg, dict):
                continue
            voices = model_cfg.get("voices", {})
            if not isinstance(voices, dict):
                continue
            for voice_name, voice_cfg in voices.items():
                item = dict(voice_cfg) if isinstance(voice_cfg, dict) else {}
                item.update({"id": voice_name, "model": model_name, "object": "voice"})
                presets.append(item)
        return {"object": "list", "data": presets}

    def get_model(self, model_name: Optional[str]) -> Tuple[str, Dict[str, Any]]:
        model_name = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
        if not model_name:
            raise HTTPException(status_code=400, detail="'model' is required.")
        if model_name not in self.models:
            self.load_configs()
        if model_name not in self.models:
            available = ", ".join(sorted(self.models)) or "(none)"
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found. Available models: {available}")
        return model_name, self.models[model_name]

    def _default_voice_name(self, model_name: str, model_cfg: Dict[str, Any], voices: Dict[str, Any]) -> str:
        default_voice = model_cfg.get("default_voice")
        if default_voice and default_voice not in voices and default_voice.startswith(f"{model_name}-"):
            short = default_voice[len(model_name) + 1:]
            if short in voices:
                default_voice = short
        if default_voice and default_voice in voices:
            return default_voice
        if "neutral" in voices:
            return "neutral"
        if len(voices) == 1:
            return next(iter(voices))
        return "default"

    def resolve(self, model_name: Optional[str], voice_name: Optional[str]) -> Tuple[str, Dict[str, Any], str, Dict[str, Any]]:
        model_name = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
        voice_name = voice_name.strip() if isinstance(voice_name, str) and voice_name.strip() else "default"

        if model_name:
            if model_name not in self.models:
                self.load_configs()
            if model_name not in self.models:
                available = ", ".join(sorted(self.models)) or "(none)"
                raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found. Available models: {available}")
            model_cfg = self.models[model_name]
        elif len(self.models) == 1:
            model_name = next(iter(self.models))
            model_cfg = self.models[model_name]
        elif voice_name != "default":
            matches = [
                name for name, cfg in self.models.items()
                if isinstance(cfg, dict) and isinstance(cfg.get("voices"), dict) and voice_name in cfg["voices"]
            ]
            if len(matches) == 1:
                model_name = matches[0]
                model_cfg = self.models[model_name]
            else:
                available = ", ".join(sorted(self.models)) or "(none)"
                raise HTTPException(
                    status_code=400,
                    detail=f"Model must be specified when multiple models are configured. Available models: {available}",
                )
        else:
            available = ", ".join(sorted(self.models)) or "(none)"
            raise HTTPException(
                status_code=400,
                detail=f"Model must be specified when multiple models are configured. Available models: {available}",
            )

        voices = model_cfg.get("voices", {})
        if not isinstance(voices, dict):
            voices = {}

        if voice_name == "default":
            voice_name = self._default_voice_name(model_name, model_cfg, voices)
        if voice_name not in voices:
            available = ", ".join(sorted(voices)) or "(none)"
            raise HTTPException(
                status_code=404,
                detail=f"Voice '{voice_name}' not found for model '{model_name}'. Available voices: {available}",
            )

        return model_name, model_cfg, voice_name, voices[voice_name]
