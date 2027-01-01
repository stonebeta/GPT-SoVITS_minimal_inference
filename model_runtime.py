import gc
import threading
from datetime import datetime
from typing import Any, Dict, Optional

import torch


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _device_index(device: Any) -> int:
    if isinstance(device, int):
        return device
    if isinstance(device, str) and ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def gpu_memory_info(device: Any = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {"cuda_available": False}
    try:
        if not torch.cuda.is_available():
            return info
    except Exception as e:
        info["error"] = str(e)
        return info

    try:
        index = _device_index(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        props = torch.cuda.get_device_properties(index)
        info = {
            "cuda_available": True,
            "device": f"cuda:{index}",
            "device_name": props.name,
            "total_mb": round(total_bytes / 1024**2, 1),
            "used_mb": round((total_bytes - free_bytes) / 1024**2, 1),
            "free_mb": round(free_bytes / 1024**2, 1),
        }
        try:
            info["torch_allocated_mb"] = round(torch.cuda.memory_allocated(index) / 1024**2, 1)
            info["torch_reserved_mb"] = round(torch.cuda.memory_reserved(index) / 1024**2, 1)
        except Exception:
            pass
    except Exception as e:
        info["error"] = str(e)
    return info


def _free_memory_mb(device: Any = None) -> Optional[float]:
    try:
        if not torch.cuda.is_available():
            return None
        index = _device_index(device)
        free_bytes, _ = torch.cuda.mem_get_info(index)
        return free_bytes / 1024**2
    except Exception:
        return None


class RuntimeModelManager:
    backend = "unknown"

    def __init__(self):
        self.engines: Dict[str, Any] = {}
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.model_to_key: Dict[str, str] = {}
        self.active_model: Optional[str] = None
        self._lock = threading.RLock()

    def _cache_key(self, model_config: Dict[str, Any]) -> str:
        raise NotImplementedError

    def _entry_info(self, model_config: Dict[str, Any]) -> Dict[str, Any]:
        return {}

    def _create_engine(self, model_config: Dict[str, Any]) -> Any:
        raise NotImplementedError

    def _destroy_engine(self, engine: Any):
        try:
            stream = getattr(engine, "stream", None)
            if stream is not None and hasattr(stream, "synchronize"):
                stream.synchronize()
        except Exception:
            pass

    def _release_memory(self):
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_engine(self, model_name: str, model_config: Dict[str, Any], activate: bool = True) -> Any:
        key = self._cache_key(model_config)
        with self._lock:
            self.model_to_key[model_name] = key
            if activate or self.active_model is None:
                self.active_model = model_name
            now = _now_iso()
            if key in self.engines:
                entry = self._entries.get(key)
                if entry is not None:
                    if model_name not in entry["models"]:
                        entry["models"].append(model_name)
                    entry["last_used_at"] = now
                return self.engines[key]

            device = getattr(self, "device", "cuda")
            before_mb = _free_memory_mb(device)
            engine = self._create_engine(model_config)
            after_mb = _free_memory_mb(device)
            estimated_mb = None
            if before_mb is not None and after_mb is not None:
                estimated_mb = round(max(0.0, before_mb - after_mb), 1)

            self.engines[key] = engine
            entry = {
                "cache_key": key,
                "models": [model_name],
                "loaded_at": now,
                "last_used_at": now,
                "estimated_vram_mb": estimated_mb,
            }
            entry.update(self._entry_info(model_config))
            self._entries[key] = entry
            return engine

    def load(self, model_name: str, model_config: Dict[str, Any]) -> Any:
        return self.get_engine(model_name, model_config, activate=False)

    def switch(self, model_name: str, model_config: Dict[str, Any]) -> Any:
        target_key = self._cache_key(model_config)
        self._unload_except_key(target_key)
        return self.get_engine(model_name, model_config, activate=True)

    def _unload_except_key(self, keep_key: str):
        removed = False
        with self._lock:
            for key in list(self.engines.keys()):
                if key == keep_key:
                    continue
                engine = self.engines.pop(key)
                self._entries.pop(key, None)
                self._destroy_engine(engine)
                del engine
                removed = True
            self.model_to_key = {
                model_name: key
                for model_name, key in self.model_to_key.items()
                if key == keep_key
            }
            if self.active_model and self.model_to_key.get(self.active_model) != keep_key:
                self.active_model = None
        if removed:
            self._release_memory()

    def unload(self, model_name: str) -> bool:
        release = False
        with self._lock:
            key = self.model_to_key.pop(model_name, None)
            if key is None:
                if self.active_model == model_name:
                    self.active_model = None
                return False

            entry = self._entries.get(key)
            if entry is not None:
                models = entry.get("models", [])
                if model_name in models:
                    models.remove(model_name)
                if models:
                    if self.active_model == model_name:
                        self.active_model = models[-1]
                    return True

            engine = self.engines.pop(key, None)
            self._entries.pop(key, None)
            for other_model, other_key in list(self.model_to_key.items()):
                if other_key == key:
                    self.model_to_key.pop(other_model, None)
            if self.active_model == model_name or self.active_model not in self.model_to_key:
                self.active_model = next(iter(self.model_to_key), None)
            if engine is not None:
                self._destroy_engine(engine)
                del engine
                release = True
        if release:
            self._release_memory()
        return True

    def unload_all(self):
        removed = False
        with self._lock:
            for key in list(self.engines.keys()):
                engine = self.engines.pop(key)
                self._destroy_engine(engine)
                del engine
                removed = True
            self.engines.clear()
            self._entries.clear()
            self.model_to_key.clear()
            self.active_model = None
        if removed:
            self._release_memory()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            loaded = []
            for entry in self._entries.values():
                item = dict(entry)
                item["models"] = list(entry.get("models", []))
                loaded.append(item)
            device = getattr(self, "device", "cuda")
            return {
                "backend": self.backend,
                "device": device,
                "active_model": self.active_model,
                "loaded_model_count": len(loaded),
                "loaded_models": loaded,
                "gpu_memory": gpu_memory_info(device),
            }
