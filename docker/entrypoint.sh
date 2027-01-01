#!/bin/sh
set -e

# onnxruntime-gpu dlopens CUDA/cuDNN libraries; expose the copies bundled by torch inside the venv
NVIDIA_LIB_DIRS=$(find /venv/lib/python*/site-packages/nvidia \
    /usr/local/lib/python*/dist-packages/nvidia \
    /usr/local/lib/python*/site-packages/nvidia \
    -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd ':' -)
if [ -n "$NVIDIA_LIB_DIRS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

API_SERVER="${API_SERVER:-pytorch}"

has_arg() {
    option=$1
    shift
    for arg in "$@"; do
        case "$arg" in
            "$option"|"$option"=*) return 0 ;;
        esac
    done
    return 1
}

case "$API_SERVER" in
    pytorch|torch)
        server="api_server.py"
        ;;
    onnx)
        server="api_server_onnx.py"
        if ! has_arg --port "$@"; then
            set -- "$@" --port 8000
        fi
        if ! has_arg --device "$@"; then
            device="${ONNX_DEVICE:-}"
            if [ -z "$device" ]; then
                device=$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")' 2>/dev/null || true)
                [ -n "$device" ] || device=cpu
            fi
            set -- "$@" --device "$device"
        fi
        ;;
    trt)
        server="api_server_trt.py"
        if ! has_arg --port "$@"; then
            set -- "$@" --port 8000
        fi
        ;;
    *)
        echo "Unsupported API_SERVER: ${API_SERVER} (expected: pytorch | onnx | trt)" >&2
        exit 1
        ;;
esac

if [ -z "${AUTO_LOAD_MODEL:-}" ]; then
    exec python "$server" "$@"
fi

API_PORT=8000
API_HOST=127.0.0.1
prev_arg=""
for arg in "$@"; do
    case "$arg" in
        --port=*) API_PORT="${arg#*=}" ;;
        --host=*) API_HOST="${arg#*=}" ;;
    esac
    if [ "$prev_arg" = "--port" ]; then
        API_PORT="$arg"
    elif [ "$prev_arg" = "--host" ]; then
        API_HOST="$arg"
    fi
    prev_arg="$arg"
done

python "$server" "$@" &
server_pid=$!

forward_signal() {
    kill -TERM "$server_pid" 2>/dev/null || true
}
trap forward_signal TERM INT

API_HOST="$API_HOST" API_PORT="$API_PORT" SERVER_PID="$server_pid" python - <<'PY' || true
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

raw = os.environ.get("AUTO_LOAD_MODEL", "").strip()
if not raw or raw.lower() in ("0", "false", "no", "off", "none"):
    sys.exit(0)

models = []
for item in re.split(r"[,;\s]+", raw):
    if item and item not in models:
        models.append(item)

host = os.environ.get("API_HOST", "127.0.0.1")
if host in ("", "0.0.0.0", "::", "[::]"):
    host = "127.0.0.1"
port = os.environ.get("API_PORT", "8000")
base = f"http://{host}:{port}"
try:
    server_pid = int(os.environ.get("SERVER_PID", "0") or 0)
except ValueError:
    server_pid = 0


def server_alive():
    if server_pid <= 0:
        return True
    try:
        os.kill(server_pid, 0)
        return True
    except OSError:
        return False


deadline = time.time() + 180
while True:
    if not server_alive():
        print("AUTO_LOAD_MODEL: API server exited before becoming ready.", flush=True)
        sys.exit(1)
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=2) as resp:
            if resp.status == 200:
                break
    except Exception:
        pass
    if time.time() > deadline:
        print("AUTO_LOAD_MODEL: timed out waiting for API server.", flush=True)
        sys.exit(1)
    time.sleep(0.5)

for model in models:
    print(f"AUTO_LOAD_MODEL: preloading model '{model}'...", flush=True)
    payload = json.dumps({"model": model}).encode("utf-8")
    request = urllib.request.Request(
        base + "/v1/models/load",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as resp:
            resp.read()
            print(f"AUTO_LOAD_MODEL: model '{model}' loaded (HTTP {resp.status}).", flush=True)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"AUTO_LOAD_MODEL: failed to load '{model}': HTTP {e.code} {body}", flush=True)
    except Exception as e:
        print(f"AUTO_LOAD_MODEL: failed to load '{model}': {e}", flush=True)
PY

if wait "$server_pid"; then
    exit 0
else
    status=$?
    exit "$status"
fi
