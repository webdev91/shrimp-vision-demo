"""Keep the laptop cool: pause heavy work when the GPU passes a temperature limit."""
from __future__ import annotations

import os
import subprocess
import time


def gpu_temp() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def gpu_busy_by_others() -> bool:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        pids = {int(x) for x in out.split() if x.strip().isdigit()}
        return bool(pids - {os.getpid()})  # our own CUDA context does not count
    except Exception:
        return False


def cool_down(limit: int = 85, pause_s: int = 600, log=print) -> None:
    t = gpu_temp()
    while t is not None and t > limit:
        log(f"[thermal] GPU at {t} C > {limit} C: pausing {pause_s // 60} min")
        time.sleep(pause_s)
        t = gpu_temp()


def wait_for_free_gpu(poll_s: int = 60, log=print) -> None:
    while gpu_busy_by_others():
        log("[thermal] another process is using the GPU; waiting")
        time.sleep(poll_s)
