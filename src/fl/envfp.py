"""Environment fingerprint (the forensic replay requires the same training environment).

A pinned environment (requirements.lock.txt) plus this fingerprint plays the role of the container image:
  fingerprint = SHA-256( GPU model || driver version || Python version || PyTorch / CUDA / cuDNN versions ||
                         deterministic settings || hash of requirements.lock.txt )
Hospitals record it in their training logs; before a replay the replay node checks that its own fingerprint matches the
log and refuses to replay otherwise (verdict "environment mismatch", the hospital is not judged as cheating).
Usage: python src/fl/envfp.py   prints the items and the fingerprint
"""
import functools
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[2]
LOCK_FILE = PROJECT / "env" / "requirements.lock.txt"


def _driver() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return out[0] if out else "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


@functools.lru_cache(maxsize=1)
def items() -> dict:
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "driver": _driver(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "deterministic": {"cudnn.deterministic": True, "cudnn.benchmark": False, "amp": "bf16"},
        "lock_sha256": hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest() if LOCK_FILE.exists() else "?",
    }


@functools.lru_cache(maxsize=1)
def fingerprint() -> str:
    return hashlib.sha256(json.dumps(items(), sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    print(json.dumps(items(), indent=2, ensure_ascii=False))
    print("fingerprint:", fingerprint())
