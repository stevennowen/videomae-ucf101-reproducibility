import platform
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def describe_environment(disk_path: Path) -> dict:
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    nvcc = shutil.which("nvcc")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "gpu": gpu.name if gpu else None,
        "vram_gb": round(gpu.total_memory / 2**30, 2) if gpu else None,
        "nvcc": subprocess.check_output([nvcc, "--version"], text=True).strip() if nvcc else None,
        "free_disk_gb": round(shutil.disk_usage(disk_path).free / 2**30, 1),
    }
