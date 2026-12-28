"""Hardware and environment check; runs before downloading any models."""
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

def check():
    info = {"python": sys.version.split()[0], "os": platform.platform(),
            "architecture": platform.machine(), "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 1e9, 2)}
    if sys.platform == "darwin":
        p = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
        if p.returncode == 0:
            info["ram_gb"] = round(int(p.stdout.strip()) / 1024**3, 1)
    try:
        import torch
        info.update(torch=torch.__version__, mps=torch.backends.mps.is_available(),
                    cuda=torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_ram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        info["recommended_device"] = "cuda" if info["cuda"] else "mps" if info["mps"] else "cpu"
    except ImportError:
        info["torch"] = "not installed"
    return info

if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
