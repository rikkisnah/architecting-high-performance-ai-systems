# #ai-assisted with Claude (Anthropic) with human supervision
"""Print the compatibility inventory of this machine as JSON.

Run: python compat_inventory.py
"""
import json
import subprocess

import torch


def driver_version():
    cmd = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        return subprocess.check_output(cmd, text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError) as err:
        return f"unavailable: {err}"


def inventory():
    cuda_ok = torch.cuda.is_available()
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "hip": torch.version.hip,
        "cuda_available": cuda_ok,
        "device": torch.cuda.get_device_name(0) if cuda_ok else None,
        "capability": torch.cuda.get_device_capability(0) if cuda_ok else None,
        "cudnn": torch.backends.cudnn.version(),
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "driver": driver_version(),
        "arch_list": torch.cuda.get_arch_list(),
    }


def main():
    print(json.dumps(inventory(), indent=2))


if __name__ == "__main__":
    main()
