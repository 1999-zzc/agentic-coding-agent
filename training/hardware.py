"""硬件只读探测与明确标为估计的资源口径，不创建云资源。"""

import importlib.util
import json
import platform
import shutil
import subprocess
from typing import Any

from training.model_registry import dependencies


def probe() -> dict[str, Any]:
    result: dict[str, Any] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "memory_bytes": None,
        "cpu_cores": None,
        "chip": None,
        "gpu_cores": None,
        "docker": shutil.which("docker"),
        "torch_mps_available": None,
        "torch_cuda_available": None,
        "paid_resources_started": False,
        "dependencies": dependencies(rl=True),
        "probe_errors": [],
    }
    if platform.system() == "Darwin":
        for key, query in [
            ("memory_bytes", "hw.memsize"),
            ("cpu_cores", "hw.ncpu"),
            ("chip", "machdep.cpu.brand_string"),
        ]:
            try:
                r = subprocess.run(
                    ["sysctl", "-n", query], capture_output=True, text=True, timeout=5, check=True
                )
                result[key] = int(r.stdout.strip()) if key != "chip" else r.stdout.strip()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                result["probe_errors"].append({"probe": query, "error": type(exc).__name__})
        try:
            r = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            rows = json.loads(r.stdout).get("SPDisplaysDataType", [])
            result["gpu_cores"] = int(rows[0]["sppci_cores"]) if rows else None
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
    if importlib.util.find_spec("torch"):
        import torch

        result["torch_mps_available"] = torch.backends.mps.is_available()
        result["torch_cuda_available"] = torch.cuda.is_available()
    return result


def memory_estimate(
    *,
    parameters: int = 751632384,
    lora_parameters: int = 1146880,
    base_bytes: int = 4,
    reference_copies: int = 0,
    activation_gib_assumption: float = 4,
) -> dict[str, Any]:
    if (
        min(parameters, lora_parameters, base_bytes) < 1
        or reference_copies < 0
        or activation_gib_assumption < 0
    ):
        raise ValueError("内存估计输入非法")
    base = parameters * base_bytes * (1 + reference_copies)
    adapter = lora_parameters * 16  # FP32权重/梯度与Adam两状态的粗略口径
    return {
        "kind": "formula_estimate_not_measurement",
        "base_bytes": base,
        "lora_adam_bytes": adapter,
        "activation_gib_assumption": activation_gib_assumption,
        "subtotal_gib": (base + adapter) / (1024**3) + activation_gib_assumption,
        "excludes": "OS、缓存、内存碎片、框架工作区；不保证适配或训练耗时",
        "training_seconds_estimate": None,
        "cost_estimate": None,
    }
