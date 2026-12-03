"""Device and process-group lifetime for LLM Inference Workshop."""

from contextlib import contextmanager
from functools import lru_cache
import os
import platform
import subprocess

import torch
import torch.distributed as dist


class BackendDevice:
    """Lightweight device descriptor for non-PyTorch backends such as Apple MLX."""

    def __init__(self, type: str, index: int | None = None):
        self.type = type
        self.index = index

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"

    def __repr__(self) -> str:
        return f"BackendDevice(type={self.type!r}, index={self.index!r})"

    def __eq__(self, other) -> bool:
        if isinstance(other, BackendDevice):
            return self.type == other.type and self.index == other.index
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.type, self.index))


MLX_DEVICE = BackendDevice("mlx")


def mps_is_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def mlx_is_available() -> bool:
    try:
        import mlx.core as mx
    except ImportError:
        return False
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


@lru_cache(maxsize=1)
def _apple_chip_name() -> str:
    try:
        name = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if name:
            return name
    except Exception:
        pass
    return platform.processor() or "Apple Silicon"


def device_name(device) -> str:
    device_type = getattr(device, "type", str(device).split(":")[0])
    if device_type == "cuda":
        return torch.cuda.get_device_name(device)
    if device_type == "mps":
        return f"{_apple_chip_name()} (MPS)"
    if device_type == "mlx":
        try:
            import mlx.core as mx

            info = mx.device_info() if hasattr(mx, "device_info") else {}
            chip = info.get("device_name") or _apple_chip_name()
        except Exception:
            chip = _apple_chip_name()
        return f"{chip} (MLX)"
    return "CPU"


def synchronize_device(device) -> None:
    device_type = getattr(device, "type", str(device).split(":")[0])
    if device_type == "cuda":
        torch.cuda.synchronize(device)
    elif device_type == "mps":
        if mps_is_available():
            torch.mps.synchronize()
    elif device_type == "mlx":
        try:
            import mlx.core as mx

            mx.synchronize()
        except ImportError:
            pass


def resolve_device_name(name: str) -> str:
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_is_available():
            return "mps"
        return "cpu"
    return name


def generation_device(name: str) -> torch.device:
    resolved = resolve_device_name(name)
    if resolved == "mlx":
        raise ValueError("mlx is not a PyTorch device; use InferenceEngine.from_pretrained or inference_device('mlx')")
    device = torch.device(resolved)
    if device.type == "cuda" and not torch.cuda.is_available():
        if mps_is_available():
            raise RuntimeError(
                "CUDA is unavailable. Set <device>mps</device>, <device>cpu</device>, or <device>auto</device>."
            )
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> or <device>auto</device> to run on CPU.")
    if device.type == "mps" and not mps_is_available():
        raise RuntimeError("MPS is unavailable. Set <device>cpu</device> or <device>auto</device> to run on CPU.")
    return device


def resolve_target_device(target):
    if target == "mlx" or getattr(target, "type", None) == "mlx":
        try:
            import mlx.core as mx
        except ImportError as error:
            raise RuntimeError(
                "MLX is unavailable. Install optional Mac dependencies with pip install '.[mlx]'."
            ) from error
        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal backend is unavailable on this machine.")
        return MLX_DEVICE
    return generation_device(str(target))


@contextmanager
def inference_device(name):
    if name == "mlx":
        if int(os.environ.get("WORLD_SIZE", "1")) > 1 or dist.is_initialized():
            raise RuntimeError("MLX does not support multi-rank torchrun execution")
        yield resolve_target_device("mlx")
        return
    device = generation_device(name)
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1 or dist.is_initialized():
        yield device
        return
    if device.type == "cuda":
        if device.index is not None:
            raise ValueError("use <device>cuda</device> with torchrun so each rank picks its GPU")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    if device.type == "cuda":
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        dist.init_process_group(backend="gloo")
    try:
        yield device
    finally:
        dist.destroy_process_group()


def is_primary():
    return not dist.is_initialized() or dist.get_rank() == 0
