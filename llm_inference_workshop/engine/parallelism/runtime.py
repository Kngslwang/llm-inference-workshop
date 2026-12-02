"""Device and process-group lifetime for torchrun inference."""

from contextlib import contextmanager
import os

import torch
import torch.distributed as dist


@contextmanager
def inference_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> to run on CPU.")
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
