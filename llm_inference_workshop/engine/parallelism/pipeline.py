"""Place contiguous decoder stages on different GPUs in one process."""

import torch
import torch.distributed as dist


def stage_transfer(tensor, device):
    """Use host-staged copies so placement does not depend on reliable CUDA P2P."""
    return tensor if tensor.device == device else tensor.cpu().to(device)


def place_pipeline(model, entry_device):
    if (entry_device.type != "cuda" or torch.cuda.device_count() < 2
            or (dist.is_initialized() and dist.get_world_size() > 1)):
        raise ValueError("pipeline placement requires one process and at least two visible CUDA GPUs")
    body = model.model
    if len(body.layers) < 2:
        raise ValueError("pipeline placement requires at least two decoder layers")
    entry = torch.cuda.current_device() if entry_device.index is None else entry_device.index
    indices = [entry, *(index for index in range(torch.cuda.device_count()) if index != entry)]
    devices = [torch.device("cuda", index) for index in indices[:len(body.layers)]]
    stages = tuple(devices[index * len(devices) // len(body.layers)] for index in range(len(body.layers)))
    body.embed_tokens.to(devices[0])
    body.rotary_emb.to(devices[0])
    for layer, device in zip(body.layers, stages):
        layer.to(device)
    body.norm.to(stages[-1])
    model.lm_head.to(devices[0])
    body.pipeline_devices = stages
    body.pipeline_transfer = stage_transfer
    return model
