"""Small training utilities shared by the research stages."""

import resource
import sys

import torch


def synchronize(device):
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.synchronize()
    elif kind == "cuda":
        torch.cuda.synchronize(device)


def memory_sample(device):
    kind = torch.device(device).type
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_bytes": int(rss * (1 if sys.platform == "darwin" else 1024))}
    if kind == "mps":
        result.update(driver_bytes=torch.mps.driver_allocated_memory(), tensor_bytes=torch.mps.current_allocated_memory())
    elif kind == "cuda":
        result.update(driver_bytes=torch.cuda.max_memory_reserved(device), tensor_bytes=torch.cuda.max_memory_allocated(device))
    return result


def scheduler_for(optimizer, cfg):
    options = cfg.get("schedule")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **options) if options else None


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def atomic_save(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
