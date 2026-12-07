"""Reproducible diagnostic controls; never mutate trained checkpoints/models."""
from copy import deepcopy
import numpy as np
from .geometry import reconstruct


def shuffled_patch_map(artifact, geometry, shape, side, seed):
    maps = artifact['patch_positive'] if 'patch_positive' in artifact else np.maximum(artifact['patch_signed'], 0)
    permutation = np.random.default_rng(seed).permutation(len(maps))
    values, support = reconstruct(maps[permutation], geometry['patch_bounds'], shape, side == 'L')
    return values, support, permutation.tolist()


def randomized_head(adapter, case, geometry, seed):
    import torch
    clone = deepcopy(adapter)
    if hasattr(clone, 'networks'):
        heads = [net.final for net in clone.networks]
    elif hasattr(clone.model, 'classifier'):
        heads = [clone.model.classifier]
    else:
        heads = [clone.model.oai_heads.head_0]
    devices = sorted({p.device.index for head in heads for p in head.parameters() if p.is_cuda})
    # Restore CPU and selected GPU RNG states; leave other GPUs untouched.
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for head in heads:
            for module in head.modules():
                if isinstance(module, torch.nn.Linear):
                    module.reset_parameters()
        return clone.attribute(case, geometry)
