"""Five CAM methods for one complete MIL knee, retaining its other patches.

Gradient formulas follow pytorch-grad-cam. Score-CAM masks one patch at a
time, and Ablation-CAM zeros one activation channel in one patch at a time.
Both recompute the bag attention and final KL output. Unchanged embeddings
are cached only in evaluation mode, avoiding repeated CNN work on the bag.
"""
import numpy as np


METHODS = ('Grad-CAM', 'Grad-CAM++', 'Score-CAM', 'Ablation-CAM', 'Layer-CAM')


def method_description(model_name):
    if model_name in ('tiulpin', 'densenet'):
        return 'Grad-CAM'
    return 'Mean of Grad-CAM, Grad-CAM++, Score-CAM, Ablation-CAM, Layer-CAM (bag-wide scaling)'


def _capture(model, bag, layer):
    import torch
    from .adapters import expected_kl

    activations, embeddings, handles = [], [], []
    try:
        handles.append(layer.register_forward_hook(lambda m, i, o: activations.append(o)))
        handles.append(model.patch_feature_extractor.register_forward_hook(lambda m, i, o: embeddings.append(o)))
        with torch.enable_grad():
            output = model([bag.detach().requires_grad_(True)])
            logits = output[0]['kl'] if isinstance(output[0], dict) else output[0]
            target = expected_kl(logits)
            if len(activations) != 1 or len(embeddings) != 1:
                raise ValueError('MIL target layer and extractor must each run once per bag')
            a = activations[0]
            if a.ndim != 4 or a.shape[0] != len(bag):
                raise ValueError('MIL target layer must preserve patch identity')
            g, = torch.autograd.grad(target, a)
        attention = output[1].detach().reshape(-1)
        if (len(attention) != len(bag) or not torch.isfinite(attention).all()
                or (attention < 0).any() or not torch.isclose(attention.sum(), attention.new_tensor(1.), atol=1e-6)):
            raise ValueError('Invalid MIL softmax attention')
        return (a.detach(), g.detach(), embeddings[0].detach(), target.detach(),
                logits.detach().softmax(-1).cpu().numpy()[0], attention.cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()


def _replacement_scores(model, original_embeddings, patch_index, replacements):
    """Equivalent eval-mode full-model predictions for single-patch changes."""
    import torch

    logits = []
    for replacement in replacements:
        bag = original_embeddings.clone()
        bag[patch_index] = replacement
        _, aggregated = model.aggregator(bag)
        if hasattr(model, 'classifier'):
            value = model.classifier(aggregated)
        else:
            task_index = list(model.oai_task_num_classes).index('kl')
            value = model.oai_heads(aggregated)[task_index]
        logits.append(value)
    values = torch.cat(logits)
    if values.shape != (len(replacements), 5) or not torch.isfinite(values).all():
        raise ValueError('Expected finite five-class outputs from complete MIL heads')
    grades = torch.arange(5, device=values.device, dtype=values.dtype)
    return (values.softmax(-1) * grades).sum(-1)


def _gradient_maps(a, g):
    """Raw signed maps; normalization is applied once per method and knee."""
    import torch

    gradcam = (a * g.mean((-2, -1), keepdim=True)).sum(1)
    g2, g3 = g.square(), g.pow(3)
    alpha = g2 / (2 * g2 + a.sum((-2, -1), keepdim=True) * g3 + 1e-6)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    weights = (alpha * g.clamp_min(0)).sum((-2, -1), keepdim=True)
    plusplus = (weights * a).sum(1)
    layercam = (g.clamp_min(0) * a).sum(1)
    return gradcam, plusplus, layercam


def _perturbation_maps(model, bag, layer, a, embeddings, original_score, batch_size):
    import torch
    import torch.nn.functional as F

    score_maps, ablation_maps = [], []
    channels = a.shape[1]
    with torch.no_grad():
        # Verify the cached context reproduces the complete-model target.
        check = _replacement_scores(model, embeddings, 0, embeddings[:1])[0]
        if not torch.allclose(check, original_score, rtol=1e-5, atol=1e-6):
            raise ValueError('Cached MIL context does not reproduce the full-model prediction')
        for patch_index in range(len(bag)):
            masks = F.interpolate(a[patch_index:patch_index+1], size=bag.shape[-2:],
                                  mode='bilinear', align_corners=False)[0]
            lo = masks.amin((-2, -1), keepdim=True)
            span = masks.amax((-2, -1), keepdim=True) - lo
            masks = (masks - lo) / span.clamp_min(1e-7)
            masked_scores, ablated_scores = [], []
            for start in range(0, channels, batch_size):
                stop = min(start + batch_size, channels)
                masked = bag[patch_index:patch_index+1] * masks[start:stop, None]
                replacements = model.patch_feature_extractor(masked)
                masked_scores.append(_replacement_scores(model, embeddings, patch_index, replacements))

                # Each row ablates a different channel of this patch. The
                # forward hook is removed even if extraction fails.
                indices = torch.arange(start, stop, device=a.device)
                def ablate(module, inputs, output):
                    changed = output.clone()
                    changed[torch.arange(len(indices), device=output.device), indices] = 0
                    return changed
                handle = layer.register_forward_hook(ablate)
                try:
                    inputs = bag[patch_index:patch_index+1].expand(stop-start, -1, -1, -1)
                    replacements = model.patch_feature_extractor(inputs)
                finally:
                    handle.remove()
                ablated_scores.append(_replacement_scores(model, embeddings, patch_index, replacements))
            score_weights = torch.cat(masked_scores).softmax(0)
            denominator = original_score.clamp_min(torch.finfo(original_score.dtype).eps)
            ablation_weights = (original_score - torch.cat(ablated_scores)) / denominator
            score_maps.append((score_weights[:, None, None] * a[patch_index]).sum(0))
            ablation_maps.append((ablation_weights[:, None, None] * a[patch_index]).sum(0))
    return torch.stack(score_maps), torch.stack(ablation_maps)


def scaled_maps(maps):
    """Equal method weights, with one positive-maximum scale per entire bag.

    Do not min-max normalize individual patches: that discards relative patch
    relevance. Positive maps are averaged AFTER rectification so cancellation
    in the signed diagnostic map does not alter the quantitative ensemble.
    """
    if len(maps) != len(METHODS):
        raise ValueError('The MIL ensemble requires all five CAM methods')
    signed, positive, scales = [], [], []
    for raw in maps:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 3 or not np.isfinite(raw).all():
            raise ValueError('Each CAM must be a finite N,H,W patch array')
        pos = np.maximum(raw, 0)
        scale = float(pos.max())
        if scale == 0:
            scale = float(np.abs(raw).max()) or 1.
        signed.append(raw / scale)
        positive.append(pos / scale)
        scales.append(scale)
    return np.stack(signed), np.stack(positive), np.asarray(scales)


def average_maps(maps):
    signed, positive, _ = scaled_maps(maps)
    return signed.mean(axis=0), positive.mean(axis=0)


def mil_cam_ensemble(model, bag, layer_name, batch_size=16, return_components=False):
    """Return means and optionally the raw/scaled components in METHODS order."""
    import torch

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError('cam_batch_size must be a positive integer')
    if bag.ndim != 4 or len(bag) == 0 or not torch.isfinite(bag).all():
        raise ValueError('MIL input must be a nonempty finite N,C,H,W bag')
    if any(module.training for module in model.modules()):
        raise ValueError('MIL CAM ensemble requires evaluation mode')
    layer = model.get_submodule(layer_name)
    a, g, embeddings, score, probabilities, attention = _capture(model, bag, layer)
    grad, plusplus, layercam = _gradient_maps(a, g)
    scorecam, ablation = _perturbation_maps(model, bag.detach(), layer, a, embeddings, score, batch_size)
    maps = [value.cpu().numpy() for value in (grad, plusplus, scorecam, ablation, layercam)]
    signed, positive, scales = scaled_maps(maps)
    result = (signed.mean(axis=0), positive.mean(axis=0), probabilities, attention)
    if return_components:
        return (*result, dict(patch_cam_raw=np.stack(maps), patch_cam_signed=signed,
                              patch_cam_positive=positive, cam_scales=scales))
    return result
