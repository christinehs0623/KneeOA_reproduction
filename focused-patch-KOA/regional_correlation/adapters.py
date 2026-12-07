"""Complete-model expected-KL CAM adapters. Model imports are lazy."""
import numpy as np
from .core import normalization
from .geometry import resize, reconstruct, crop_resize_matrix, to_raw


def strict_load(model, path, rename=None):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    if rename:
        mapped = {rename.get(k, k): v for k, v in state.items()}
        if len(mapped) != len(state):
            raise ValueError('Checkpoint key mapping collides')
        state = mapped
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def expected_kl(logits):
    import torch
    if logits.shape != (1, 5) or not torch.isfinite(logits).all():
        raise ValueError('Expected one finite five-class final KL output')
    return (logits.softmax(-1) * torch.arange(5, device=logits.device)).sum()


def gradcam(forward, layers):
    """Capture every layer invocation (including shared branches); no parameter gradients."""
    import torch
    activations, handles = [], []
    def capture(module, inputs, output):
        activations.append(output)
    try:
        for layer in layers:
            handles.append(layer.register_forward_hook(capture))
        with torch.enable_grad():
            logits, attention = forward()
            target = expected_kl(logits)
            if not activations:
                raise ValueError('Attribution target layers were not called')
            gradients = torch.autograd.grad(target, activations)
            signed = [(a * g.mean((-2, -1), keepdim=True)).sum(1).detach().cpu().numpy()
                      for a, g in zip(activations, gradients)]
        return signed, logits.detach().softmax(-1).cpu().numpy()[0], attention
    finally:
        for handle in handles:
            handle.remove()


def mil_cam(model, bag, layer_name):
    import torch
    if bag.ndim != 4 or bag.shape[0] == 0 or not torch.isfinite(bag).all():
        raise ValueError('MIL input must be a nonempty finite N,C,H,W bag')
    layer = model.get_submodule(layer_name)
    if any(m.training for m in model.modules()):
        raise ValueError('Attribution requires evaluation mode')
    def forward():
        output = model([bag.requires_grad_(True)])
        logits = output[0]['kl'] if isinstance(output[0], dict) else output[0]
        attention = output[1].detach().cpu().numpy().reshape(-1)
        if len(attention) != len(bag) or not np.isfinite(attention).all() or (attention < 0).any() or not np.isclose(attention.sum(), 1, atol=1e-6):
            raise ValueError('Invalid MIL softmax attention')
        return logits, attention
    maps, probs, attention = gradcam(forward, [layer])
    if len(maps) != 1 or len(maps[0]) != len(bag):
        raise ValueError('Layer must preserve patch identity')
    return maps[0], probs, attention


class MILAdapter:
    def __init__(self, name, spec):
        from torchvision import transforms
        from OARSI_folder.model import CompleteMILModel, CompleteMILModel_MultiTask_imedslab

        self.spec = spec
        mean, std = normalization(spec['normalization'], 1)
        if spec['preprocessing'] != 'scale_clip_pil_tensor_normalize':
            raise ValueError('Explicit training-compatible MIL preprocessing is required')
        self.transform = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(),
                                             transforms.Normalize(mean, std)])
        if name == 'kl_only':
            model = CompleteMILModel(spec.get('embedding_dim', 128), 5, 'attention')
        else:
            tasks = {'kl': 5, 'jsnm': 4, 'jsnl': 4, 'osfm': 4, 'ostm': 4, 'ostl': 4, 'osfl': 4}
            model = CompleteMILModel_MultiTask_imedslab(spec.get('embedding_dim', 128), tasks, 'attention')
        self.device = spec.get('device', 'cuda:1')
        self.model = strict_load(model, spec['checkpoint'], spec.get('key_rename')).to(self.device)

    def attribute(self, case, geometry):
        import h5py
        import torch

        with h5py.File(self.spec['dataset'], 'r') as f:
            group = f[case['id']]
            patches = group['patches'][:]
            indices = group['patch_source_point_indices'][:]
            kl = group['kl_grade'][0]

        if kl not in (0, 1, 2, 3, 4) or patches.ndim != 4 or patches.shape[-1] != 1 or len(patches) == 0:

            raise ValueError('Invalid or empty patch bag')
        if not np.array_equal(indices, geometry['patch_ids']) or len(set(indices.tolist())) != len(patches):
            raise ValueError('Patch source indices do not match extraction metadata')
        
        if len(geometry['patch_bounds']) != len(patches):
            raise ValueError('Patch bounds/count mismatch')
        maximum = self.spec['max_pixel_value']
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError('max_pixel_value must match training scaling')
        
        bag = torch.stack([self.transform(torch.from_numpy(np.clip(p / maximum, 0, 1).transpose(2, 0, 1)).float()) for p in patches]).to(self.device)
        from .mil_ensemble import mil_cam_ensemble, METHODS
        signed, patch_positive, probs, attention, components = mil_cam_ensemble(
            self.model, bag, self.spec['target_layer'], self.spec.get('cam_batch_size', 16),
            return_components=True)
        positive, support = reconstruct(patch_positive, geometry['patch_bounds'], case['raw_shape'], case['side'] == 'L')
        raw_signed, _ = reconstruct(signed, geometry['patch_bounds'], case['raw_shape'], case['side'] == 'L')
        return dict(positive=positive, signed=raw_signed, support=support, probabilities=probs,
                    patch_signed=signed, patch_positive=patch_positive, cam_components=np.array(METHODS),
                    attention=attention, patch_ids=indices, **components)


class TiulpinAdapter:
    """Strict-loaded KneeNets, with explicitly configured source field of view."""
    def __init__(self, name, spec):
        import sys
        from pathlib import Path
        import torch
        self.spec = spec
        from .tiulpin_preprocessing import field_of_view
        self.field_of_view = field_of_view(spec)
        root = Path(spec['deepknee_root']).resolve()
        if not (root / 'ouludeepknee/train/model.py').is_file():
            raise ValueError('Set deepknee_root to the audited DeepKnee source repository')
        sys.path.insert(0, str(root))
        
        from ouludeepknee.train.model import KneeNet
        self.device = spec.get('device', 'cuda:1')
        self.mean, self.std = normalization(spec['normalization'], 1)
        # Deliberately preserve the repeated checkpoint and three-network structure.
        snapshots = [spec['checkpoint']] * 3
        self.networks = [strict_load(KneeNet(spec.get('base_width', 32), .2, False), p,
                                    spec.get('key_rename')).to(self.device) for p in snapshots]

    def attribute(self, case, geometry):
        import torch
        from PIL import Image
        if self.spec['preprocessing'] != 'png8_resize350_flip_left_crop300_pair128':
            raise ValueError('Unsupported Tiulpin preprocessing')
        if self.spec.get('verify_png_reconstruction'):
            from .tiulpin_preprocessing import verify_saved_png
            verify_saved_png(case, geometry)
        with Image.open(case['png']) as im:
            im = im.convert('L')
            if list(im.size[::-1]) != geometry['png_shape']:
                raise ValueError('PNG dimensions differ from transform provenance')
            im = im.resize((350, 350), Image.Resampling.BICUBIC)
        if case['side'] == 'L':
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        im = im.crop((25, 25, 325, 325))
        from .tiulpin_preprocessing import branch_inputs
        views, boxes = branch_inputs(im, self.field_of_view['branch_crop_size'])
        def tensor(a):
            return ((torch.from_numpy(np.array(a, dtype=np.float32) / 255)[None, None] - self.mean[0]) / self.std[0]).to(self.device).requires_grad_(True)
        lateral, medial = (tensor(view) for view in views)
        def forward():
            # Historical inference sums logits, then applies softmax (no division by 3).
            return sum(net(lateral, medial) for net in self.networks), None
        maps, probs, _ = gradcam(forward, [net.branch.block3 for net in self.networks])
        if len(maps) != 6:
            raise ValueError('Expected two branch maps for each of three networks')
        signed, positive, support = tiulpin_canvas(maps, boxes)
        # Exact original integer DICOM crop is mandatory; never infer it from landmarks.
        raw_to_png = crop_resize_matrix(geometry['dicom_crop_bounds'], geometry['png_shape'])
        raw_to_350 = crop_resize_matrix((0, 0, geometry['png_shape'][1], geometry['png_shape'][0]), (350, 350), case['side'] == 'L') @ raw_to_png
        raw_to_300 = np.array([[1, 0, -25], [0, 1, -25], [0, 0, 1]]) @ raw_to_350
        raw_positive, valid = to_raw(positive, support, case['raw_shape'], raw_to_300)
        raw_signed, _ = to_raw(signed, support, case['raw_shape'], raw_to_300)
        return dict(positive=raw_positive, signed=raw_signed, support=valid, probabilities=probs,
                    raw_to_model=raw_to_300)


def tiulpin_canvas(maps, boxes):
    """Undo branch resizing/flipping; add genuine contributions in shared pixels."""
    signed = np.zeros((300, 300))
    positive = np.zeros_like(signed)
    support = np.zeros_like(signed, dtype=bool)
    if len(maps) != 6 or len(boxes) != 2:
        raise ValueError('Expected two branch maps for each of three networks')
    # Gradients already include the logit sum; add each contribution once.
    for i in range(0, 6, 2):
        for j, (x0, y0, x1, y1) in enumerate(boxes):
            a = maps[i+j][0]
            if j:
                a = np.fliplr(a)
            shape = (y1-y0, x1-x0)
            signed[y0:y1, x0:x1] += resize(a, shape)
            positive[y0:y1, x0:x1] += resize(np.maximum(a, 0), shape)
            support[y0:y1, x0:x1] = True
    return signed, positive, support


def make_adapter(name, spec):
    try:
        import torch
        if not spec.get('normalization_evidence'):
            raise ValueError('A checkpoint-associated normalization evidence record is required')
        torch.use_deterministic_algorithms(True)
        if name == 'densenet':
            from .densenet import DenseNetAdapter
            return DenseNetAdapter(name, spec)
        if name == 'tiulpin':
            return TiulpinAdapter(name, spec)
        if name in ('kl_only', 'kl_oarsi'):
            return MILAdapter(name, spec)
        raise ValueError(f'Unknown model: {name}')
    except ImportError as exc:
        raise RuntimeError('Install requirements-correlation.txt and the repository model dependencies before inference') from exc
