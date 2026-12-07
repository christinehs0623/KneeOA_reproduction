"""DenseNet-161 inference matching grading-knee-oa-using-densenets/test.py."""
import numpy as np
from PIL import Image

from .geometry import crop_resize_matrix, reconstruct


def test_transform():
    # ImageFolder loads RGB; Resize's default PIL interpolation is bilinear.
    from torchvision.transforms import v2 as transforms
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(.5, .5, .5), std=(.5, .5, .5)),
    ])


def crop_bounds(landmarks, raw_shape, padding=20):
    """Exact float32 landmark rule from HCGN_Sid/process_knees.py."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (74, 2) or not np.isfinite(points).all():
        raise ValueError('Expected 74 finite raw-DICOM landmarks')
    h, w = raw_shape
    low = float(points[:, 1].min()) - padding
    high = float(points[:, 1].max()) + padding
    center, half = (low + high) / 2, (high - low) / 3
    bounds = [int(max(0, float(points[:, 0].min()) - 50)), int(max(0, center - half)),
              int(min(w - 1, float(points[:, 0].max()) + 50)), int(min(h - 1, center + half))]
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError('Empty DenseNet crop')
    return bounds


def recreate_png(ds, bounds):
    """Historical DICOM windowing and full-image min/max scaling before cropping."""
    a = ds.pixel_array.astype(np.float32)
    try:
        from pydicom.multival import MultiValue
        wc, ww = ds.WindowCenter, ds.WindowWidth
        wc = float(wc[0]) if isinstance(wc, MultiValue) else float(wc)
        ww = float(ww[0]) if isinstance(ww, MultiValue) else float(ww)
        a = np.clip(a, wc - ww / 2, wc + ww / 2)
    except AttributeError:
        pass
    if a.max() <= a.min():
        raise ValueError('Constant DICOM cannot reproduce historical min/max scaling')
    a = ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)
    x0, y0, x1, y1 = bounds
    return a[y0:y1, x0:x1]


def verify_saved_png(case, geometry):
    import pydicom
    from .core import digest
    from .tiulpin_preprocessing import read_points

    if digest(geometry['landmarks_path']) != geometry['landmarks_sha256']:
        raise ValueError('DenseNet source landmarks changed')
    ds = pydicom.dcmread(case['dicom'])
    if [int(ds.Rows), int(ds.Columns)] != case['raw_shape']:
        raise ValueError('DICOM dimensions differ from DenseNet transform manifest')
    bounds = crop_bounds(read_points(geometry['landmarks_path']), case['raw_shape'],
                         geometry.get('bbox_padding', 20))
    if bounds != geometry['dicom_crop_bounds']:
        raise ValueError('DenseNet crop bounds differ from source landmarks')
    expected = recreate_png(ds, bounds)
    with Image.open(case['densenet_png']) as im:
        observed = np.array(im.convert('L'))
    if observed.shape != expected.shape or not np.array_equal(observed, expected):
        raise ValueError('Saved PNG does not match recovered DenseNet preprocessing')
    return dict(status='pixel_exact', max_abs_error=0, bounds=bounds)


class DenseNetAdapter:
    def __init__(self, name, spec):
        import torch
        from torchvision.models import densenet161
        from .adapters import strict_load
        from .core import normalization

        self.spec = spec
        if spec['preprocessing'] != 'rgb_resize224_tensor_normalize_half':
            raise ValueError('DenseNet requires the RGB 224x224 test.py preprocessing')
        mean, std = normalization(spec['normalization'], 3)
        if mean != [.5] * 3 or std != [.5] * 3:
            raise ValueError('DenseNet test.py requires mean/std of 0.5 in all three channels')
        model = densenet161(weights=None)  # checkpoint supplies every weight; no downloads
        model.classifier = torch.nn.Linear(model.classifier.in_features, 5)
        self.device = spec.get('device', 'cuda:1')
        self.model = strict_load(model, spec['checkpoint'], spec.get('key_rename')).to(self.device)
        self.transform = test_transform()

    def attribute(self, case, geometry):
        from .adapters import gradcam

        if self.spec.get('verify_png_reconstruction'):
            verify_saved_png(case, geometry)
        bounds = geometry['dicom_crop_bounds']
        h, w = case['raw_shape']
        if (len(bounds) != 4 or any(int(v) != v for v in bounds)
                or not 0 <= bounds[0] < bounds[2] <= w
                or not 0 <= bounds[1] < bounds[3] <= h):
            raise ValueError('DenseNet requires valid integer DICOM crop bounds')
        with Image.open(case['densenet_png']) as im:
            if [im.height, im.width] != geometry['png_shape']:
                raise ValueError('DenseNet PNG dimensions differ from transform provenance')
            tensor = self.transform(im.convert('RGB')).unsqueeze(0).to(self.device).requires_grad_(True)
        if any(m.training for m in self.model.modules()):
            raise ValueError('DenseNet attribution requires evaluation mode')
        maps, probabilities, _ = gradcam(lambda: (self.model(tensor), None),
                                         [self.model.get_submodule(self.spec.get('target_layer', 'features.norm5'))])
        if len(maps) != 1 or maps[0].shape[0] != 1:
            raise ValueError('Expected one DenseNet feature map')
        signed = maps[0][0]
        # test.py never flips left knees. Resize the CAM into its original crop once.
        raw_signed, support = reconstruct([signed], [bounds], case['raw_shape'])
        positive, _ = reconstruct([np.maximum(signed, 0)], [bounds], case['raw_shape'])
        return dict(positive=positive, signed=raw_signed, support=support, probabilities=probabilities,
                    model_signed=signed, model_positive=np.maximum(signed, 0),
                    raw_to_model=crop_resize_matrix(bounds, (224, 224)))
