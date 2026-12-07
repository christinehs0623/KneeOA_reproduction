"""Audited crop rules from KneeOARSIGrading_Tiulpin/knee_box_OAI.py and knee_bbox.py."""
from pathlib import Path
import numpy as np
from PIL import Image


def branch_boxes(crop_size=128):
    """Square windows in the oriented 300px knee, anchored at its outer edges.

    Keep the historical vertical center (164) where possible. Wider windows
    overlap: the overlap is genuinely observed by both branches.
    """
    if isinstance(crop_size, bool) or not isinstance(crop_size, int) or not 128 <= crop_size <= 300:
        raise ValueError('Tiulpin branch_crop_size must be an integer from 128 to 300')
    y0 = min(max(164 - crop_size // 2, 0), 300 - crop_size)
    return ((0, y0, crop_size, y0 + crop_size),
            (300 - crop_size, y0, 300, y0 + crop_size))


def branch_inputs(image, crop_size=128):
    """Return two 128px model inputs and their actual source windows."""
    if image.size != (300, 300):
        raise ValueError('Tiulpin branch extraction requires the oriented 300x300 knee')
    boxes = branch_boxes(crop_size)
    views = []
    for i, box in enumerate(boxes):
        view = image.crop(box)
        if crop_size != 128:
            view = view.resize((128, 128), Image.Resampling.BICUBIC)
        if i == 1:
            view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        views.append(view)
    return views, boxes


def field_of_view(spec):
    size = spec.get('branch_crop_size', 128)
    return dict(branch_crop_size=size, branch_boxes=branch_boxes(size), input_size=128,
                variant='historical' if size == 128 else 'wider_context_experimental')


def read_points(path):
    # The original parse_pts returns float32; preserve rounding before bbox construction.
    inside, values = False, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line == '{':
            inside = True
        elif line == '}':
            break
        elif inside and line:
            values.append([float(x) for x in line.split()])
    a = np.asarray(values, dtype=np.float32)
    if a.shape != (74, 2) or not np.isfinite(a).all():
        raise ValueError(f'Expected 74 finite raw-DICOM landmarks: {path}')
    return a


def crop_bounds(landmarks, raw_shape, row_spacing):
    h, w = raw_shape
    if not np.isfinite(row_spacing) or row_spacing <= 0:
        raise ValueError('Positive DICOM row spacing is required')
    cx = (float(landmarks[:, 0].min()) + float(landmarks[:, 0].max())) / 2
    cy = (float(landmarks[:, 1].min()) + float(landmarks[:, 1].max())) / 2
    half = 140.0 / row_spacing / 2
    # Original clamp uses w-1/h-1, then int truncation, then half-open NumPy slicing.
    box = [int(max(0, cx-half)), int(max(0, cy-half)),
           int(min(w-1, cx+half)), int(min(h-1, cy+half))]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('Empty Tiulpin crop')
    return box


def recreate_png(ds, bounds):
    """Reconstruct the historical 8-bit PNG in memory. Never writes source images."""
    a = ds.pixel_array.astype(np.float32)
    try:
        wc, ww = ds.WindowCenter, ds.WindowWidth
        wc = float(wc[0]) if hasattr(wc, '__len__') and not isinstance(wc, str) else float(wc)
        ww = float(ww[0]) if hasattr(ww, '__len__') and not isinstance(ww, str) else float(ww)
        a = np.clip(a, wc-ww/2, wc+ww/2)
    except AttributeError:
        pass
    lo, hi = a.min(), a.max()
    if hi > lo:
        a = (a-lo)/(hi-lo)*255.0
    a = a.astype(np.uint8)
    x0, y0, x1, y1 = bounds
    a = a[y0:y1, x0:x1]
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip(a, lo, hi)
    a = ((a-a.min())/max(a.max()-a.min(), 1e-6)*255).astype(np.uint8)
    return np.array(Image.fromarray(a).resize((310, 310), Image.Resampling.BILINEAR))


def verify_saved_png(case, geometry):
    import pydicom
    ds = pydicom.dcmread(case['dicom'])
    if [int(ds.Rows), int(ds.Columns)] != case['raw_shape']:
        raise ValueError('DICOM dimensions differ from transform manifest')
    actual = crop_bounds(read_points(geometry['landmarks_path']), case['raw_shape'], float(ds.PixelSpacing[0]))
    if actual != geometry['dicom_crop_bounds']:
        raise ValueError('Tiulpin crop bounds no longer match source landmarks/spacing')
    expected = recreate_png(ds, actual)
    with Image.open(case['png']) as im:
        observed = np.array(im.convert('L'))
    if observed.shape != expected.shape or not np.array_equal(observed, expected):
        raise ValueError('Saved PNG does not match recovered Tiulpin preprocessing; refusing unverified alignment')
    return {'status': 'pixel_exact', 'max_abs_error': 0, 'bounds': actual}
