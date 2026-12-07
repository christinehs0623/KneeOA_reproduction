"""Geometry preparation primitives. Anatomical definitions must be supplied and reviewed."""
import numpy as np
from PIL import Image, ImageDraw
from .core import REGIONS


def training_patch_bounds(landmarks, indices, raw_shape):
    """Match shape_patch_kl.ipynb int truncation and Python slicing, per image.

    Returns effective extraction bounds, including Python negative-index semantics.
    Crops omitted by training must not be supplied in indices.
    """
    h, w = raw_shape
    half = 100 / np.sqrt(3560 * 4320) * np.sqrt(h * w) / 2
    bounds = []
    for index in indices:
        if int(index) != index or not 0 <= index < len(landmarks):
            raise ValueError('Invalid source landmark index')
        x, y = landmarks[int(index)]
        x0, x1, _ = slice(int(x-half), int(x+half)).indices(w)
        y0, y1, _ = slice(int(y-half), int(y+half)).indices(h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError('Source index corresponds to an omitted empty training crop')
        bounds.append([x0, y0, x1, y1])
    return bounds


def polygon_mask(raw_shape, polygon_xy):
    if len(polygon_xy) < 3 or not np.isfinite(polygon_xy).all():
        raise ValueError('A finite anatomical polygon with >=3 vertices is required')
    im = Image.new('1', (raw_shape[1], raw_shape[0]))
    ImageDraw.Draw(im).polygon([tuple(x) for x in polygon_xy], fill=1)
    return np.array(im, dtype=bool)


def save_geometry(path, knee_id, raw_shape, region_polygons, domain_polygon):
    """Rasterize reviewed, frozen raw-DICOM polygons. Pillow includes boundary pixels."""
    if set(region_polygons) != set(REGIONS):
        raise ValueError('Supply six separate justified regions, including separate JSN polygons')
    arrays = {r: polygon_mask(raw_shape, region_polygons[r]) for r in REGIONS}
    arrays.update(id=np.array(knee_id), domain=polygon_mask(raw_shape, domain_polygon))
    np.savez_compressed(path, **arrays)


def legacy_region_indices(side):
    """Original groups, retained as diagnostic patch groups, not validated lesion masks."""
    inclusive = lambda a, b: set(range(a, b + 1))
    if side == 'L':
        groups = [inclusive(12,17), inclusive(18,25), inclusive(46,55), inclusive(58,64)]
        jsn = [groups[0] | groups[2], groups[1] | groups[3]]
    elif side == 'R':
        groups = [inclusive(10,17), inclusive(19,26), inclusive(44,53), inclusive(55,68)]
        jsn = [inclusive(11,17) | inclusive(48,52), inclusive(19,24) | inclusive(55,63)]
    else:
        raise ValueError('Expected L or R')
    return dict(zip(REGIONS, groups + jsn))


def legacy_patch_masks(case, geometry):
    """Integrate each union of original-group patch footprints once, without overlap inflation."""
    groups = legacy_region_indices(case['side'])
    shape = tuple(case['raw_shape'])
    arrays = {r: np.zeros(shape, bool) for r in REGIONS}
    domain = np.zeros(shape, bool)
    ids, bounds = geometry['patch_ids'], geometry['patch_bounds']
    if not ids or len(ids) != len(bounds) or len(set(ids)) != len(ids):
        raise ValueError('Invalid actual patch identity/bounds')
    for index, (x0, y0, x1, y1) in zip(ids, bounds):
        if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError('Extraction bounds must be inside the actual image')
        domain[y0:y1, x0:x1] = True
        for region, members in groups.items():
            if index in members:
                arrays[region][y0:y1, x0:x1] = True
    arrays['domain'] = domain
    return arrays
