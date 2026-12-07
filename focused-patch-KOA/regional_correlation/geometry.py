"""Pixel centers are integer coordinates; crop bounds are half-open (x0,y0,x1,y1)."""
import numpy as np
from scipy.ndimage import map_coordinates


def resize(a, shape):
    """Bilinear, half-pixel resize, preserving raw amplitude."""
    h, w = a.shape
    y, x = np.meshgrid((np.arange(shape[0]) + .5) * h / shape[0] - .5,
                       (np.arange(shape[1]) + .5) * w / shape[1] - .5, indexing='ij')
    return map_coordinates(np.asarray(a, dtype=float), [y, x], order=1, mode='nearest')


def crop_resize_matrix(bounds, shape, flip=False):
    x0, y0, x1, y1 = bounds
    h, w = shape
    if x1 <= x0 or y1 <= y0 or min(shape) <= 0:
        raise ValueError('Invalid crop/resize geometry')
    sx, sy = w / (x1 - x0), h / (y1 - y0)
    m = np.array([[sx, 0, sx * (.5 - x0) - .5],
                  [0, sy, sy * (.5 - y0) - .5], [0, 0, 1.]])
    if flip:
        m = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]]) @ m
    return m


def points(points_xy, matrix):
    a = np.c_[points_xy, np.ones(len(points_xy))] @ np.asarray(matrix).T
    return a[:, :2] / a[:, 2:]


def to_raw(image, support, raw_shape, raw_to_model):
    """Pull back model values with separately interpolated support; outside is unobserved."""
    y, x = np.indices(raw_shape)
    xy = points(np.c_[x.ravel(), y.ravel()], raw_to_model)
    coords = [xy[:, 1].reshape(raw_shape), xy[:, 0].reshape(raw_shape)]
    weight = map_coordinates(support.astype(float), coords, order=1, mode='constant', cval=0)
    mass = map_coordinates(image * support, coords, order=1, mode='constant', cval=0)
    valid = weight > 1 - 1e-6  # conservative: never interpolate across unobserved gaps
    return np.divide(mass, weight, out=np.zeros_like(mass), where=valid), valid


def reconstruct(patch_maps, bounds, raw_shape, unflip=False):
    if len(patch_maps) != len(bounds) or len(bounds) == 0:
        raise ValueError('Patch maps/bounds must correspond and be nonempty')
    total, count = np.zeros(raw_shape), np.zeros(raw_shape)
    for cam, box in zip(patch_maps, bounds):
        x0, y0, x1, y1 = box
        if any(int(v) != v for v in box) or x1 <= x0 or y1 <= y0:
            raise ValueError('Patch bounds must be valid integer extraction bounds')
        x0, y0, x1, y1 = map(int, box)
        a = resize(np.fliplr(cam) if unflip else cam, (y1-y0, x1-x0))
        xc0, yc0 = max(0, x0), max(0, y0)
        xc1, yc1 = min(raw_shape[1], x1), min(raw_shape[0], y1)
        if xc1 <= xc0 or yc1 <= yc0:
            raise ValueError('Patch outside image')
        total[yc0:yc1, xc0:xc1] += a[yc0-y0:yc1-y0, xc0-x0:xc1-x0]
        count[yc0:yc1, xc0:xc1] += 1
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0), count > 0


def measure(raw_positive, support, region, domain, spacing, min_coverage):
    if not 0 < min_coverage <= 1:
        raise ValueError('min_coverage must be in (0,1]')
    if not np.isfinite(raw_positive).all() or (raw_positive < 0).any():
        raise ValueError('Positive maps must be finite and nonnegative')
    observed = support & domain
    valid = observed & region
    area = int(region.sum())
    coverage = float(valid.sum() / area) if area else 0.
    result = {'area_pixels': area, 'observed_pixels': int(valid.sum()), 'coverage': coverage,
              'area_mm2': float(area * np.prod(spacing)), 'region_mean': None, 'region_mass': None}
    scale = raw_positive[observed].mean() if observed.any() else 0
    if area == 0 or coverage < min_coverage:
        result['status'] = 'coverage_failure'
    elif scale <= 0:
        result['status'] = 'zero_positive_attribution'
    else:
        values = raw_positive[valid] / scale
        result.update(status='ok', region_mean=float(values.mean()),
                      region_mass=float(values.sum() * np.prod(spacing)))
    return result
