"""Per-method maps, measurements, descriptive summaries and preview panels."""
import csv
from pathlib import Path

import numpy as np

from .core import REGIONS
from .geometry import reconstruct
from .mil_ensemble import METHODS


def method_names(model):
    return ('Grad-CAM',) if model in ('tiulpin', 'densenet') else (*METHODS, 'Ensemble')


def iter_method_maps(model, artifact, geometry, raw_shape, side):
    """Reconstruct one component at a time; avoid five full-size cached canvases."""
    if model in ('tiulpin', 'densenet'):
        yield 'Grad-CAM', artifact['positive']
        return
    names = tuple(artifact.get('cam_components', ()))
    patches = artifact.get('patch_cam_positive')
    if (names != METHODS or patches is None or patches.ndim != 4
            or patches.shape[:2] != (len(METHODS), len(geometry['patch_bounds']))):
        raise ValueError('Individual MIL CAM maps are missing or inconsistent; rerun attribution with component tracking')
    for method, maps in zip(names, patches):
        positive, _ = reconstruct(maps, geometry['patch_bounds'], raw_shape, side == 'L')
        yield str(method), positive
    yield 'Ensemble', artifact['positive']


def summarize_methods(rows):
    from .statistics import summarize_models

    result = dict(kind='descriptive per-method Spearman correlations',
                  endpoint='severity association among knees with the finding (grades 1–3)',
                  uncertainty='not estimated; individual methods are exploratory analyses', models={})
    order = (*METHODS, 'Ensemble')
    for method in order:
        subset = [row for row in rows if row['cam_method'] == method]
        for model, regions in summarize_models(subset)['models'].items():
            result['models'].setdefault(model, {})[method] = regions
    return result


def report_tables(summary):
    lines = ['Individual CAM methods and ensemble', '',
             'Cells show Spearman rho (eligible knees); grades 1–3 only. '
             'Method-specific zero maps can give different eligible counts. '
             'No significance tests or method selection are performed.', '']
    for model, methods in summary['models'].items():
        names = [name for name in method_names(model) if name in methods]
        lines.extend([model, '', '| Region | ' + ' | '.join(names) + ' |',
                      '| --- | ' + ' | '.join('---:' for _ in names) + ' |'])
        for region in REGIONS:
            cells = []
            for name in names:
                value = methods[name][region]
                rho = f"{value['rho']:.6f}" if value['rho'] is not None else 'NA'
                cells.append(f"{rho} ({value['knees']})")
            lines.append('| ' + ' | '.join([region, *cells]) + ' |')
        lines.append('')
    return '\n'.join(lines)


def write_measurements_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def save_patch_maps(path, artifact, geometry):
    """Portable small arrays for all five methods and the ensemble, per knee."""
    keys = ('cam_components', 'patch_cam_raw', 'patch_cam_signed', 'patch_cam_positive',
            'cam_scales', 'patch_signed', 'patch_positive', 'patch_ids')
    np.savez_compressed(path, **{key: artifact[key] for key in keys},
                        patch_bounds=np.asarray(geometry['patch_bounds']))


def preview_panel(positive, support, arrays, label):
    """Small knee-focused display only; quantitative maps are never modified."""
    from PIL import Image, ImageDraw

    ys, xs = np.nonzero(support | arrays['domain'])
    tile = Image.new('RGB', (400, 430))
    if len(xs):
        box = np.s_[max(0, ys.min()-10):ys.max()+11, max(0, xs.min()-10):xs.max()+11]
        a = positive[box]
        rgb = np.zeros((*a.shape, 3), dtype=np.uint8)
        maximum = float(a.max())
        if maximum > 0:
            rgb[..., 0] = np.clip(255 * a / maximum, 0, 255).astype(np.uint8)
        rgb[..., 2] = support[box] * 40
        for region in REGIONS:
            mask = arrays[region][box]
            edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0)
                            & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
            rgb[edge] = (0, 255, 0)
        image = Image.fromarray(rgb)
        image.thumbnail((400, 400))
        tile.paste(image, ((400-image.width)//2, 30+(400-image.height)//2))
    ImageDraw.Draw(tile).text((8, 8), label, fill='white')
    return tile


def save_panels(path, panels):
    from PIL import Image

    if not panels:
        return
    columns = min(3, len(panels))
    image = Image.new('RGB', (columns * 400, ((len(panels)+columns-1)//columns) * 430))
    for i, panel in enumerate(panels):
        image.paste(panel, ((i % columns) * 400, (i // columns) * 430))
    image.save(path)
