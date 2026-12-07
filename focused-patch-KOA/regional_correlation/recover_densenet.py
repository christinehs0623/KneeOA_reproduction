"""Add DenseNet checkpoint, preprocessing and exact crop records without inference."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .core import digest, load_splits
from .densenet import crop_bounds, verify_saved_png
from .tiulpin_preprocessing import read_points


def recover(config_path, source_root, crop_source, image_root, pts_root):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    manifest = Path(config['evaluation_manifest'])
    if digest(manifest) != config['evaluation_manifest_sha256']:
        raise ValueError('Evaluation manifest changed; resolve its identity before recovering transforms')
    cases = json.loads(manifest.read_text())
    root = Path(__file__).resolve().parent.parent
    source = Path(source_root)
    files = [source / 'test.py', source / 'custom_models.py', source / 'split_data.py', Path(crop_source)]
    sources = {str(p): digest(p) for p in files}
    source_id = f'{crop_source}; sha256={sources[str(Path(crop_source))]}'
    pngs = {}
    wanted = {case['id'] for case in cases}
    for split in ('train', 'val', 'test'):
        for path in (Path(image_root) / split).glob('*/*.png'):
            match = re.fullmatch(r'(\d+)_?([LR])', path.stem)
            knee = f'{match[1]}_{match[2]}' if match else path.stem
            if knee not in wanted:
                continue
            if knee in pngs:
                raise ValueError(f'Ambiguous DenseNet PNG paths for {knee}')
            pngs[knee] = path
    missing = sorted(wanted - pngs.keys())
    if missing:
        raise ValueError(f'{len(missing)} DenseNet images missing, e.g. {missing[:5]}')
    for case in cases:
        path = Path(pts_root) / (case['id'] + '.pts')
        bounds = crop_bounds(read_points(path), case['raw_shape'])
        with Image.open(pngs[case['id']]) as im:
            shape = [im.height, im.width]
        if shape != [bounds[3] - bounds[1], bounds[2] - bounds[0]]:
            raise ValueError(f"{case['id']}: DenseNet crop dimensions differ from audited source")
        case['densenet_png'] = str(pngs[case['id']])
        case['transforms']['densenet'] = dict(
            source=source_id, dicom_crop_bounds=bounds, png_shape=shape, bbox_padding=20,
            landmarks_path=str(path), landmarks_sha256=digest(path),
            verification='pixel equality is enforced at attribution time; no left flip')
    checks = [dict(id=c['id'], **verify_saved_png(c, c['transforms']['densenet']))
              for c in cases[:config.get('diagnostic_pilot_size', 6)]]
    normalization = root / 'models/densenet_mean_std.npy'
    np.save(normalization, np.full((2, 3), .5))
    split_path = root / 'splits.json'
    spec = dict(
        checkpoint='models/densenet.ckpt', normalization=str(normalization), device='cuda:1',
        normalization_evidence=f'{source / "test.py"}: RGB Resize((224,224)), ToTensor(), Normalize((0.5,)*3,(0.5,)*3)',
        preprocessing='rgb_resize224_tensor_normalize_half', target_layer='features.norm5',
        architecture='densenet161', num_classes=5, verify_png_reconstruction=True,
        evaluation_split='test',
        source_files=sources, input_directories=dict(image_root=str(image_root), pts_root=str(pts_root)),
        split_manifest=str(split_path), split_manifest_sha256=digest(split_path),
        split_evidence=dict(path=str(split_path), sha256=digest(split_path),
                            checkpoint_association_verified=False,
                            status='Authoritative Joint comparison split; association with the supplied checkpoint is unverified.'),
        checkpoint_source=dict(path=str(root / 'models/densenet.ckpt'), sha256=digest(root / 'models/densenet.ckpt'),
                               status='User-supplied single checkpoint; no fold ensemble.'))
    splits = load_splits(spec)
    report = dict(recovered_knees=len(cases), pixel_exact_pilot=checks,
                  evaluation_not_in_densenet_test=sorted(wanted - set(splits['test'])),
                  scope='input reconstruction only; no model inference or correlations run')
    config['models']['densenet'] = spec
    manifest.write_text(json.dumps(cases, separators=(',', ':')) + '\n')
    config['evaluation_manifest_sha256'] = digest(manifest)
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    (config_path.parent / 'densenet_transform_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='correlation_config/template.json')
    parser.add_argument('--source-root', default='/usagers3/sigha/grading-knee-oa-using-densenets')
    parser.add_argument('--crop-source', default='/usagers3/sigha/HCGN_Sid/process_knees.py')
    parser.add_argument('--image-root', default='/data/net/datasets/OAI_Extracted/images/xray/V00_sorted')
    parser.add_argument('--pts-root', default='/data/net/datasets/OAI_Extracted/images/xray/V00/bonefinder_pts')
    args = parser.parse_args()
    result = recover(args.config, args.source_root, args.crop_source, args.image_root, args.pts_root)
    print(f"Recovered {result['recovered_knees']} DenseNet crops; {len(result['pixel_exact_pilot'])} pixel-exact pilot checks; "
          f"{len(result['evaluation_not_in_densenet_test'])} evaluation knees outside the DenseNet test list.")


if __name__ == '__main__':
    main()
