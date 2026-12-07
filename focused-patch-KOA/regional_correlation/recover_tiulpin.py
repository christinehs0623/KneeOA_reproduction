"""Recover per-knee transform metadata and test a diagnostic subset, without model inference."""
import argparse
import json
from pathlib import Path
from PIL import Image
from .core import digest, knee_identity
from .tiulpin_preprocessing import read_points, crop_bounds, verify_saved_png


def recover(config_path, source_root, png_root, pts_root):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    manifest = Path(config['evaluation_manifest'])
    if digest(manifest) != config['evaluation_manifest_sha256']:
        raise ValueError('Evaluation manifest changed; resolve its identity before recovering transforms')
    cases = json.loads(manifest.read_text())
    source = Path(source_root)
    files = [source/'knee_box_OAI.py', source/'knee_bbox.py']
    source_id = '; '.join(f'{p}:sha256={digest(p)}' for p in files)
    pngs = {}
    for p in Path(png_root).glob('*/*_00_*.png'):
        patient, side = p.stem.split('_00_')
        knee = patient + '_' + side
        if knee in pngs:
            raise ValueError(f'Ambiguous PNG paths for {knee}')
        pngs[knee] = p
    missing = []
    for case in cases:
        knee = case['id']
        pts = Path(pts_root)/(knee + '.pts')
        if knee not in pngs or not pts.is_file():
            missing.append(knee)
            continue
        points = read_points(pts)
        bounds = crop_bounds(points, case['raw_shape'], case['spacing_mm'][0])
        with Image.open(pngs[knee]) as im:
            png_shape = [im.height, im.width]
        if png_shape != [310, 310]:
            raise ValueError(f'{knee}: PNG shape differs from audited preprocessing')
        case['png'] = str(pngs[knee])
        case['transforms']['tiulpin'] = {
            'source': source_id, 'dicom_crop_bounds': bounds, 'png_shape': png_shape,
            'landmarks_path': str(pts), 'landmarks_sha256': digest(pts),
            'verification': 'pixel equality is enforced at attribution time'}
    checks = []
    for case in cases[:config.get('diagnostic_pilot_size', 6)]:
        if case['id'] in missing:
            raise ValueError(f"Pilot input unavailable: {case['id']}")
        checks.append(dict(id=case['id'], **verify_saved_png(case, case['transforms']['tiulpin'])))
    manifest.write_text(json.dumps(cases, separators=(',', ':')) + '\n')
    config['evaluation_manifest_sha256'] = digest(manifest)
    spec = config['models']['tiulpin']
    spec['configuration_status'] = 'Crop rules recovered from original OAI preprocessing; pilot PNGs verified pixel-exact. Each remaining PNG must pass the same check before inference.'
    spec['verify_png_reconstruction'] = True
    spec['preprocessing_source'] = {'root': str(source), 'sha256': {p.name: digest(p) for p in files}}
    spec['input_directories'] = {'png_root': str(png_root), 'pts_root': str(pts_root)}
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    report = dict(recovered_knees=len(cases)-len(missing), missing_inputs=missing,
                  pixel_exact_pilot=checks, scope='input reconstruction only; no model loaded, no inference or correlations run')
    (config_path.parent/'tiulpin_transform_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='correlation_config/template.json')
    p.add_argument('--source-root', default='/usagers3/sigha/KneeOARSIGrading_Tiulpin')
    p.add_argument('--png-root', default='/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png')
    p.add_argument('--pts-root', default='/data/net/datasets/OAI_Extracted/images/xray/V00/bonefinder_pts')
    a = p.parse_args()
    print(json.dumps(recover(a.config, a.source_root, a.png_root, a.pts_root), indent=2))


if __name__ == '__main__':
    main()
