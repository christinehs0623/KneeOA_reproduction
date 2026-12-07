"""Prepare configuration from repository artifacts; reads metadata, never imports models."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import h5py
import pydicom
from .core import MODELS, authoritative_splits, digest, knee_identity, unique_ids
from .prepare import training_patch_bounds


def populate(template, joint_root, deepknee_root, dicom_root):
    template = Path(template)
    config = json.loads(template.read_text())
    root = Path(__file__).resolve().parent.parent
    joint, deep, dicoms = Path(joint_root), Path(deepknee_root), Path(dicom_root)
    canonical = root / 'splits.json'
    ids = authoritative_splits()['test']
    # Compatibility for notebooks/scripts that still consume the old list format.
    (root / 'test_pid.json').write_text(json.dumps(ids, indent=2) + '\n')
    data = root / config['models']['kl_only']['dataset']
    shapes_path = joint / 'original_data/V00/id_shapes_LR_V00.npz'
    with np.load(shapes_path, allow_pickle=False) as f:
        positions = {str(pid): i for i, pid in enumerate(f['id'])}
        shapes = {s: f['shapes_' + s].copy() for s in ('L', 'R')}
    cases, excluded, headers, grades = [], [], {}, {}
    extraction = joint / 'shape_patch_kl.py'
    extraction_source = f'{extraction}; sha256={digest(extraction)}; int bounds and Python slicing'
    with h5py.File(data, 'r') as h5:
        for knee in ids:
            patient, side = knee_identity(knee)
            try:
                if knee not in h5:
                    raise ValueError('missing_hdf5_group')
                group = h5[knee]
                kl = int(group['kl_grade'][0])
                if kl not in range(5) or len(group['patches']) == 0:
                    raise ValueError('invalid_kl_or_empty_bag')
                if patient not in headers:
                    ds = pydicom.dcmread(dicoms / (patient + '.dcm'), stop_before_pixels=True,
                                        specific_tags=['Rows', 'Columns', 'PixelSpacing', 'ImagerPixelSpacing'])
                    spacing = getattr(ds, 'PixelSpacing', None) or getattr(ds, 'ImagerPixelSpacing', None)
                    if spacing is None:
                        raise ValueError('missing_pixel_spacing')
                    headers[patient] = ([int(ds.Rows), int(ds.Columns)], [float(x) for x in spacing])
                shape, spacing = headers[patient]
                landmarks = shapes[side][positions[patient]]
                indices = group['patch_source_point_indices'][:].astype(int).tolist()
                if len(indices) != len(group['patches']):
                    raise ValueError('patch_count_mismatch')
                bounds = training_patch_bounds(landmarks, indices, shape)
                transform = dict(source=extraction_source, patch_ids=indices, patch_bounds=bounds)
                cases.append(dict(id=knee, side=side, raw_shape=shape, spacing_mm=spacing,
                                  dicom=str(dicoms / (patient + '.dcm')),
                                  geometry_kind='legacy_patch_union',
                                  transforms={'kl_only': transform, 'kl_oarsi': transform}))
                grades[knee] = kl
            except (OSError, ValueError, KeyError) as exc:
                excluded.append(dict(id=knee, reason=str(exc)))
    if not cases:
        raise ValueError('No eligible metadata cases; see source paths')
    # Predeclared pilot order: first canonical case for each side x KL grade 1,2,3.
    # Remaining cases keep canonical order; no correlations or maps are inspected.
    pilot = []
    for kl in (1, 2, 3):
        for side in ('L', 'R'):
            found = next((c for c in cases if grades[c['id']] == kl and c['side'] == side), None)
            if found:
                pilot.append(found)
    first = {c['id'] for c in pilot}
    cases = pilot + [c for c in cases if c['id'] not in first]
    manifest_path = template.parent / 'evaluation_cases.json'
    manifest_path.write_text(json.dumps(cases, separators=(',', ':')) + '\n')
    config['cases'] = []
    config['evaluation_manifest'] = str(manifest_path.resolve())
    config['evaluation_manifest_sha256'] = digest(manifest_path)
    config['support_policy'] = 'selected_model_diagnostic'
    config['diagnostic_pilot_size'] = len(pilot) or min(6, len(cases))
    config.setdefault('diagnostic_scope', 'full_cohort')
    config['region_specification'] = {
        'version': 'legacy_landmark_patch_union_v1',
        'source': 'Original get_region_index_sets in legacy_correlation/detailed_correlation_box.py; union of actual extraction footprints, integrated once. JSN groups retained as originally defined; anatomical specificity is unverified.',
        'status': 'diagnostic_unreviewed'}
    config['source_artifacts'] = {
        'canonical_evaluation_list': {'path': str(canonical), 'sha256': digest(canonical)},
        'landmarks': {'path': str(shapes_path), 'sha256': digest(shapes_path)},
        'extraction_code': {'path': str(extraction), 'sha256': digest(extraction)}}
    for name, directory in (('kl_only', 'train_KL_only'), ('kl_oarsi', 'train_KL_OARSI')):
        spec = config['models'][name]
        folder = joint / 'original_data/V00' / directory
        reference = folder / 'best_model_kl_kappa.pth'
        checkpoint = root / spec['checkpoint']
        identical = digest(checkpoint) == digest(reference)
        if not identical:
            raise ValueError(f'{name}: local checkpoint differs from training-directory checkpoint')
        spec['checkpoint_source'] = {'path': str(reference), 'sha256': digest(reference), 'byte_identical': True}
        spec['normalization_evidence'] = f'User-identified statistics beside byte-identical checkpoint: {folder}'
        test_path = joint / ('test_pids_temp_KL_ONLY.json' if name == 'kl_only' else 'test_pids_temp_KL_OARSI.json')
        historical_test = unique_ids(json.loads(test_path.read_text()))
        spec['historical_evaluation_list'] = {
            'path': str(test_path), 'sha256': digest(test_path), 'knees': len(historical_test),
            'matches_authoritative_test': set(historical_test) == set(ids),
            'overlap_with_authoritative_test': len(set(historical_test) & set(ids))}
    tiulpin = config['models']['tiulpin']
    tiulpin['deepknee_root'] = str(deep)
    tiulpin['checkpoint'] = str(deep / 'ouludeepknee/snapshots_knee_grading/2026_07_13_13_03_03/fold_1_best.pth')
    tiulpin['configuration_status'] = 'Normalization and checkpoint found; exact historical PNG crop records and full split membership unresolved. Not required for a standalone MIL diagnostic.'
    # The reference defines the evaluation cohort, not an old checkpoint's training history.
    for name in config['models']:
        spec = config['models'][name]
        spec.pop('splits', None)
        spec['split_manifest'] = str(canonical)
        spec['split_manifest_sha256'] = digest(canonical)
        spec['evaluation_split'] = 'test'
        spec['split_evidence'] = {'path': str(canonical), 'sha256': digest(canonical),
                                  'checkpoint_association_verified': False,
                                  'status': 'Authoritative Joint comparison split; historical association with this checkpoint is unverified.'}
    report = dict(canonical_knees=len(ids), eligible_knees=len(cases),
                  patients=len({knee_identity(c['id'])[0] for c in cases}),
                  counts_by_side=dict(Counter(c['side'] for c in cases)), excluded=excluded,
                  pilot_ids=[c['id'] for c in cases[:config['diagnostic_pilot_size']]],
                  scope='metadata preparation only; no inference, overlays, controls or correlations executed',
                  unresolved=['Tiulpin exact PNG crop transforms', 'full historical split membership',
                              'real-input prediction equivalence', 'anatomy and spatial alignment review'])
    report_path = template.parent / 'preparation_report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    template.write_text(json.dumps(config, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template', default='correlation_config/template.json')
    p.add_argument('--joint-root', default='/usagers3/sigha/Joint-KneeOA-Grading')
    p.add_argument('--deepknee-root', default='/usagers3/sigha/DeepKnee')
    p.add_argument('--dicom-root', default='/data/net/datasets/OAI_Extracted/images/xray/V00')
    a = p.parse_args()
    print(json.dumps(populate(a.template, a.joint_root, a.deepknee_root, a.dicom_root), indent=2))


if __name__ == '__main__':
    main()
