"""Explicit-manifest runner. No data enumeration, implicit splits or import-time inference."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from .core import MODELS, SUPPORTED_MODELS, REGIONS, GroundTruth, fingerprint, digest, knee_identity, load_splits, provenance, unique_ids
from .mil_ensemble import method_description
from .cam_outputs import (method_names, iter_method_maps, summarize_methods, report_tables,
                          write_measurements_csv, save_patch_maps, preview_panel, save_panels)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate(config, confirmatory=False):
    if not config.get('cases') and config.get('evaluation_manifest'):
        manifest = config['evaluation_manifest']
        if digest(manifest) != config['evaluation_manifest_sha256']:
            raise ValueError('Evaluation manifest hash mismatch; regenerate configuration rather than silently changing the cohort')
        config['cases'] = json.loads(Path(manifest).read_text())
    ids = unique_ids(c['id'] for c in config['cases'])
    if not ids:
        raise ValueError('An explicit nonempty evaluation manifest is required')
    cohort = config.get('source_artifacts', {}).get('canonical_evaluation_list')
    if cohort:
        from .core import authoritative_test_ids
        if digest(cohort['path']) != cohort['sha256']:
            raise ValueError('Authoritative split changed; regenerate the prepared configuration')
        if set(ids) != set(authoritative_test_ids()):
            raise ValueError('Prepared cases differ from Joint-KneeOA-Grading test membership; regenerate configuration')
    verified, audit = provenance(ids, config['models'], confirmatory)
    if confirmatory:
        for name, spec in config['models'].items():
            evidence = spec.get('split_evidence')
            if not isinstance(evidence, dict) or digest(evidence['path']) != evidence['sha256']:
                raise ValueError(f'{name}: historical split evidence must have a verified path and SHA256')
    for case in config['cases']:
        patient, side = knee_identity(case['id'])
        if case['side'] != side or len(case['raw_shape']) != 2 or min(case['raw_shape']) <= 0:
            raise ValueError('Case identity/dimensions inconsistent')
        if len(case['spacing_mm']) != 2 or any(x <= 0 for x in case['spacing_mm']):
            raise ValueError('Positive row/column pixel spacing is required')
    region = config['region_specification']
    if not region.get('version') or not region.get('source'):
        raise ValueError('Region version and anatomical source are required')
    if confirmatory and not all(config['validation'].get(k) for k in
                                ('alignment_review', 'anatomy_review', 'prediction_equivalence', 'controls_review')):
        raise ValueError('Confirmatory evaluation requires documented validation reviews')
    if not 0 < config['min_region_coverage'] <= 1:
        raise ValueError('Predeclare a coverage threshold in (0,1]')
    return verified, audit


def load_geometry(case, name):
    import numpy as np
    if case.get('geometry_kind') == 'legacy_patch_union':
        from .prepare import legacy_patch_masks
        if name not in case['transforms']:
            raise ValueError(f"{case['id']}: exact {name} crop transform is unavailable; recover this model's input transforms first")
        meta = case['transforms'][name]
        region_geometry = case['transforms']['kl_only']
        return legacy_patch_masks(case, region_geometry), meta
    with np.load(case['geometry'], allow_pickle=False) as f:
        shape = tuple(case['raw_shape'])
        if str(f['id'].item()) != case['id']:
            raise ValueError('Geometry sample identity mismatch')
        arrays = {k: f[k].copy() for k in f.files}
    for key in ('domain', *REGIONS):
        if arrays[key].shape != shape or arrays[key].dtype != bool:
            raise ValueError(f'{key} must be a boolean mask in raw DICOM coordinates')
    meta = case['transforms'][name]
    if not meta.get('source'):
        raise ValueError('Extraction/crop provenance is required, not reconstructed guesses')
    return arrays, meta


def cache_identity(case, spec, name):
    inputs = [case['geometry']] if 'geometry' in case else []
    if name == 'densenet':
        inputs.append(case['densenet_png'])
        if spec.get('verify_png_reconstruction'):
            inputs.extend([case['dicom'], case['transforms']['densenet']['landmarks_path']])
    if name == 'tiulpin':
        inputs.append(case['png'])
        if spec.get('verify_png_reconstruction'):
            inputs.extend([case['dicom'], case['transforms']['tiulpin']['landmarks_path']])
    model_sources = [Path(__file__).resolve().parent.parent / 'OARSI_folder/model.py']
    if name == 'densenet':
        model_sources = [Path(__file__).parent / 'densenet.py']
        for filename, expected in spec.get('source_files', {}).items():
            if digest(filename) != expected:
                raise ValueError('Audited DenseNet source changed; regenerate its configuration')
            model_sources.append(Path(filename))
    if name == 'tiulpin':
        root = Path(spec['deepknee_root'])
        model_sources = [root / 'ouludeepknee/train/model.py']
        if spec.get('preprocessing_source'):
            preprocessing = spec['preprocessing_source']
            for filename, expected in preprocessing['sha256'].items():
                path = Path(preprocessing['root']) / filename
                if digest(path) != expected:
                    raise ValueError('Audited Tiulpin preprocessing source changed')
                model_sources.append(path)
    versions = {}
    for lib in ('numpy', 'scipy', 'torch', 'torchvision', 'pillow', 'h5py'):
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = None
    sample_hash = None
    if 'dataset' in spec:
        import h5py
        with h5py.File(spec['dataset'], 'r') as handle:
            group = handle[case['id']]
            h = hashlib.sha256()
            for field in ('patches', 'patch_source_point_indices', 'kl_grade'):
                h.update(group[field][:].tobytes())
            sample_hash = h.hexdigest()
    return {'case': case, 'model': name, 'spec': spec, 'libraries': versions, 'input_sample_sha256': sample_hash,
            'model_sources': [fingerprint(p, full=True) for p in model_sources],
            'files': [fingerprint(p, full=True) for p in inputs],
            'checkpoint': fingerprint(spec['checkpoint'], full=True),
            'normalization': fingerprint(spec['normalization'], full=True),
            'dataset': fingerprint(spec['dataset']) if 'dataset' in spec else None,
            'implementation': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
            'method': method_description(name), 'target': 'expected_kl',
            'cam_implementation': 'full_model_cam_v3_components'}


def select_cases(config, verified, confirmatory=False, limit=None, model_names=()):
    """Select the immutable cohort; an explicit limit always overrides diagnostic scope."""
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError('The knee limit must be a positive integer')
    if confirmatory and limit is not None:
        raise ValueError('Pilot limits are diagnostic only')
    scope = config.get('diagnostic_scope', 'pilot')
    if scope not in ('pilot', 'full_cohort'):
        raise ValueError('diagnostic_scope must be pilot or full_cohort')
    if limit is None and not confirmatory and scope != 'full_cohort' and not all(
            config.get('validation', {}).get(k) for k in ('alignment_review', 'anatomy_review')):
        limit = config.get('diagnostic_pilot_size')
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError('Configure diagnostic_scope=full_cohort or supply a positive --limit')
        print(f'Running the configured diagnostic pilot of {limit} knees.')
    cases = [c for c in config['cases'] if not confirmatory or c['id'] in verified]
    for name in model_names:
        spec = config['models'][name]
        split = spec.get('evaluation_split', 'all')
        if split not in ('all', 'test'):
            raise ValueError(f'{name}: evaluation_split must be all or test')
        if split == 'test':
            splits = load_splits(spec)
            if 'test' not in splits:
                raise ValueError(f'{name}: a documented test list is required for evaluation_split=test')
            included = set(splits['test'])
            cases = [c for c in cases if c['id'] in included]
    if model_names and not cases:
        raise ValueError('No evaluation cases remain after model split selection')
    return cases if limit is None else cases[:limit]


def run(config, output, selected, confirmatory=False, limit=None):
    import numpy as np
    from .adapters import make_adapter
    from .geometry import measure
    verified, audit = validate(config, confirmatory)
    support_policy = config.get('support_policy', 'common')
    if support_policy not in ('common', 'selected_model_diagnostic'):
        raise ValueError('Unknown support_policy')
    independent = support_policy == 'selected_model_diagnostic'
    if independent and (confirmatory or len(selected) != 1):
        raise ValueError('selected_model_diagnostic requires one model and cannot support a confirmatory comparison; use support_policy=common for a matched comparison')
    if confirmatory and any(c.get('geometry_kind') == 'legacy_patch_union' for c in config['cases']):
        raise ValueError('Legacy patch-group geometry is diagnostic only; reviewed anatomical masks are required')
    required_models = tuple(selected) if independent else tuple(dict.fromkeys((*MODELS, *selected)))
    cases = select_cases(config, verified, confirmatory, limit, required_models)
    tiulpin_view = None
    if 'tiulpin' in required_models:
        from .tiulpin_preprocessing import field_of_view
        tiulpin_view = field_of_view(config['models']['tiulpin'])
    for case in cases:
        if case.get('geometry_kind') == 'legacy_patch_union':
            missing = set(required_models) - set(case['transforms'])
            if missing:
                raise ValueError(f"{case['id']}: exact transforms unavailable for {', '.join(sorted(missing))}; use a MIL-only diagnostic run")
    output = Path(output) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        diff = subprocess.check_output(['git', 'diff', '--binary'])
    except subprocess.CalledProcessError:
        revision, diff = 'unavailable', b''
    (output / 'working-tree.diff').write_bytes(diff)
    versions = {}
    for lib in ('numpy', 'scipy', 'torch', 'torchvision', 'pillow', 'h5py'):
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = 'not installed'
    manifest = dict(configuration=config, provenance=audit, common_verified_ids=verified,
                    code_revision=revision, diff_sha256=hashlib.sha256(diff).hexdigest(),
                    source_hashes={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
                    ground_truth=fingerprint(config['ground_truth'], full=True),
                    libraries=versions, mode='confirmatory' if confirmatory else 'diagnostic',
                    target='expected KL from final five-class softmax',
                    method='; '.join(f'{name}: {method_description(name)}' for name in required_models),
                    cam_methods={name: method_description(name) for name in required_models},
                    saved_cam_results={name: method_names(name) for name in selected},
                    component_map_storage='raw/scaled patch maps in artifact cache; METHODS order; no full-size component canvases retained',
                    zero_grade_policy='exclude zero from primary; retain in export',
                    tiulpin_snapshots='[checkpoint] * 3; sum logits then softmax',
                    tiulpin_field_of_view=tiulpin_view,
                    support_policy=support_policy, required_models=required_models,
                    uncertainty=('descriptive summary only; no uncertainty estimates or paired model comparisons' if independent
                                 else 'patient-clustered paired bootstrap is available through the separate compare command; 12 primary contrasts'),
                    scope='regional severity association; no lesion localization or clinical superiority',
                    model_split_selection={name: config['models'][name].get('evaluation_split', 'all') for name in required_models},
                    cohort_knees=len(config['cases']), requested_knees=len(cases),
                    processed_knees=0, explicit_limit=limit,
                    status='started')
    write_json(output / 'manifest.json', manifest)
    gt = GroundTruth(config['ground_truth'], config['reading_project'])
    adapters, rows, failures = {}, [], []
    cam_rows = []
    control_rows = []
    analysis_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    cache_dir = Path(config.get('cache_dir', '.correlation-cache'))
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Starting {manifest['mode']} run: {len(cases)} knees; models: {', '.join(selected)}.", flush=True)
    try:
        # Primary comparisons use all three models; standalone diagnostics use only the selected model.
        for case_number, case in enumerate(cases):
            maps, geometries = {}, {}
            for name in required_models:
                stage = 'geometry'
                try:
                    arrays, geometry = load_geometry(case, name)
                    geometries[name] = (arrays, geometry)
                    stage = 'cache_identity'
                    identity = cache_identity(case, config['models'][name], name)
                    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    cache = cache_dir / (name + '-' + key + '.npz')
                    if cache.exists():
                        with np.load(cache, allow_pickle=False) as f:
                            artifact = {k: f[k].copy() for k in f.files}
                    else:
                        stage = 'model_configuration'
                        if name not in adapters:
                            adapters[name] = make_adapter(name, config['models'][name])
                        stage = 'attribution'
                        artifact = adapters[name].attribute(case, geometry)
                        temp = cache.with_suffix('.' + uuid.uuid4().hex + '.npz')
                        np.savez_compressed(temp, **artifact)
                        temp.replace(cache)
                        write_json(cache.with_suffix('.json'), identity)
                    shape = tuple(case['raw_shape'])
                    if artifact['positive'].shape != shape or artifact['support'].shape != shape:
                        raise ValueError('Map dimensions differ from raw image frame')
                    maps[name] = artifact
                    model_dir = output / name
                    model_dir.mkdir(exist_ok=True)
                    write_json(model_dir / (case['id'] + '.artifact.json'), {'cache': str(cache.resolve()), 'identity': identity})
                except Exception as exc:
                    failures.append({'id': case['id'], 'model': name, 'stage': stage, 'reason': str(exc)})
                    write_json(output / 'failures.json', failures)
                    if stage in ('model_configuration', 'cache_identity', 'geometry'):
                        raise  # systematic errors must not silently skip the cohort
            common = np.logical_and.reduce([maps[n]['support'] for n in required_models]) if len(maps) == len(required_models) else np.zeros(case['raw_shape'], bool)
            case_rows = {}
            for name in selected:
                for region in REGIONS:
                    label, label_status = gt.get(case['id'], region)
                    row = dict(id=case['id'], patient=knee_identity(case['id'])[0], side=case['side'],
                               model=name, region=region, grade=label, label_status=label_status, evaluation_mode=manifest['mode'],
                               region_version=config['region_specification']['version'], analysis_id=analysis_id, support_policy=support_policy)
                    if name == 'tiulpin':
                        row['inference_variant'] = tiulpin_view['variant']
                        row['branch_crop_size'] = tiulpin_view['branch_crop_size']
                    if name not in maps:
                        row.update(status='processing_failure', region_mean=None)
                    else:
                        arrays, _ = geometries[name]
                        row.update(measure(maps[name]['positive'], common, arrays[region], arrays['domain'],
                                           case['spacing_mm'], config['min_region_coverage']))
                        row['model_anatomical_coverage'] = float((maps[name]['support'] & arrays[region]).sum() / max(1, arrays[region].sum()))
                        row['probabilities'] = maps[name]['probabilities'].tolist()
                        # Uniform support control shares the exact same geometry.
                        control = measure(np.ones(case['raw_shape']), common, arrays[region], arrays['domain'], case['spacing_mm'], config['min_region_coverage'])
                        row['uniform_control_mean'] = control['region_mean']
                        row['measurement_status'] = row['status']
                        row['reading_project'] = str(config['reading_project'])
                        if label_status != 'eligible':
                            row['status'] = label_status
                    rows.append(row)
                    case_rows[name, region] = row
            write_json(output / 'measurements.json', rows)
            for name in selected:
                if name not in maps:
                    for method in method_names(name):
                        cam_rows.extend(dict(case_rows[name, region], cam_method=method) for region in REGIONS)
                    continue
                arrays, geometry = geometries[name]
                panels = []
                for method, positive in iter_method_maps(name, maps[name], geometry, case['raw_shape'], case['side']):
                    primary = method == ('Grad-CAM' if name in ('tiulpin', 'densenet') else 'Ensemble')
                    for region in REGIONS:
                        component_row = dict(case_rows[name, region], cam_method=method)
                        if not primary:
                            component_row.update(measure(positive, common, arrays[region], arrays['domain'],
                                                         case['spacing_mm'], config['min_region_coverage']))
                            component_row['measurement_status'] = component_row['status']
                            if component_row['label_status'] != 'eligible':
                                component_row['status'] = component_row['label_status']
                        cam_rows.append(component_row)
                    if case_number < config.get('overlay_count', 6):
                        panels.append(preview_panel(positive, maps[name]['support'], arrays, method))
                if panels:
                    save_panels(output / name / (case['id'] + '-cams.png'), panels)
                if name in ('kl_only', 'kl_oarsi'):
                    save_patch_maps(output / name / (case['id'] + '-cams.npz'), maps[name], geometry)
                elif name == 'densenet':
                    np.savez_compressed(output / name / (case['id'] + '-cams.npz'),
                                        **{key: maps[name][key] for key in
                                           ('model_signed', 'model_positive', 'probabilities', 'raw_to_model')})
            if case_number == 0 or (case_number + 1) % 25 == 0 or case_number + 1 == len(cases):
                write_json(output / 'cam_measurements.json', cam_rows)
            if case_number < config.get('control_case_count', 0):
                from .controls import shuffled_patch_map, randomized_head
                for name, artifact in maps.items():
                    arrays, geometry = geometries[name]
                    controls = {}
                    if 'patch_signed' in artifact:
                        values, valid, permutation = shuffled_patch_map(artifact, geometry, case['raw_shape'], case['side'], config['seed'] + case_number)
                        controls['within_knee_patch_shuffle'] = (values, valid)
                    if name not in adapters:
                        adapters[name] = make_adapter(name, config['models'][name])
                    randomized = randomized_head(adapters[name], case, geometry, config['seed'] + case_number)
                    controls['randomized_final_head'] = (randomized['positive'], randomized['support'])
                    for kind, (values, valid) in controls.items():
                        np.savez_compressed(output / name / (case['id'] + '-' + kind + '.npz'), positive=values, support=valid)
                        for region in REGIONS:
                            result = measure(values, common & valid, arrays[region], arrays['domain'], case['spacing_mm'], config['min_region_coverage'])
                            control_rows.append(dict(id=case['id'], model=name, region=region, control=kind,
                                                     seed=config['seed'] + case_number, **result))
                write_json(output / 'controls.json', control_rows)
            if case_number < config.get('overlay_count', 6):
                render_overlay(output, case, maps, geometries, common)
            manifest['processed_knees'] = case_number + 1
            if case_number == 0 or (case_number + 1) % 25 == 0 or case_number + 1 == len(cases):
                print(f"Processed {case_number + 1}/{len(cases)} knees ({case['id']}); processing failures: {len(failures)}.", flush=True)
        write_json(output / 'failures.json', failures)
        write_json(output / 'cam_measurements.json', cam_rows)
        write_measurements_csv(output / 'cam_measurements.csv', cam_rows)
        cam_summary = summarize_methods(cam_rows)
        write_json(output / 'cam_correlations.json', cam_summary)
        cam_report = report_tables(cam_summary)
        (output / 'cam_report.md').write_text(cam_report + '\n')
        if rows:
            columns = sorted({key for row in rows for key in row})
            with (output / 'measurements.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        if control_rows:
            from .statistics import rho
            summaries = []
            for name in required_models:
                for region in REGIONS:
                    for control in ('within_knee_patch_shuffle', 'randomized_final_head'):
                        values, grades = [], []
                        for row in control_rows:
                            label, status = gt.get(row['id'], region)
                            if row['model'] == name and row['region'] == region and row['control'] == control and row['status'] == 'ok' and status == 'eligible':
                                values.append(row['region_mean'])
                                grades.append(label)
                        summaries.append(dict(model=name, region=region, control=control, knees=len(grades), rho=rho(grades, values)))
            write_json(output / 'controls_summary.json', summaries)
        from .statistics import summarize_models
        correlations = summarize_models(rows)
        write_json(output / 'correlations.json', correlations)
        table = ['| Model | Region | Eligible knees | Patients | Spearman rho |',
                 '| --- | --- | ---: | ---: | ---: |']
        for name, regions in correlations['models'].items():
            for region, summary in regions.items():
                value = summary['rho']
                display = f'{value:.6f}' if value is not None else 'NA'
                print(f"{name} {region}: n={summary['knees']}, rho={display}")
                table.append(f"| {name} | {region} | {summary['knees']} | {summary['patients']} | {display} |")
        manifest['status'] = 'completed'
        write_json(output / 'manifest.json', manifest)
        view_note = ''
        if tiulpin_view:
            size = tiulpin_view['branch_crop_size']
            view_note = (f"Tiulpin field of view: {size}x{size} source crops resized to 128x128; "
                         f"{tiulpin_view['variant']}.\n\n")
        (output / 'report.md').write_text(f"Mode: {manifest['mode']}. Processed {len(cases)} knees.\n\n"
            + view_note + 'CAM methods: '
            + '; '.join(f'{name}: {method_description(name)}' for name in required_models) + '.\n\n'
            + 'Endpoint: regional severity association among knees with the finding (grades 1–3).\n\n'
            'No lesion localization or clinical superiority claim is supported. See provenance, failure ledger, raw artifacts and coverage.\n'
            + ('Standalone diagnostic scores use model-specific support and cannot support paired model comparisons.\n' if independent
             else 'Use the compare command on all-model measurements for paired statistical estimates.\n')
            + '\nDescriptive correlations; grades 1–3 and valid finite measurements only.\n\n'
            + '\n'.join(table) + '\n\n' + cam_report + '\n')
    except Exception:
        manifest['status'] = 'failed'
        write_json(output / 'manifest.json', manifest)
        write_json(output / 'measurements.json', rows)
        raise
    print(output)
    return output


def render_overlay(output, case, maps, geometries, common):
    """Deterministic first manifest cases; no quantitative values changed."""
    import numpy as np
    from PIL import Image
    for name, artifact in maps.items():
        a = artifact['positive'].copy()
        scale = a.max()
        rgb = np.zeros((*a.shape, 3), dtype=np.uint8)
        if scale > 0:
            rgb[..., 0] = (255 * a / scale).astype('uint8')
        rgb[..., 2] = artifact['support'] * 40
        arrays, _ = geometries[name]
        for region in REGIONS:
            mask = arrays[region]
            edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
            rgb[edge] = (0, 255, 0)
        rgb[common & ~np.roll(common, 1, 0)] = (255, 255, 255)
        Image.fromarray(rgb).save(output / name / (case['id'] + '-regions-support.png'))


def main(default_model=None, argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        local_config = Path('correlation_config/local.json')
        prepared_template = Path('correlation_config/template.json')
        if not local_config.is_file() and prepared_template.is_file():
            local_config = prepared_template
        if not local_config.is_file():
            p.exit(2,
                'Analysis configuration is not prepared: correlation_config/local.json is missing.\n'
                'An incomplete template alone cannot run an evaluation.\n'
                'Prepare a local configuration with evaluation cases, verified normalization and anatomical geometry;\n'
                'see CORRELATION_IMPLEMENTATION.md for the schema and remaining requirements.\n'
                'Then rerun this script without arguments, or use:\n'
                f'  python {Path(sys.argv[0]).name} run --config correlation_config/local.json\n')
        argv = ['run', '--config', str(local_config)]
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('validate', 'run'):
        s = sub.add_parser(command)
        s.add_argument('--config', required=True)
        s.add_argument('--confirmatory', action='store_true')
        if command == 'run':
            s.add_argument('--output', default='correlation_runs')
            s.add_argument('--model', choices=(*SUPPORTED_MODELS, 'all'), default=default_model or 'all')
            s.add_argument('--limit', type=int)
            s.add_argument('--tiulpin-crop-size', type=int, metavar='128..300',
                           help='Tiulpin source crop width/height before resizing to 128; wider views change inference scale.')
    s = sub.add_parser('compare')
    s.add_argument('--measurements', nargs='+', required=True)
    s.add_argument('--output', required=True)
    s.add_argument('--resamples', type=int, default=50000)
    s.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)
    if args.command == 'compare':
        from .statistics import compare
        rows = [r for path in args.measurements for r in json.loads(Path(path).read_text())]
        destination = Path(args.output)
        if destination.exists():
            p.error('Comparison destination exists; choose a fresh filename')
        result = compare(rows, args.resamples, args.seed)
        write_json(destination, result)
        lines = ['Severity association among knees with the finding (grades 1–3).', '',
                 'Paired patient-cluster bootstrap. See JSON for ordinary and familywise intervals, undefined replicates and Monte Carlo stability.', '',
                 '| Region | Knees | Patients | KL-only rho | KL+OARSI rho | Tiulpin rho |',
                 '| --- | --- | --- | --- | --- | --- |']
        for region, summary in result['regions'].items():
            correlations = summary.get('correlations', {})
            values = [str(correlations.get(m, 'non-estimable')) for m in MODELS]
            lines.append('| ' + ' | '.join([region, str(summary['knees']), str(summary['patients']), *values]) + ' |')
        destination.with_suffix(destination.suffix + '.md').write_text('\n'.join(lines) + '\n')
        return
    try:
        config = json.loads(Path(args.config).read_text())
        if args.command == 'validate':
            verified, audit = validate(config, args.confirmatory)
            print(json.dumps(dict(verified_ids=verified, provenance=audit), indent=2))
        else:
            if args.limit is not None and args.limit <= 0:
                p.error('--limit must be positive')
            if args.tiulpin_crop_size is not None:
                if args.model not in ('tiulpin', 'all'):
                    p.error('--tiulpin-crop-size requires --model tiulpin or all')
                from .tiulpin_preprocessing import branch_boxes
                branch_boxes(args.tiulpin_crop_size)
                config['models']['tiulpin']['branch_crop_size'] = args.tiulpin_crop_size
            run(config, args.output, tuple(config['models']) if args.model == 'all' else (args.model,), args.confirmatory, args.limit)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        p.exit(2, f'Configuration error: {exc}\n')


if __name__ == '__main__':
    main()
