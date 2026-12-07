import importlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from regional_correlation.core import normalization, grade, unique_ids, provenance, GroundTruth, COLUMNS, MODELS
from regional_correlation.geometry import reconstruct, measure, points, crop_resize_matrix, to_raw
from regional_correlation.statistics import rho, sample_clusters, paired_bootstrap, compare


def test_no_argument_startup_explains_missing_configuration(tmp_path, monkeypatch, capsys):
    from regional_correlation.cli import main
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(default_model='kl_only', argv=[])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert 'local.json is missing' in message
    assert 'incomplete template' in message
    assert 'arguments are required: command' not in message


def test_no_argument_startup_uses_existing_local_configuration(tmp_path, monkeypatch):
    from regional_correlation import cli
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / 'correlation_config/local.json'
    config_path.parent.mkdir()
    config = {'fixture': 'only tests dispatch; no inference'}
    config_path.write_text(json.dumps(config))
    calls = []
    monkeypatch.setattr(cli, 'run', lambda *args: calls.append(args))
    cli.main(default_model='kl_only', argv=[])
    assert calls == [(config, 'correlation_runs', ('kl_only',), False, None)]


@pytest.mark.parametrize('shape,channels', [((2,), 1), ((2, 1), 1), ((2, 3), 3)])
def test_normalization_actual_shapes(tmp_path, shape, channels):
    a = np.array([[.1] * channels, [.3] * channels]).reshape(shape)
    p = tmp_path / 'stats.npy'
    np.save(p, a)
    assert normalization(p, channels) == ([.1] * channels, [.3] * channels)


@pytest.mark.parametrize('a,channels', [(np.ones((2, 3)), 1), (np.array([1, 0]), 1), (np.array([1, -1]), 1), (np.array([np.nan, 1]), 1)])
def test_bad_normalization(tmp_path, a, channels):
    p = tmp_path / 'stats.npy'
    np.save(p, a)
    with pytest.raises(ValueError):
        normalization(p, channels)


@pytest.mark.parametrize('value,expected', [('0', (0, 'excluded_zero_by_policy')), ('2.0', (2, 'eligible')), ('1.5', (None, 'invalid_label')), ('inf', (None, 'invalid_label')), ('', (None, 'missing_label')), ('-999', (None, 'invalid_label'))])
def test_grades(value, expected):
    assert grade(value) == expected


def test_identity_and_patient_contamination():
    with pytest.raises(ValueError):
        unique_ids(['1_L', '1_L'])
    models = {m: dict(split_evidence='historical manifest', splits=dict(train=['1_R'], validation=[], test=['1_L', '2_R'])) for m in MODELS}
    verified, audit = provenance(['1_L', '2_R'], models)
    assert verified == ['2_R']
    assert audit['tiulpin']['contaminated_evaluation_ids'] == ['1_L']
    with pytest.raises(ValueError, match='confirmatory'):
        provenance(['1_L', '2_R'], models, True)
    verified, audit = provenance(['1_L'], {m: {} for m in MODELS})
    assert not verified and audit['kl_only']['status'] == 'unresolved'


def test_gt_side_and_duplicates(tmp_path):
    p = tmp_path / 'labels.txt'
    header = '|'.join(['ID', 'SIDE', 'READPRJ', *COLUMNS.values()])
    row = '|'.join(['123', '1', '15', '0', '1', '2', '3', '2', '1'])
    p.write_text(header + '\n' + row + '\n')
    gt = GroundTruth(p, '15')
    assert gt.get('123_R', 'OSFM') == (1, 'eligible')
    assert gt.get('123_L', 'OSFM')[1] == 'missing_label'
    p.write_text(header + '\n' + row + '\n' + row + '\n')
    with pytest.raises(ValueError, match='Ambiguous'):
        GroundTruth(p, '15')


def test_overlap_uniform_and_clipping():
    a, support = reconstruct(np.ones((2, 2, 2)), [(-1, 0, 3, 4), (1, 0, 5, 4)], (4, 4))
    assert np.all(a[support] == 1)
    result = measure(a, support, np.ones((4, 4), bool), support, (.2, .4), .9)
    assert result['region_mean'] == 1
    assert result['region_mass'] == pytest.approx(16 * .08)
    assert measure(a * 0, support, support, support, (1, 1), .9)['status'] == 'zero_positive_attribution'
    assert measure(a, support & False, support, support, (1, 1), .9)['status'] == 'coverage_failure'


@pytest.mark.parametrize('flip', [True, False])
def test_coordinate_roundtrip_and_wrong_flip(flip):
    m = crop_resize_matrix((10, 20, 90, 120), (350, 350), flip)
    xy = np.array([[10, 20], [89, 119], [30, 60]])
    assert np.allclose(points(points(xy, m), np.linalg.inv(m)), xy, atol=1e-10)
    wrong = crop_resize_matrix((10, 20, 90, 120), (350, 350), not flip)
    assert not np.allclose(points(xy, wrong), points(xy, m))


def test_map_flip_support_and_crop_offset():
    a = np.arange(30.).reshape(5, 6)
    support = np.ones(a.shape, bool)
    m = crop_resize_matrix((0, 0, 6, 5), (5, 6), True)
    mapped, valid = to_raw(np.fliplr(a), support, a.shape, m)
    np.testing.assert_allclose(mapped, a)
    assert valid.all()
    offset = m.copy()
    offset[1, 2] += 1
    wrong, _ = to_raw(np.fliplr(a), support, a.shape, offset)
    assert not np.allclose(wrong, a)


def test_patient_resampling_preserves_multiplicity():
    patients = np.array(['a', 'a', 'b', 'b', 'c'])
    repeated = False
    rng = np.random.default_rng(2)
    for _ in range(20):
        ix = sample_clusters(patients, rng)
        assert (ix == 0).sum() == (ix == 1).sum()
        assert (ix == 2).sum() == (ix == 3).sum()
        repeated |= (ix == 0).sum() > 1
    assert repeated


def test_paired_identical_and_constant():
    ids = [f'{i}_{side}' for i in range(5) for side in ('L', 'R')]
    grades = [1, 2, 3, 2, 1, 2, 3, 2, 1, 3]
    scores = np.repeat(np.array(grades)[:, None], 3, 1)
    result = paired_bootstrap(ids, grades, scores, 10000, 9)
    for contrast in result['contrasts'].values():
        assert contrast['difference'] == 0
        assert contrast['ci95']['interval'] == [0, 0]
    assert rho([1, 1, 1], [2, 3, 4]) is None
    assert rho([1, 2, 3], [2, np.inf, 4]) is None
    assert paired_bootstrap(ids, [1] * 10, scores, 10000, 9)['status'] == 'non_estimable'


def test_compare_duplicate_and_ground_truth_mismatch():
    row = dict(model='kl_only', id='1_R', region='OSFL', grade=1, status='ok', region_mean=2)
    with pytest.raises(ValueError, match='Duplicate'):
        compare([row, row])
    with pytest.raises(ValueError, match='Ground-truth mismatch'):
        compare([row, dict(row, model='kl_oarsi', grade=2)])


def test_entry_imports_do_not_discover_external_repo():
    for name in ('detailed_correlation_box', 'detailed_correlation_box_KL', 'detailed_correlation_box_tiulpin'):
        result = subprocess.run([sys.executable, '-c', f'import {name}; import sys; assert "torch" not in sys.modules'], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert not result.stdout


def test_toy_mil_final_classifier_and_hook_cleanup():
    torch = pytest.importorskip('torch')
    from regional_correlation.adapters import mil_cam, strict_load
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, 1, bias=False)
            self.head = torch.nn.Linear(1, 5, bias=False)
            with torch.no_grad():
                self.conv.weight.fill_(1)
                self.head.weight.copy_(torch.arange(5.).reshape(5, 1))
        def forward(self, bags):
            x = self.conv(bags[0])
            attention = torch.tensor([.05, .95]).reshape(2, 1)
            features = (x.mean((2, 3)) * attention).sum(0, keepdim=True)
            return self.head(features), attention
    model = Toy().eval()
    bag = torch.ones(2, 1, 3, 3)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    maps, probabilities, attention = mil_cam(model, bag, 'conv')
    assert maps[1].mean() > maps[0].mean() * 10
    np.testing.assert_allclose(probabilities, model([bag])[0].softmax(-1).detach()[0], atol=1e-7)
    assert not model.conv._forward_hooks
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    with torch.no_grad():
        model.head.weight.mul_(-1)
    altered, _, _ = mil_cam(model, bag, 'conv')
    assert not np.allclose(maps, altered)
    assert not model.conv._forward_hooks


def test_gradcam_error_releases_hooks():
    torch = pytest.importorskip('torch')
    from regional_correlation.adapters import gradcam
    layer = torch.nn.Identity()
    def bad():
        layer(torch.ones(1, 1, 2, 2, requires_grad=True))
        raise ValueError('deliberate failure')
    with pytest.raises(ValueError):
        gradcam(bad, [layer])
    assert not layer._forward_hooks


def test_strict_checkpoint_missing_key(tmp_path):
    torch = pytest.importorskip('torch')
    from regional_correlation.adapters import strict_load
    model = torch.nn.Linear(2, 5)
    p = tmp_path / 'missing.pth'
    torch.save({'weight': model.weight.detach()}, p)
    with pytest.raises(RuntimeError, match='Missing key'):
        strict_load(model, p)


def test_training_bounds_are_per_image_and_require_actual_indices():
    from regional_correlation.prepare import training_patch_bounds
    landmarks = np.array([[100, 100], [200, 200]])
    a = training_patch_bounds(landmarks, [1, 0], (1000, 1200))
    b = training_patch_bounds(landmarks, [1, 0], (2000, 2400))
    assert a[0][2] - a[0][0] < b[0][2] - b[0][0]
    assert a[0][0] > a[1][0]
    with pytest.raises(ValueError):
        training_patch_bounds(landmarks, [9], (1000, 1200))


def test_shuffled_control_uniform_support():
    from regional_correlation.controls import shuffled_patch_map
    artifact = {'patch_signed': np.ones((2, 2, 2))}
    geometry = {'patch_bounds': [[0, 0, 3, 4], [1, 0, 4, 4]]}
    a, valid, permutation = shuffled_patch_map(artifact, geometry, (4, 4), 'L', 4)
    assert np.all(a[valid] == 1)
    assert sorted(permutation) == [0, 1]


def test_synthetic_runner_cache_and_non_overwrite(tmp_path, monkeypatch):
    from regional_correlation import cli, adapters
    config = dict(cases=[], models={}, ground_truth=str(tmp_path/'labels.txt'), reading_project='15',
                  region_specification=dict(version='fixture', source='synthetic polygons'),
                  min_region_coverage=.8, validation={'alignment_review': 'synthetic fixture', 'anatomy_review': 'synthetic fixture'}, cache_dir=str(tmp_path/'cache'), overlay_count=0, seed=7)
    region_file = tmp_path/'geometry.npz'
    np.savez(region_file, id=np.array('123_R'), domain=np.ones((8, 8), bool),
             **{r: np.ones((8, 8), bool) for r in COLUMNS})
    case = dict(id='123_R', side='R', raw_shape=[8,8], spacing_mm=[.2,.3], geometry=str(region_file),
                transforms={m: dict(source='synthetic known geometry', patch_bounds=[[0,0,8,8]]) for m in MODELS}, png=str(tmp_path/'fake.png'))
    config['cases'] = [case]
    source = tmp_path / 'ouludeepknee/train/model.py'
    source.parent.mkdir(parents=True)
    source.write_text('# synthetic model source fingerprint')
    for name in MODELS:
        p = tmp_path/(name+'.checkpoint')
        p.write_text('synthetic test artifact, never loaded')
        n = tmp_path/(name+'.npy')
        np.save(n, np.array([.5,.2]))
        config['models'][name] = dict(checkpoint=str(p), normalization=str(n), deepknee_root=str(tmp_path))
    Path(case['png']).write_bytes(b'synthetic test input fingerprint')
    Path(config['ground_truth']).write_text('|'.join(['ID','SIDE','READPRJ',*COLUMNS.values()])+'\n123|1|15|0|1|2|3|1|2\n')
    calls = []
    class Fake:
        def __init__(self, name):
            self.name = name

        def attribute(self, case, geometry):
            calls.append(case['id'])
            artifact = dict(positive=np.ones((8,8)), signed=np.ones((8,8)), support=np.ones((8,8),bool), probabilities=np.array([0,0,1,0,0]))
            if self.name != 'tiulpin':
                from regional_correlation.mil_ensemble import METHODS
                artifact.update(cam_components=np.array(METHODS), patch_cam_raw=np.ones((5,1,2,2)),
                                patch_cam_signed=np.ones((5,1,2,2)), patch_cam_positive=np.ones((5,1,2,2)),
                                cam_scales=np.ones(5), patch_signed=np.ones((1,2,2)),
                                patch_positive=np.ones((1,2,2)), patch_ids=np.array([0]))
            return artifact
    monkeypatch.setattr(adapters, 'make_adapter', lambda n,s: Fake(n))
    a = cli.run(config, tmp_path/'output', MODELS)
    b = cli.run(config, tmp_path/'output', MODELS)
    assert a != b and a.exists() and b.exists()
    assert len(calls) == 3  # second run uses the raw map cache
    rows = json.loads((a/'measurements.json').read_text())
    assert rows == json.loads((b/'measurements.json').read_text())
    cam_rows = json.loads((a/'cam_measurements.json').read_text())
    assert cam_rows == json.loads((b/'cam_measurements.json').read_text())
    assert len(cam_rows) == 78  # six regions x (six MIL methods per model + one Tiulpin method)
    cam_summary = json.loads((a/'cam_correlations.json').read_text())
    assert len(cam_summary['models']['kl_only']) == 6
    assert set(cam_summary['models']['tiulpin']) == {'Grad-CAM'}
    for model in ('kl_only', 'kl_oarsi'):
        with np.load(a/model/'123_R-cams.npz', allow_pickle=False) as saved:
            assert saved['patch_cam_raw'].shape == (5, 1, 2, 2)
            np.testing.assert_allclose(saved['patch_cam_positive'].mean(axis=0), saved['patch_positive'])
    assert 'Ensemble' in (a/'cam_report.md').read_text()
    assert rows[0]['status'] == 'excluded_zero_by_policy'
    assert all(r['region_mean'] == 1 for r in rows)
    assert json.loads((a/'manifest.json').read_text())['mode'] == 'diagnostic'
    assert json.loads((a/'manifest.json').read_text())['processed_knees'] == 1
    summary = json.loads((a/'correlations.json').read_text())
    assert summary['models']['kl_only']['OSFL']['knees'] == 0
    assert 'Spearman rho' in (a/'report.md').read_text()
    config['support_policy'] = 'selected_model_diagnostic'
    config['models']['tiulpin']['checkpoint'] = str(tmp_path/'deliberately_missing_unused_tiulpin.pth')
    diagnostic = cli.run(config, tmp_path/'output', ('kl_only',), limit=1)
    independent_rows = json.loads((diagnostic/'measurements.json').read_text())
    assert {r['model'] for r in independent_rows} == {'kl_only'}
    assert all(r['coverage'] == 1 for r in independent_rows)
    with pytest.raises(ValueError, match='requires one model'):
        cli.run(config, tmp_path/'output', MODELS, limit=1)


def test_confirmatory_requires_validation_reviews(tmp_path):
    from regional_correlation.cli import validate
    config = dict(cases=[dict(id='1_R', side='R', raw_shape=[8,8], spacing_mm=[1,1])],
                  models={m: dict(split_evidence='fixture historical evidence', splits=dict(train=[],validation=[],test=['1_R'])) for m in MODELS},
                  region_specification=dict(version='fixture',source='fixture'),validation={},min_region_coverage=.9)
    from regional_correlation.core import digest
    evidence = tmp_path / 'historical.json'
    evidence.write_text('synthetic historical fixture')
    for model in config['models'].values():
        model['split_evidence'] = {'path': str(evidence), 'sha256': digest(evidence)}
    with pytest.raises(ValueError, match='validation reviews'):
        validate(config, True)


def test_legacy_patch_union_preserves_original_groups():
    import ast
    import typing
    from regional_correlation.prepare import legacy_region_indices, legacy_patch_masks
    source = Path('legacy_correlation/detailed_correlation_box.py').read_text()
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('_local_range', 'get_region_index_sets')]
    scope = {'Dict': typing.Dict, 'Set': typing.Set}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<legacy region reference>', 'exec'), scope)
    for side in ('L', 'R'):
        assert legacy_region_indices(side) == scope['get_region_index_sets'](side)
    case = dict(side='L', raw_shape=[4, 5])
    masks = legacy_patch_masks(case, dict(patch_ids=[12, 13, 18], patch_bounds=[[0,0,3,4],[1,0,4,4],[3,0,5,4]]))
    assert masks['OSFL'].sum() == 16  # overlap integrated once
    assert masks['OSFM'].sum() == 8
    assert masks['domain'].sum() == 20
    assert masks['JSN_L'].sum() == masks['OSFL'].sum()


def test_evaluation_manifest_is_hash_checked_and_expanded(tmp_path):
    from regional_correlation.cli import validate
    from regional_correlation.core import digest
    manifest = tmp_path/'cases.json'
    manifest.write_text(json.dumps([dict(id='1_L',side='L',raw_shape=[8,8],spacing_mm=[.2,.3])]))
    config = dict(cases=[], evaluation_manifest=str(manifest), evaluation_manifest_sha256=digest(manifest),
                  models={m: {} for m in MODELS}, region_specification=dict(version='legacy',source='fixture'), min_region_coverage=.8)
    validate(config)
    assert config['cases'][0]['id'] == '1_L'
    config['cases'] = []
    manifest.write_text('[]')
    with pytest.raises(ValueError, match='hash mismatch'):
        validate(config)


def test_independent_diagnostics_are_not_paired_comparisons():
    row = dict(model='kl_only', id='1_L', region='OSFL', grade=1, status='ok',region_mean=1., support_policy='selected_model_diagnostic')
    with pytest.raises(ValueError, match='model-specific support'):
        compare([row])


def test_shared_split_manifest_matches_inline_splits(tmp_path):
    from regional_correlation.core import digest, load_splits
    shared = tmp_path/'shared.json'
    shared.write_text(json.dumps(['1_L', '1_R', '2_L']))
    spec = dict(split_manifest=str(shared), split_manifest_sha256=digest(shared))
    assert load_splits(spec) == {'test': ['1_L', '1_R', '2_L']}
    _, report = provenance(['1_L', '2_L'], {m: spec for m in MODELS})
    assert all(r['splits']['test'] == {'knees': 3, 'patients': 2} for r in report.values())
    assert all(not r['evaluation_not_in_test'] for r in report.values())
    assert 'splits' not in spec  # no expansion of duplicated lists in configuration
    shared.write_text('[]')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_splits(spec)


def test_full_split_manifest_supports_saved_val_key(tmp_path):
    from regional_correlation.core import digest, load_splits
    shared = tmp_path/'full.json'
    shared.write_text(json.dumps(dict(train=['1_L'], val=['2_R'], test=['3_L'])))
    spec = dict(split_manifest=str(shared), split_manifest_sha256=digest(shared))
    assert load_splits(spec) == dict(train=['1_L'], validation=['2_R'], test=['3_L'])


def test_tiulpin_crop_bounds_match_clipping_and_integer_conversion():
    from regional_correlation.tiulpin_preprocessing import crop_bounds
    landmarks = np.array([[0.,10.],[50.,60.]], dtype=np.float32)
    assert crop_bounds(landmarks, (100,200), 1.) == [0,0,95,99]
    landmarks = np.array([[100.3,100.7],[200.3,200.7]], dtype=np.float32)
    assert crop_bounds(landmarks, (500,500), 1.) == [80,80,220,220]


def test_tiulpin_saved_png_verification_rejects_wrong_image(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pydicom
    from PIL import Image
    from regional_correlation.tiulpin_preprocessing import crop_bounds, read_points, recreate_png, verify_saved_png
    path = tmp_path/'1_L.pts'
    coordinates = [(100+i/2,100+i/3) for i in range(74)]
    path.write_text('version: 1\nn_points: 74\n{\n'+'\n'.join(f'{x} {y}' for x,y in coordinates)+'\n}\n')
    points_xy = read_points(path)
    assert points_xy.dtype == np.float32
    ds = SimpleNamespace(Rows=300,Columns=300,PixelSpacing=[1.,1.],pixel_array=np.arange(90000,dtype=np.float32).reshape(300,300))
    bounds = crop_bounds(points_xy, [300,300], 1.)
    png = tmp_path/'knee.png'
    Image.fromarray(recreate_png(ds,bounds)).save(png)
    case = dict(dicom='synthetic.dcm',png=str(png),raw_shape=[300,300])
    geometry = dict(landmarks_path=str(path),dicom_crop_bounds=bounds)
    monkeypatch.setattr(pydicom,'dcmread',lambda _:ds)
    assert verify_saved_png(case,geometry)['status'] == 'pixel_exact'
    Image.fromarray(np.zeros((310,310),dtype=np.uint8)).save(png)
    with pytest.raises(ValueError,match='does not match'):
        verify_saved_png(case,geometry)


def test_tiulpin_legacy_regions_use_mil_footprints():
    from regional_correlation.cli import load_geometry
    case = dict(geometry_kind='legacy_patch_union',side='L',raw_shape=[8,8],transforms={
        'kl_only':dict(source='fixture',patch_ids=[12],patch_bounds=[[0,0,4,4]]),
        'tiulpin':dict(source='recovered original code',dicom_crop_bounds=[0,0,8,8],png_shape=[310,310])})
    masks,transform = load_geometry(case,'tiulpin')
    assert masks['OSFL'].sum() == 16
    assert transform['dicom_crop_bounds'] == [0,0,8,8]


def test_full_cohort_selects_every_knee_and_explicit_limit_still_works():
    from regional_correlation.cli import select_cases
    cases = [dict(id=f'{i}_L') for i in range(1787)]
    config = dict(cases=cases, diagnostic_scope='full_cohort', diagnostic_pilot_size=6, validation={})
    assert select_cases(config, []) == cases
    assert len(select_cases(config, [], limit=4)) == 4
    config['diagnostic_scope'] = 'pilot'
    assert len(select_cases(config, [])) == 6
    with pytest.raises(ValueError, match='diagnostic only'):
        select_cases(config, [c['id'] for c in cases], confirmatory=True, limit=4)


def test_descriptive_correlations_keep_positive_grade_endpoint_and_report_counts():
    from regional_correlation.statistics import summarize_models
    rows = []
    for knee, grade_value, score in [('1_L',1,10),('1_R',2,20),('2_L',2,20),('3_R',3,30)]:
        rows.append(dict(model='kl_only',id=knee,side=knee[-1],region='OSFL',grade=grade_value,region_mean=score,status='ok'))
    rows.append(dict(rows[0],id='4_L',grade=0,region_mean=999,status='excluded_zero_by_policy'))
    rows.append(dict(rows[0],id='5_L',grade=3,region_mean=None,status='coverage_failure'))
    summary = summarize_models(rows)['models']['kl_only']
    assert summary['OSFL']['rho'] == pytest.approx(1)
    assert summary['OSFL']['knees'] == 4
    assert summary['OSFL']['patients'] == 3
    assert summary['OSFL']['grade_counts'] == {'1':1,'2':2,'3':1}
    assert summary['OSFL']['status_counts']['excluded_zero_by_policy'] == 1
    assert summary['OSFM']['rho'] is None
    assert summary['OSFM']['reason'] == 'fewer_than_three_eligible_knees'
    with pytest.raises(ValueError,match='Duplicate'):
        summarize_models(rows+[rows[0]])
