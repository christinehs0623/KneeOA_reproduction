"""DenseNet preprocessing, crop alignment and complete regional runner integration."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from regional_correlation.core import COLUMNS, REGIONS, digest
from regional_correlation.densenet import (DenseNetAdapter, crop_bounds, recreate_png,
                                          test_transform as make_transform, verify_saved_png)


def test_reference_preprocessing():
    from torchvision.transforms import v2 as transforms
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (83, 109), dtype=np.uint8)).convert('RGB')
    reference = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                    transforms.Normalize((.5, .5, .5), (.5, .5, .5))])
    np.testing.assert_array_equal(make_transform()(image), reference(image))
    assert make_transform()(image).shape == (3, 224, 224)


def test_crop_bounds_preserve_source_rounding_and_clipping():
    landmarks = np.tile([90.25, 130.75], (74, 1))
    landmarks[-1] = [210.75, 280.25]
    assert crop_bounds(landmarks, (400, 500)) == [40, 142, 260, 268]
    assert crop_bounds(landmarks, (250, 230)) == [40, 142, 229, 249]
    with pytest.raises(ValueError, match='74 finite'):
        crop_bounds(landmarks[:3], (250, 230))


def test_saved_png_verification_rejects_wrong_pixels_and_landmarks(tmp_path, monkeypatch):
    import pydicom
    image = np.arange(200 * 250, dtype=np.uint16).reshape(200, 250)
    ds = SimpleNamespace(pixel_array=image, Rows=200, Columns=250)
    landmarks = np.tile([100., 80.], (74, 1))
    landmarks[-1] = [180., 150.]
    pts = tmp_path / '1_L.pts'
    pts.write_text('{\n' + '\n'.join(f'{x} {y}' for x, y in landmarks) + '\n}\n')
    bounds = crop_bounds(landmarks, image.shape)
    png = tmp_path / 'knee.png'
    Image.fromarray(recreate_png(ds, bounds)).save(png)
    case = dict(raw_shape=[200, 250], dicom='fake.dcm', densenet_png=str(png))
    geometry = dict(landmarks_path=str(pts), landmarks_sha256=digest(pts), dicom_crop_bounds=bounds)
    monkeypatch.setattr(pydicom, 'dcmread', lambda path: ds)
    assert verify_saved_png(case, geometry)['status'] == 'pixel_exact'
    with Image.open(png) as im:
        corrupted = np.array(im)
    corrupted[0, 0] ^= 1
    Image.fromarray(corrupted).save(png)
    with pytest.raises(ValueError, match='Saved PNG'):
        verify_saved_png(case, geometry)
    pts.write_text(pts.read_text() + '\n')
    with pytest.raises(ValueError, match='landmarks changed'):
        verify_saved_png(case, geometry)


@pytest.fixture
def dense_case(tmp_path, monkeypatch):
    import torch
    from torch import nn
    from torchvision import models

    class ToyDenseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential()
            self.features.add_module('norm5', nn.Conv2d(3, 2, 1, bias=False))
            self.classifier = nn.Linear(2, 5)

        def forward(self, x):
            return self.classifier(self.features(x).mean((-2, -1)))

    monkeypatch.setattr(models, 'densenet161', lambda weights: ToyDenseNet())
    torch.manual_seed(8)
    checkpoint = tmp_path / 'dense.ckpt'
    torch.save(ToyDenseNet().state_dict(), checkpoint)
    norm = tmp_path / 'norm.npy'
    np.save(norm, np.full((2, 3), .5))
    spec = dict(checkpoint=str(checkpoint), normalization=str(norm), device='cpu',
                normalization_evidence='reference test.py', preprocessing='rgb_resize224_tensor_normalize_half',
                target_layer='features.norm5')
    png = tmp_path / 'knee.png'
    Image.fromarray(np.tile(np.arange(8, dtype=np.uint8) * 30, (6, 1))).save(png)
    geometry = dict(source='synthetic exact crop', dicom_crop_bounds=[2, 3, 10, 9], png_shape=[6, 8])
    case = dict(id='123_L', side='L', raw_shape=[12, 14], spacing_mm=[.2, .2],
                densenet_png=str(png), transforms={'densenet': geometry})
    return spec, case, geometry


def test_adapter_reconstructs_crop_without_left_flip(dense_case):
    from regional_correlation.geometry import resize
    spec, case, geometry = dense_case
    adapter = DenseNetAdapter('densenet', spec)
    left = adapter.attribute(case, geometry)
    right = adapter.attribute(dict(case, id='123_R', side='R'), geometry)
    np.testing.assert_array_equal(left['signed'], right['signed'])
    np.testing.assert_allclose(left['signed'][3:9, 2:10], resize(left['model_signed'], (6, 8)))
    expected = np.zeros((12, 14), bool)
    expected[3:9, 2:10] = True
    np.testing.assert_array_equal(left['support'], expected)
    assert np.all(left['positive'][~expected] == 0)
    np.testing.assert_allclose(left['probabilities'].sum(), 1, atol=1e-6)
    assert not adapter.model.features.norm5._forward_hooks


def test_strict_checkpoint_and_normalization(dense_case, tmp_path):
    import torch
    spec, _, _ = dense_case
    state = torch.load(spec['checkpoint'], weights_only=True)
    state['classifier.weight'] = state['classifier.weight'][:4]
    torch.save(state, spec['checkpoint'])
    with pytest.raises(RuntimeError, match='size mismatch'):
        DenseNetAdapter('densenet', spec)
    np.save(spec['normalization'], np.full((2, 3), .25))
    with pytest.raises(ValueError, match='mean/std of 0.5'):
        DenseNetAdapter('densenet', spec)


def test_dense_runner_reports_cache_controls_and_cli(dense_case, tmp_path, monkeypatch):
    from regional_correlation import cli
    spec, case, geometry = dense_case
    masks = tmp_path / 'geometry.npz'
    domain = np.zeros(case['raw_shape'], bool)
    domain[3:9, 2:10] = True
    np.savez(masks, id=np.array(case['id']), domain=domain, **{r: domain for r in REGIONS})
    case['geometry'] = str(masks)
    labels = tmp_path / 'labels.txt'
    labels.write_text('|'.join(['ID', 'SIDE', 'READPRJ', *COLUMNS.values()]) + '\n123|2|15|1|2|3|1|2|3\n')
    config = dict(cases=[case], models={'densenet': spec}, ground_truth=str(labels), reading_project='15',
                  region_specification=dict(version='synthetic', source='synthetic known regions'),
                  min_region_coverage=.8, support_policy='selected_model_diagnostic', diagnostic_scope='full_cohort',
                  cache_dir=str(tmp_path / 'cache'), overlay_count=1, control_case_count=1, seed=7)
    a = cli.run(config, tmp_path / 'output', ('densenet',))
    b = cli.run(config, tmp_path / 'output', ('densenet',))
    assert a != b
    assert len(list((tmp_path / 'cache').glob('*.npz'))) == 1
    rows = json.loads((a / 'measurements.json').read_text())
    assert rows == json.loads((b / 'measurements.json').read_text())
    assert len(rows) == 6 and all(r['model'] == 'densenet' for r in rows)
    summary = json.loads((a / 'cam_correlations.json').read_text())
    assert set(summary['models']['densenet']) == {'Grad-CAM'}
    assert 'densenet' in json.loads((a / 'correlations.json').read_text())['models']
    controls = json.loads((a / 'controls_summary.json').read_text())
    assert any(r['model'] == 'densenet' and r['control'] == 'randomized_final_head' for r in controls)
    with np.load(a / 'densenet/123_L-cams.npz') as artifact:
        assert artifact['model_signed'].ndim == 2
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps(config))
    calls = []
    monkeypatch.setattr(cli, 'run', lambda *args: calls.append(args))
    cli.main(default_model='densenet', argv=['run', '--config', str(config_file), '--limit', '1'])
    assert calls[0][2] == ('densenet',)
    original = cli.cache_identity(case, spec, 'densenet')
    Image.new('L', (8, 6)).save(case['densenet_png'])
    assert cli.cache_identity(case, spec, 'densenet') != original


def test_test_split_is_applied_before_limit():
    from regional_correlation.cli import select_cases
    cases = [dict(id=f'{i}_R') for i in range(5)]
    spec = dict(evaluation_split='test', splits={'test': ['2_R', '4_R']})
    config = dict(cases=cases, models={'densenet': spec}, diagnostic_scope='full_cohort')
    assert select_cases(config, [], limit=1, model_names=('densenet',)) == [cases[2]]
    spec['evaluation_split'] = 'all'
    assert select_cases(config, [], model_names=('densenet',)) == cases
    spec['evaluation_split'] = 'test'
    spec['splits'] = {'test': ['9_R']}
    with pytest.raises(ValueError, match='No evaluation cases'):
        select_cases(config, [], model_names=('densenet',))
