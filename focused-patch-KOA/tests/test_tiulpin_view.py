"""Source field of view must agree with both model inputs and reconstructed CAMs."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from regional_correlation.adapters import tiulpin_canvas
from regional_correlation.tiulpin_preprocessing import branch_boxes, branch_inputs, field_of_view


def test_original_inputs_are_pixel_exact():
    image = Image.fromarray(np.random.default_rng(4).integers(0, 256, (300, 300), dtype=np.uint8))
    views, boxes = branch_inputs(image)
    assert boxes == ((0, 100, 128, 228), (172, 100, 300, 228))
    np.testing.assert_array_equal(views[0], image.crop(boxes[0]))
    np.testing.assert_array_equal(views[1], image.crop(boxes[1]).transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    assert field_of_view({})['variant'] == 'historical'


def test_wider_inputs_include_new_anatomy_and_keep_model_shape():
    a = np.zeros((300, 300), dtype=np.uint8)
    a[64:100, :] = 255  # entirely outside the historical windows
    views, boxes = branch_inputs(Image.fromarray(a), 200)
    assert boxes == ((0, 64, 200, 264), (100, 64, 300, 264))
    assert all(v.size == (128, 128) for v in views)
    assert all(np.array(v).max() == 255 for v in views)
    assert field_of_view({'branch_crop_size': 200})['variant'] == 'wider_context_experimental'


@pytest.mark.parametrize('size', [128, 129, 200, 256, 300])
def test_windows_stay_inside_image_and_contain_historical_windows(size):
    for original, new in zip(branch_boxes(), branch_boxes(size)):
        x0, y0, x1, y1 = new
        assert 0 <= x0 < x1 <= 300 and 0 <= y0 < y1 <= 300
        assert x1-x0 == y1-y0 == size
        assert x0 <= original[0] and y0 <= original[1]
        assert x1 >= original[2] and y1 >= original[3]


@pytest.mark.parametrize('size', [0, 127, 301, 200.5, '200', True])
def test_invalid_window_size_is_rejected(size):
    with pytest.raises(ValueError, match='branch_crop_size'):
        branch_boxes(size)


def test_reconstruction_expands_support_and_unflips_medial_map():
    pattern = np.array([[[-1., 2.], [-1., 2.]]])
    maps = [pattern.copy() for _ in range(6)]
    old_signed, _, old_support = tiulpin_canvas(maps, branch_boxes())
    signed, positive, support = tiulpin_canvas(maps, branch_boxes(200))
    assert old_support.sum() == 2 * 128**2
    assert support.sum() == 300 * 200
    assert support[old_support].all()
    assert not old_support[164, 150] and support[164, 150]
    assert signed[164, 0] == -3 and signed[164, 299] == -3
    assert positive[164, 0] == positive[164, 299] == 0
    assert signed[164, 150] > 0  # contributions from both overlapping views
    assert np.isfinite(signed).all() and np.isfinite(old_signed).all()


@pytest.mark.parametrize('side', ['L', 'R'])
def test_adapter_uses_wide_views_and_maps_back_to_correct_side(tmp_path, monkeypatch, side):
    torch = pytest.importorskip('torch')
    from regional_correlation import adapters

    class Recorder:
        branch = SimpleNamespace(block3=object())

        def __init__(self):
            self.inputs = None

        def __call__(self, lateral, medial):
            self.inputs = (lateral.detach().numpy(), medial.detach().numpy())
            return torch.zeros((1, 5))

    def fake_gradcam(forward, layers):
        forward()
        maps = [np.full((1, 2, 2), value) for _ in range(3) for value in (1., 2.)]
        return maps, np.full(5, .2), None

    monkeypatch.setattr(adapters, 'gradcam', fake_gradcam)
    model = adapters.TiulpinAdapter.__new__(adapters.TiulpinAdapter)
    model.spec = {'preprocessing': 'png8_resize350_flip_left_crop300_pair128'}
    model.field_of_view = field_of_view({'branch_crop_size': 200})
    model.device, model.mean, model.std = 'cpu', [0.], [1.]
    model.networks = [Recorder() for _ in range(3)]
    array = np.random.default_rng(8).integers(0, 256, (350, 350), dtype=np.uint8)
    image = Image.fromarray(array)
    path = tmp_path / 'knee.png'
    image.save(path)
    case = dict(png=str(path), side=side, raw_shape=[350, 350])
    geometry = dict(png_shape=[350, 350], dicom_crop_bounds=[0, 0, 350, 350])
    result = model.attribute(case, geometry)
    oriented = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if side == 'L' else image
    oriented = oriented.crop((25, 25, 325, 325))
    manual = [oriented.crop((0, 64, 200, 264)).resize((128, 128), Image.Resampling.BICUBIC),
              oriented.crop((100, 64, 300, 264)).resize((128, 128), Image.Resampling.BICUBIC).transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    for observed, expected in zip(model.networks[0].inputs, manual):
        np.testing.assert_allclose(observed[0, 0], np.asarray(expected, dtype=np.float32) / 255)
    expected_support = np.zeros((350, 350), bool)
    expected_support[89:289, 25:325] = True
    np.testing.assert_array_equal(result['support'], expected_support)
    assert result['signed'][164, 40] == (6 if side == 'L' else 3)
    assert result['signed'][164, 310] == (3 if side == 'L' else 6)


def test_command_line_override_records_effective_size(tmp_path, monkeypatch):
    import json
    from regional_correlation import cli
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'models': {'tiulpin': {'branch_crop_size': 200}}}))
    calls = []
    monkeypatch.setattr(cli, 'run', lambda *args: calls.append(args))
    cli.main(default_model='tiulpin', argv=['run', '--config', str(path), '--tiulpin-crop-size', '128'])
    assert calls[0][0]['models']['tiulpin']['branch_crop_size'] == 128
