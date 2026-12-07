"""Regression checks for the complete-model five-method MIL ensemble.

Written for a subsequent user-run test session; not executed for this change.
"""
import numpy as np
import pytest

from regional_correlation.mil_ensemble import average_maps, method_description


def test_methods_are_equally_weighted_without_erasing_patch_amplitudes():
    raw = np.array([[[1.]], [[2.]]])
    maps = [raw * scale for scale in (1, 2, 10, 100, 1000)]
    signed, positive = average_maps(maps)
    np.testing.assert_allclose(positive, raw / 2)
    np.testing.assert_allclose(signed, positive)


def test_positive_maps_are_rectified_before_averaging():
    maps = [np.ones((1, 2, 2)) for _ in range(4)] + [-np.ones((1, 2, 2))]
    signed, positive = average_maps(maps)
    np.testing.assert_allclose(signed, .6)
    np.testing.assert_allclose(positive, .8)
    assert method_description('tiulpin') == 'Grad-CAM'
    assert 'Score-CAM' in method_description('kl_only')
    assert method_description('kl_only') == method_description('kl_oarsi')


def toy_model(multitask):
    torch = pytest.importorskip('torch')

    class Aggregator(torch.nn.Module):
        def forward(self, embeddings):
            attention = embeddings[:, :1].softmax(0)
            return attention, (attention * embeddings).sum(0, keepdim=True)

    class Heads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.aux = torch.nn.Linear(2, 4)
            self.kl = torch.nn.Linear(2, 5)

        def forward(self, features):
            return [self.aux(features), self.kl(features)]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_feature_extractor = torch.nn.Sequential(
                torch.nn.Conv2d(1, 2, 1), torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
            self.aggregator = Aggregator()
            if multitask:
                self.oai_task_num_classes = {'jsnm': 4, 'kl': 5}
                self.oai_heads = Heads()
            else:
                self.classifier = torch.nn.Linear(2, 5)

        def forward(self, bags):
            embeddings = self.patch_feature_extractor(bags[0])
            attention, aggregate = self.aggregator(embeddings)
            if multitask:
                values = self.oai_heads(aggregate)
                output = dict(zip(self.oai_task_num_classes, values))
            else:
                output = self.classifier(aggregate)
            return output, attention

    return Model().eval()


@pytest.mark.parametrize('multitask', [False, True])
def test_context_replacement_matches_full_forward_and_ensemble_cleans_hooks(multitask):
    torch = pytest.importorskip('torch')
    from regional_correlation.adapters import expected_kl
    from regional_correlation.mil_ensemble import _replacement_scores, mil_cam_ensemble

    torch.manual_seed(7)
    model = toy_model(multitask)
    bag = torch.rand(3, 1, 4, 4)
    replacement = bag[1:2] * .25
    with torch.no_grad():
        embeddings = model.patch_feature_extractor(bag)
        score = _replacement_scores(model, embeddings, 1, model.patch_feature_extractor(replacement))[0]
        changed_bag = bag.clone()
        changed_bag[1] = replacement[0]
        output = model([changed_bag])[0]
        logits = output['kl'] if multitask else output
        torch.testing.assert_close(score, expected_kl(logits))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    signed, positive, probabilities, attention, components = mil_cam_ensemble(
        model, bag, 'patch_feature_extractor.0', batch_size=1, return_components=True)
    assert components['patch_cam_raw'].shape == (5, 3, 4, 4)
    np.testing.assert_allclose(components['patch_cam_signed'].mean(axis=0), signed)
    np.testing.assert_allclose(components['patch_cam_positive'].mean(axis=0), positive)
    np.testing.assert_allclose(components['patch_cam_raw'] / components['cam_scales'][:, None, None, None],
                               components['patch_cam_signed'])
    assert signed.shape == positive.shape == (3, 4, 4)
    assert np.isfinite(signed).all() and np.isfinite(positive).all()
    assert (positive >= 0).all() and positive.max() <= 1
    assert np.isclose(probabilities.sum(), 1) and np.isclose(attention.sum(), 1)
    assert all(not module._forward_hooks for module in model.modules())
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())


def test_component_reconstruction_matches_ensemble_and_preview_layout(tmp_path):
    from PIL import Image
    from regional_correlation.cam_outputs import iter_method_maps, save_patch_maps, preview_panel, save_panels
    from regional_correlation.core import REGIONS
    from regional_correlation.geometry import reconstruct
    from regional_correlation.mil_ensemble import METHODS, scaled_maps

    raw = np.random.default_rng(2).normal(size=(5, 2, 2, 2))
    signed, positive, scales = scaled_maps(raw)
    geometry = dict(patch_bounds=[[0, 0, 3, 4], [2, 0, 5, 4]])
    ensemble, support = reconstruct(positive.mean(axis=0), geometry['patch_bounds'], (4, 5), True)
    artifact = dict(positive=ensemble, support=support, cam_components=np.array(METHODS),
                    patch_cam_raw=raw, patch_cam_signed=signed, patch_cam_positive=positive,
                    cam_scales=scales, patch_signed=signed.mean(axis=0),
                    patch_positive=positive.mean(axis=0), patch_ids=np.array([12, 18]))
    views = list(iter_method_maps('kl_only', artifact, geometry, (4, 5), 'L'))
    assert [name for name, _ in views] == [*METHODS, 'Ensemble']
    np.testing.assert_allclose(np.mean([a for _, a in views[:5]], axis=0), views[-1][1])
    archive = tmp_path / 'maps.npz'
    save_patch_maps(archive, artifact, geometry)
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['patch_cam_raw'], raw)
        assert saved['cam_components'].tolist() == list(METHODS)
    arrays = dict(domain=support, **{region: support for region in REGIONS})
    panels = [preview_panel(a, support, arrays, name) for name, a in views]
    path = tmp_path / 'preview.png'
    save_panels(path, panels)
    with Image.open(path) as image:
        assert image.size == (1200, 860)


def test_component_correlations_are_grouped_by_method():
    from regional_correlation.cam_outputs import summarize_methods, report_tables

    rows = []
    for method, scores in [('Grad-CAM', [1, 2, 3]), ('Layer-CAM', [3, 2, 1]), ('Ensemble', [2, 2, 2])]:
        for i, score in enumerate(scores, 1):
            rows.append(dict(model='kl_only', id=f'{i}_L', side='L', region='JSN_M',
                             grade=i, region_mean=score, status='ok', cam_method=method))
    summary = summarize_methods(rows)
    methods = summary['models']['kl_only']
    assert methods['Grad-CAM']['JSN_M']['rho'] == pytest.approx(1)
    assert methods['Layer-CAM']['JSN_M']['rho'] == pytest.approx(-1)
    assert methods['Ensemble']['JSN_M']['rho'] is None
    table = report_tables(summary)
    assert 'Grad-CAM' in table and 'Layer-CAM' in table and 'Ensemble' in table
