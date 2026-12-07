import json

import pytest

from regional_correlation import core
from regional_correlation.cli import validate


@pytest.fixture
def reference(tmp_path, monkeypatch):
    path = tmp_path / 'splits.json'
    data = dict(train=['1_L'], val=['2_L', '9491446_R'], test=['3_L', '4_R'])
    path.write_text(json.dumps(data))
    monkeypatch.setattr(core, 'AUTHORITATIVE_SPLITS_PATH', path)
    return path, data


def test_test_ids_come_from_full_reference_and_cannot_be_silently_dropped(reference):
    path, data = reference
    assert core.authoritative_test_ids() == ['3_L', '4_R']
    partitions = core.authoritative_partitions(['1_L', '2_L', '3_L', '4_R', '99_L'])
    assert partitions == dict(train=['1_L'], val=['2_L'], test=['3_L', '4_R'])
    with pytest.raises(ValueError, match='test knees unavailable'):
        core.authoritative_partitions(['1_L', '2_L', '3_L'])


def test_reference_rejects_duplicate_ids_and_patient_leakage(reference):
    path, data = reference
    data['test'].append('3_L')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Duplicate'):
        core.authoritative_splits()
    data['test'] = ['3_L', '4_R']
    data['train'] = ['3_R']
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='patient overlap'):
        core.authoritative_splits()


def test_prepared_cases_and_source_hash_must_match_reference(reference):
    path, data = reference
    config = dict(cases=[dict(id=k, side=k[-1], raw_shape=[8,8], spacing_mm=[1,1]) for k in data['test']],
                  models={}, region_specification=dict(version='fixture',source='synthetic'),
                  min_region_coverage=.8, validation={},
                  source_artifacts=dict(canonical_evaluation_list=dict(path=str(path),sha256=core.digest(path))))
    validate(config)
    config['cases'][1]['id'] = '5_R'
    with pytest.raises(ValueError, match='Prepared cases differ'):
        validate(config)
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='Authoritative split changed'):
        validate(config)


def test_comparison_split_does_not_establish_historical_checkpoint_provenance():
    spec = dict(splits=dict(train=['1_L'], validation=['2_L'], test=['3_R']),
                split_evidence=dict(status='comparison reference', checkpoint_association_verified=False))
    verified, audit = core.provenance(['3_R'], {'kl_only': spec})
    assert verified == []
    assert audit['kl_only']['status'] == 'unresolved'
    with pytest.raises(ValueError, match='confirmatory provenance failed'):
        core.provenance(['3_R'], {'kl_only': spec}, confirmatory=True)
