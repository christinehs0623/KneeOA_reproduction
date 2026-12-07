import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from oarsigrading.training import fixed_split as split
from oarsigrading.training import session
from oarsigrading.kvs import GlobalKVS
from oarsigrading.training.model import MultiTaskClassificationLoss
from oarsigrading.dataset.utils import make_weights_for_multiclass
from oarsigrading.evaluation import metrics


def fixture(first_patient=9000000):
    patients = [first_patient] + list(range(9000001, 9000005))
    pool = [f'{patient}_{side}' for patient in patients for side in ('L', 'R')]
    test = ['9999999_L', '9999999_R']
    reference = dict(train=pool[:8], val=pool[8:], test=test)
    rows = [[k, i % 5] for i, k in enumerate(pool + test)]
    protocol = dict(version=1, n_folds=5, split_seed=42,
                    excluded_ids=['9491446_R'], reference_sha256=split.digest(reference),
                    ordered_eligible=rows, pool_ids=pool, test_ids=test,
                    folds=[dict(fold=i, train=[k for k in pool if k not in pool[2*i:2*i+2]],
                                val=pool[2*i:2*i+2]) for i in range(5)])
    meta = pd.DataFrame([
        dict(ID=int(k.split('_')[0]), SIDE=1 if k.endswith('R') else 2,
             VISIT='00', knee_id=k, fname=k + '.png',
             **{col: grade if col == 'XRKL' else -999 for col in split.TARGETS})
        for k, grade in rows])
    return protocol, reference, meta


class FixedSplitTests(unittest.TestCase):
    def setUp(self):
        self.protocol, self.reference, self.meta = fixture()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.protocol_path = self.root / 'cv_folds.json'
        self.reference_path = self.root / 'splits.json'
        self.write_protocol()

    def tearDown(self):
        self.temp.cleanup()

    def write_protocol(self):
        self.protocol_path.write_text(json.dumps(self.protocol))
        self.reference_path.write_text(json.dumps(self.reference))

    def test_exact_ids_order_and_patient_separation(self):
        protocol, _ = split.load_protocol(self.protocol_path, self.reference_path)
        trainval, test, folds = split.apply_protocol(self.meta.sample(frac=1), protocol)
        self.assertEqual(test.knee_id.tolist(), protocol['test_ids'])
        self.assertEqual(trainval.knee_id.tolist(), protocol['pool_ids'])
        for fold, (train_idx, val_idx) in zip(protocol['folds'], folds):
            train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]
            self.assertEqual(train.knee_id.tolist(), fold['train'])
            self.assertEqual(val.knee_id.tolist(), fold['val'])
            self.assertFalse(set(train.ID) & set(val.ID))
            self.assertFalse((set(train.ID) | set(val.ID)) & set(test.ID))

    def test_changed_reference_is_rejected(self):
        self.reference['test'].reverse()
        self.write_protocol()
        with self.assertRaisesRegex(ValueError, 'stale'):
            split.load_protocol(self.protocol_path, self.reference_path)

    def test_wrong_test_order_is_rejected(self):
        self.protocol['test_ids'] = self.protocol['test_ids'][::-1]
        self.write_protocol()
        with self.assertRaisesRegex(ValueError, 'IDs/order'):
            split.load_protocol(self.protocol_path, self.reference_path)

    def test_patient_leakage_is_rejected(self):
        fold = self.protocol['folds'][0]
        fold['train'][0], fold['val'][0] = fold['val'][0], fold['train'][0]
        self.write_protocol()
        with self.assertRaisesRegex(ValueError, 'Patient leakage'):
            split.load_protocol(self.protocol_path, self.reference_path)

    def test_missing_train_or_test_input_is_rejected(self):
        for row in (0, len(self.meta) - 1):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, 'cohort is incomplete'):
                split.apply_protocol(self.meta.drop(row), self.protocol)

    def test_local_exception_removes_only_that_knee_with_or_without_image(self):
        protocol, _, meta = fixture(first_patient=9772977)
        original = json.dumps(protocol, sort_keys=True)
        for available in (meta, meta[meta.knee_id != '9772977_R']):
            with self.subTest(image_present=len(available) == len(meta)):
                trainval, test, folds = split.apply_protocol(available, protocol)
                self.assertEqual(trainval.knee_id.tolist(),
                                 [k for k in protocol['pool_ids'] if k != '9772977_R'])
                self.assertIn('9772977_L', set(trainval.knee_id))
                self.assertEqual(test.knee_id.tolist(), protocol['test_ids'])
                for fold, (train_idx, val_idx) in zip(protocol['folds'], folds):
                    self.assertEqual(trainval.iloc[train_idx].knee_id.tolist(),
                                     [k for k in fold['train'] if k != '9772977_R'])
                    self.assertEqual(trainval.iloc[val_idx].knee_id.tolist(),
                                     [k for k in fold['val'] if k != '9772977_R'])
        self.assertEqual(json.dumps(protocol, sort_keys=True), original)
        with self.assertRaisesRegex(ValueError, 'cohort is incomplete'):
            split.apply_protocol(meta[~meta.knee_id.isin(['9772977_R', '9772977_L'])], protocol)

    def test_local_exception_cannot_remove_a_test_knee(self):
        self.protocol['test_ids'].append('9772977_R')
        with self.assertRaisesRegex(ValueError, 'must not change the fixed test set'):
            split.effective_protocol(self.protocol)

    def test_duplicate_knee_or_changed_kl_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            split.apply_protocol(pd.concat([self.meta, self.meta.iloc[:1]]), self.protocol)
        bad = self.meta.copy()
        bad.loc[0, 'XRKL'] = 4
        with self.assertRaisesRegex(ValueError, 'KL labels differ'):
            split.apply_protocol(bad, self.protocol)

    def test_metadata_retains_partial_labels_and_uses_read_priority(self):
        rows = []
        for project, grade in [(37, 3), (15, 1)]:
            rows.append(dict(ID=9000000, SIDE=1, READPRJ=project,
                             **{'V00' + c: grade for c in split.TARGETS}))
        rows[1]['V00XROSTL'] = np.nan
        path = self.root / 'labels.txt'
        pd.DataFrame(rows).to_csv(path, sep='|', index=False)
        (self.root / '9000000_00_R.png').touch()
        meta = split.build_oai_metadata(path, self.root)
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta.iloc[0].XRKL, 1)
        self.assertEqual(meta.iloc[0].XROSTL, -999)

    def test_saved_test_set_and_protocol_are_verified(self):
        _, test, _ = split.apply_protocol(self.meta, self.protocol)
        path = self.root / 'test_meta.pkl'
        test.to_pickle(path)
        actual = split.load_test_metadata(path, self.protocol_path, split.digest(self.protocol))
        pd.testing.assert_frame_equal(actual, test)
        test.iloc[::-1].to_pickle(path)
        with self.assertRaisesRegex(ValueError, 'fixed Joint test'):
            split.load_test_metadata(path, self.protocol_path, split.digest(self.protocol))
        with self.assertRaisesRegex(ValueError, 'training session'):
            split.load_test_metadata(path, self.protocol_path, 'bad-digest')

    def test_session_preserves_shared_indices_and_saves_test_manifest(self):
        self.protocol, self.reference, self.meta = fixture(first_patient=9772977)
        self.write_protocol()
        effective = split.effective_protocol(self.protocol)
        kvs = GlobalKVS()
        previous = kvs._d
        kvs._d = {}
        self.addCleanup(setattr, kvs, '_d', previous)
        args = SimpleNamespace(train_set='oai', n_folds=5, fold=2,
                               split_protocol=str(self.protocol_path),
                               split_reference=str(self.reference_path),
                               meta_root='unused', dataset_root='unused', snapshots=str(self.root))
        kvs.update('args', args)
        kvs.update('snapshot_name', 'run')
        (self.root / 'run').mkdir()
        available = self.meta[self.meta.knee_id != '9772977_R'].sample(frac=1)
        with patch.object(session, 'build_oai_metadata', return_value=available):
            session.init_metadata()
        with patch.object(session, 'SummaryWriter'):
            writers = session.init_folds()
        self.assertEqual(list(writers), [2])
        train_idx, val_idx = kvs['cv_split_train'][2]
        self.assertEqual(kvs['oai_meta'].iloc[train_idx].knee_id.tolist(), effective['folds'][2]['train'])
        self.assertEqual(kvs['oai_meta'].iloc[val_idx].knee_id.tolist(), effective['folds'][2]['val'])
        saved = pd.read_pickle(self.root / 'run/test_meta.pkl')
        self.assertEqual(saved.knee_id.tolist(), self.protocol['test_ids'])
        self.assertEqual(json.loads((self.root / 'run/cv_folds.json').read_text()), self.protocol)
        self.assertEqual(json.loads((self.root / 'run/effective_cv_folds.json').read_text()), effective)
        self.assertEqual(kvs['local_excluded_ids'], ['9772977_R'])
        self.assertEqual(kvs['effective_split_protocol_sha256'], split.digest(effective))


class MissingTargetTests(unittest.TestCase):
    def test_loss_ignores_missing_labels_and_all_missing_head(self):
        pred = [torch.randn(3, 4, requires_grad=True) for _ in range(2)]
        target = torch.tensor([[1, -999], [-999, -999], [2, -999]])
        loss = MultiTaskClassificationLoss()(pred, target)
        expected = torch.nn.functional.cross_entropy(pred[0][[0, 2]], target[[0, 2], 0]) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(pred[0].grad[1], torch.zeros(4)))
        self.assertTrue(torch.equal(pred[1].grad, torch.zeros(3, 4)))

    def test_metrics_mask_ground_truth_in_the_correct_direction(self):
        gt = np.array([[0], [0], [1], [1], [-999]])
        pred = np.array([[0], [0], [0], [1], [4]])
        result = metrics.compute_metrics(gt, pred, kl_only=True)
        self.assertEqual(result['acc_kl'], balanced_accuracy_score(gt[:4, 0], pred[:4, 0]))
        self.assertAlmostEqual(result['acc_kl'], 0.75)

    def test_sampling_weights_ignore_missing_targets_and_absent_classes(self):
        weights, samples = make_weights_for_multiclass(np.array([0, 2, 2, -999]))
        torch.testing.assert_close(weights, torch.tensor([1, 0, 0.5], dtype=torch.double))
        torch.testing.assert_close(samples, torch.tensor([1, 0.5, 0.5, 0], dtype=torch.double))


if __name__ == '__main__':
    unittest.main()
