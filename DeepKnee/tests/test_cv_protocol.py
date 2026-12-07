import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ouludeepknee import cv_protocol as module
from ouludeepknee.splits import SPLITS_PATH
from ouludeepknee.train.dataset import make_fold_split


def knee_ids(items):
    return [Path(path).stem.replace('_00_', '_') for path, _ in items]


class SharedFoldTests(unittest.TestCase):
    def test_all_five_folds_match_joint_except_approved_exclusion_for_any_seed(self):
        source = module.load_protocol()
        protocol = module.load_training_protocol()
        joint_path = SPLITS_PATH.resolve().parent / 'cv_folds.json'
        self.assertTrue(os.path.samefile(module.FOLDS_PATH, joint_path))
        joint = json.loads(joint_path.read_text())
        labels = dict(joint['ordered_eligible'])
        # Deliberately reverse source ordering; output must follow Joint's IDs.
        pool = [(f"/images/{k.replace('_', '_00_')}.png", labels[k])
                for k in reversed(protocol['pool_ids'])]
        self.assertEqual(len(pool), 7157)
        self.assertEqual(protocol['local_excluded_ids'], ['9772977_R'])
        self.assertEqual(protocol['source_protocol_sha256'], module.digest(source))
        self.assertEqual(protocol['test_ids'], joint['test_ids'])
        self.assertEqual(len(protocol['test_ids']), 1794)
        for seed in (42, 123):
            for fold in joint['folds']:
                train, val = make_fold_split(pool, seed=seed, fold=fold['fold'])
                self.assertEqual(knee_ids(train), [k for k in fold['train'] if k != '9772977_R'])
                self.assertEqual(knee_ids(val), [k for k in fold['val'] if k != '9772977_R'])
                train_patients = {k.rsplit('_', 1)[0] for k in knee_ids(train)}
                val_patients = {k.rsplit('_', 1)[0] for k in knee_ids(val)}
                self.assertFalse(train_patients & val_patients)


class FoldValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'folds.json'
        self.pool_ids = [f'{patient}_{side}' for patient in range(1001, 1006)
                         for side in ('L', 'R')]
        self.reference = dict(train=self.pool_ids + ['9491446_R'],
                              val=['2001_L'], test=['9001_L', '9001_R'])
        self.pool_ids.append('2001_L')
        self.protocol = dict(
            version=1, n_folds=5, split_seed=42,
            reference_sha256=module.digest(self.reference),
            excluded_ids=['9491446_R'], pool_ids=self.pool_ids,
            ordered_eligible=[[k, 0] for k in self.pool_ids + self.reference['test']],
            test_ids=self.reference['test'], folds=[])
        for fold in range(5):
            val = [k for k in self.pool_ids if k.startswith(str(1001 + fold) + '_')]
            if fold == 0:
                val.append('2001_L')
            self.protocol['folds'].append(dict(
                fold=fold, train=[k for k in self.pool_ids if k not in val], val=val))
        self.path.write_text(json.dumps(self.protocol))
        for mock in (patch.object(module, 'FOLDS_PATH', self.path),
                     patch.object(module, 'load_splits', return_value=self.reference)):
            mock.start()
            self.addCleanup(mock.stop)
        for grade in range(5):
            (self.root / str(grade)).mkdir()
        self.images = {}
        for knee, _ in self.protocol['ordered_eligible'] + [['9491446_R', 0], ['9999_R', 0]]:
            path = self.root / '0' / (knee.replace('_', '_00_') + '.png')
            path.touch()
            self.images[knee] = path

    def test_source_selection_excludes_extra_knees_and_preserves_order(self):
        pool, test = module.make_training_split(self.root)
        self.assertEqual(knee_ids(pool), self.protocol['pool_ids'])
        self.assertEqual(knee_ids(test), self.protocol['test_ids'])
        self.assertNotIn('9491446_R', knee_ids(pool))
        cwd = Path.cwd()
        try:
            os.chdir(self.root)
            self.assertEqual(module.load_protocol(), self.protocol)
        finally:
            os.chdir(cwd)

    def test_missing_training_validation_or_test_image_fails(self):
        for knee in ('1001_L', '9001_R'):
            with self.subTest(knee=knee):
                self.images[knee].unlink()
                with self.assertRaises(FileNotFoundError):
                    module.make_training_split(self.root)
                self.images[knee].touch()

    def test_approved_missing_knee_is_removed_from_each_fold_and_recorded(self):
        self.images['1001_R'].unlink()
        with patch.object(module, 'LOCAL_EXCLUDED_IDS', {'1001_R'}):
            protocol = module.load_training_protocol()
            pool, test = module.make_training_split(self.root, protocol)
            self.assertEqual(protocol['local_excluded_ids'], ['1001_R'])
            self.assertEqual(protocol['source_protocol_sha256'], module.digest(self.protocol))
            self.assertNotIn('1001_R', knee_ids(pool))
            self.assertEqual(knee_ids(test), self.protocol['test_ids'])
            for fold in self.protocol['folds']:
                train, val = make_fold_split(pool, fold=fold['fold'], protocol=protocol)
                self.assertEqual(knee_ids(train), [k for k in fold['train'] if k != '1001_R'])
                self.assertEqual(knee_ids(val), [k for k in fold['val'] if k != '1001_R'])
            self.assertEqual(json.loads(self.path.read_text()), self.protocol)

    def test_local_exclusion_cannot_remove_a_test_knee(self):
        with patch.object(module, 'LOCAL_EXCLUDED_IDS', {'9001_R'}):
            with self.assertRaisesRegex(ValueError, 'never remove a shared test knee'):
                module.load_training_protocol()

    def test_differing_folder_labels_keep_knees_and_use_joint_grades(self):
        for knee in ('1001_L', '9001_R'):
            path = self.images[knee]
            path.rename(self.root / '1' / path.name)
        with self.assertWarnsRegex(UserWarning, '2 PNG folder KL labels differ'):
            pool, test = module.make_training_split(self.root)
        self.assertEqual(knee_ids(pool), self.protocol['pool_ids'])
        self.assertEqual(knee_ids(test), self.protocol['test_ids'])
        self.assertTrue(all(grade == 0 for _, grade in pool + test))
        for fold in range(5):
            train, val = make_fold_split(pool, fold=fold)
            self.assertEqual(len(train) + len(val), len(pool))
            self.assertTrue(all(grade == 0 for _, grade in train + val))

    def test_duplicate_image_fails(self):
        path = self.images['1001_L']
        (self.root / '1' / path.name).touch()
        with self.assertRaisesRegex(ValueError, 'Duplicate source image'):
            module.make_training_split(self.root)

    def test_incomplete_duplicate_or_differently_labelled_pool_fails(self):
        pool, _ = module.make_training_split(self.root)
        for invalid in (pool[:-1], pool + [pool[0]],
                        [(pool[0][0], 1)] + pool[1:]):
            with self.subTest(pool=invalid):
                with self.assertRaises(ValueError):
                    make_fold_split(invalid)
        for args in (dict(n_folds=3), dict(fold=-1), dict(fold=5)):
            with self.assertRaises(ValueError):
                make_fold_split(pool, **args)

    def test_stale_reference_or_changed_test_cohort_fails(self):
        for key, value in (('reference_sha256', 'stale'),
                           ('test_ids', self.reference['test'][::-1])):
            bad = copy.deepcopy(self.protocol)
            bad[key] = value
            self.path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                module.load_protocol()

    def test_patient_leakage_and_repeated_validation_folds_fail(self):
        bad = copy.deepcopy(self.protocol)
        bad['folds'][0]['val'].remove('1001_R')
        bad['folds'][0]['train'].append('1001_R')
        self.path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, 'Patient leakage'):
            module.load_protocol()
        bad = copy.deepcopy(self.protocol)
        bad['folds'][1] = dict(bad['folds'][0], fold=1)
        self.path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, 'validated exactly once'):
            module.load_protocol()


if __name__ == '__main__':
    unittest.main()
