import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
from ouludeepknee import splits as module

IS_DEEP = True


class AuthoritativeSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'authoritative.json'
        self.splits = {'train': ['3_L'], 'val': ['4_R'], 'test': ['1_L', '2_R']}
        self.manifest.write_text(json.dumps(self.splits))
        mocked = patch.object(module, 'SPLITS_PATH', self.manifest)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.sources = [self.root / 'images'] if IS_DEEP else [self.root / 'images' / name for name in ('train', 'val', 'test')]
        for source in self.sources:
            for label in range(5):
                (source / str(label)).mkdir(parents=True)
        self.paths = {}
        for i, knee in enumerate(['1_L', '2_R', '3_L', '4_R', '1_R', '99_R']):
            filename = knee.replace('_', '_00_') if IS_DEEP else knee
            source = self.sources[i % len(self.sources)]
            path = source / '0' / (filename + '.png')
            Image.new('RGB', (4, 4), color='white').save(path)
            self.paths[knee] = path

    def select_test(self):
        if IS_DEEP:
            return module.make_test_split(self.sources[0])[1]
        return module.image_subset(self.sources, set(self.splits['test']), None, 'test')

    def test_exact_reference_and_cwd_independence(self):
        cwd = Path.cwd()
        (self.root / 'splits.json').write_text(json.dumps({'test': ['999_L']}))
        try:
            os.chdir(self.root)
            self.assertEqual(module.load_splits(), self.splits)
            self.assertEqual(module.load_test_ids(), ['1_L', '2_R'])
        finally:
            os.chdir(cwd)

    def test_invalid_or_overlapping_reference_fails(self):
        for name, replacement in [('test', []), ('test', ['1_L', '1_L']), ('test', ['wrong']),
                                   ('test', '1_L'), ('train', ['1_R'])]:
            bad = copy.deepcopy(self.splits)
            bad[name] = replacement
            self.manifest.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                module.load_splits()

    def test_alternate_manifest_cannot_override_reference(self):
        alternate = self.root / 'alternate.json'
        alternate.write_text(json.dumps(self.splits))
        self.assertEqual(module.load_splits(alternate), self.splits)
        changed = copy.deepcopy(self.splits)
        changed['test'] = ['5_L']
        alternate.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            module.load_splits(alternate)

    def test_reference_updates_are_loaded(self):
        self.splits['test'] = ['5_L', '2_R']
        self.manifest.write_text(json.dumps(self.splits))
        self.assertEqual(module.load_test_ids(), ['5_L', '2_R'])

    def test_exact_test_selection_ignores_folder_assignment(self):
        selected = self.select_test()
        self.assertEqual(len(selected), 2)
        if IS_DEEP:
            self.assertEqual([Path(p).stem for p, _ in selected], ['1_00_L', '2_00_R'])
            pool, _ = module.make_test_split(self.sources[0], seed=999, test_frac=.9)
            self.assertEqual({Path(p).stem for p, _ in pool}, {'3_00_L', '4_00_R'})
        else:
            image, label = selected[0]
            self.assertEqual(image.size, (4, 4))
            self.assertEqual(label, 0)

    def test_missing_test_image_fails(self):
        self.paths['2_R'].unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.select_test()

    def test_duplicate_test_image_fails(self):
        path = self.sources[0] / '1' / self.paths['1_L'].name
        Image.new('RGB', (4, 4)).save(path)
        with self.assertRaises(ValueError):
            self.select_test()

    def test_partial_test_and_test_patient_training_are_rejected(self):
        if IS_DEEP:
            first = module.make_test_split(self.sources[0], seed=1, test_frac=.01)
            second = module.make_test_split(self.sources[0], seed=100, test_frac=.99)
            self.assertEqual(first, second)
        else:
            with self.assertRaises(ValueError):
                module.image_subset(self.sources, {'1_L'}, None, 'test')
            with self.assertRaises(ValueError):
                module.image_subset(self.sources, {'1_R'}, None, 'train')
