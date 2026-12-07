"""
Dataset tools


(c) Aleksei Tiulpin, University of Oulu, 2017
"""

import torch.utils.data as data
import torch
import numpy as np
from PIL import Image
import os


def get_pair(I):
    """
    Generates pair of images 128x128 from the knee joint.
    ps shows how big area should be mapped into that region.
    """
    s = I.size[0]
    pad = int(np.floor(s/3))
    ps = 128

    l = I.crop([0, pad, ps, pad+ps])
    m = I.crop([s-ps, pad, s, pad+ps])
    m = m.transpose(Image.FLIP_LEFT_RIGHT)
    
    return l, m


def make_test_split(data_root, seed=42, test_frac=0.2):
    """Compatibility entry point; test membership comes from linked splits.json."""
    from ouludeepknee.splits import make_test_split as shared_test_split
    return shared_test_split(data_root, seed=seed, test_frac=test_frac)


def make_fold_split(pool_items, seed=42, fold=0, n_folds=5, protocol=None):
    """Use Joint's patient-grouped folds with the recorded local exclusion."""
    from ouludeepknee.cv_protocol import make_fold_split as shared_fold_split
    return shared_fold_split(pool_items, seed=seed, fold=fold,
                             n_folds=n_folds, protocol=protocol)


class KneeGradingDataset(data.Dataset):
    """
    Dataset class.

    Parameters
    ----------
    items : list of (filepath, label) tuples
        Each element is an absolute path to an image file and its KL-grade label.
    transform : callable
        Transform applied to each 128x128 patch (e.g. ToTensor + Normalize).
    augment : callable or None
        Optional augmentation applied to the full image before cropping.
    """
    def __init__(self, items, transform, augment=None):
        self.items = items
        self.transform = transform
        self.augment = augment

    def __getitem__(self, index):
        fpath, target = self.items[index]

        img = Image.open(fpath).convert("L")   # optional but ensures grayscale

        l, m = get_pair(img)   # split BEFORE augmentation, while img is still PIL

        if self.augment is not None:
            l = self.augment(l)
            m = self.augment(m)

        l = self.transform(l)
        m = self.transform(m)

        return l, m, target, fpath

    def __len__(self):
        return len(self.items)


class LimitedRandomSampler(data.sampler.Sampler):
    """
    Allows to use limited number of batches in the training
    """
    def __init__(self, data_source, nb, bs):
        self.data_source = data_source
        self.n_batches = nb
        self.bs = bs

    def __iter__(self):
        return iter(torch.randperm(len(self.data_source)).long()[:self.n_batches*self.bs])

    def __len__(self):
        return self.n_batches*self.bs
