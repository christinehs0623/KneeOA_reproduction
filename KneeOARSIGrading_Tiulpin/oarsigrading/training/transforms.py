import copy
from functools import partial
import numpy as np
import solt.core as slc
import solt.transforms as slt
from torchvision import transforms
import torch
import random
from PIL import Image, ImageEnhance
from oarsigrading.kvs import GlobalKVS
import cv2
import solt.data as sld


def wrap2solt(inp_data):
    img, entry = inp_data
    if entry.SIDE == 1:  # Left
        img = cv2.flip(img, 1)

    data_c_content = (img, entry.XRKL, entry.XROSTL, entry.XROSFL, entry.XRJSL, entry.XROSTM, entry.XROSFM, entry.XRJSM)

    dc = sld.DataContainer(data_c_content, 'ILLLLLLL')

    return dc


def unpack_solt_data(dc: sld.DataContainer):
    return dc.data


def apply_by_index(items, transform, idx=0):
    """Applies callable to certain objects in iterable using given indices.
    Parameters
    ----------
    items: tuple or list
    transform: callable
    idx: int or tuple or or list None
    Returns
    -------
    result: tuple
    """
    if idx is None:
        return items
    if not isinstance(items, (tuple, list)):
        raise TypeError
    if not isinstance(idx, (int, tuple, list)):
        raise TypeError

    if isinstance(idx, int):
        idx = [idx, ]

    idx = set(idx)
    res = []
    for i, item in enumerate(items):
        if i in idx:
            res.append(transform(item))
        else:
            res.append(copy.deepcopy(item))

    return res


def normalize_channel_wise(tensor, mean, std):
    if len(tensor.size()) != 3:
        raise ValueError

    for channel in range(tensor.size(0)):
        tensor[channel, :, :] -= mean[channel]
        tensor[channel, :, :] /= std[channel]

    return tensor


def pack_tensors(res, no_kl=False, kl_only=False):
    img_res, kl, ostl, osfl, jsl, ostm, osfm, jsm = res
    to_tensor = transforms.ToTensor()

    h, w = img_res.shape[0], img_res.shape[1]
    img = img_res[(h // 2 - 300):(h // 2 + 300), (w // 2 - 300):(w // 2 + 300)]
    h, w = img.shape[0], img.shape[1]
    img_lat, img_med = img[h // 3:2 * h // 3, :w // 2], img[h // 3:2 * h // 3, w // 2:]
    img_lat = to_tensor(cv2.flip(img_lat, 1))
    img_med = to_tensor(img_med)

    img_res = to_tensor(img_res)

    if kl_only:
        grades = torch.LongTensor(np.round([kl]).astype(int)).unsqueeze(0)
    elif no_kl:
        grades = torch.LongTensor(np.round([ostl, osfl, jsl, ostm, osfm, jsm]).astype(int)).unsqueeze(0)
    else:
        grades = torch.LongTensor(np.round([kl, ostl, osfl, jsl, ostm, osfm, jsm]).astype(int)).unsqueeze(0)

    return img_res, img_med, img_lat, grades





def apply_pil_transform(inp_data, transform):
    """Applies a PIL-based transform to the image half of (img, entry), leaves entry untouched."""
    img, entry = inp_data
    pil_img = Image.fromarray(img)
    pil_img = transform(pil_img)
    img = np.array(pil_img)
    return img, entry

def init_transforms(mean_vector, std_vector):
    kvs = GlobalKVS()

    if mean_vector is not None:
        mean_vector = torch.from_numpy(mean_vector).float()
        std_vector = torch.from_numpy(std_vector).float()
        norm_trf = partial(normalize_channel_wise, mean=mean_vector, std=std_vector)
        norm_trf = partial(apply_by_index, transform=norm_trf, idx=[0, 1, 2])
    else:
        norm_trf = None

    if kvs['args'].siamese:
        resize_train = slc.Stream()
        crop_train = slt.CropTransform(crop_size=(kvs['args'].imsize, kvs['args'].imsize), crop_mode='c')
    else:
        resize_train = slt.ResizeTransform((kvs['args'].inp_size, kvs['args'].inp_size))
        crop_train = slt.CropTransform(crop_size=(kvs['args'].crop_size, kvs['args'].crop_size), crop_mode='r')
    print("Data augmentation being applied HEREEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE")
    train_trf = [
    partial(apply_pil_transform, transform=CorrectBrightness(0.7, 1.3)),
    partial(apply_pil_transform, transform=CorrectContrast(0.7, 1.3)),
    partial(apply_pil_transform, transform=CorrectGamma(0.5, 2.5, res=8)),
    wrap2solt,
    slc.Stream([
        slt.PadTransform(pad_to=(kvs['args'].imsize, kvs['args'].imsize)),
        slt.CropTransform(crop_size=(kvs['args'].imsize, kvs['args'].imsize), crop_mode='c'),
        resize_train,
        crop_train,
    ]),
    unpack_solt_data,
    partial(pack_tensors, no_kl=kvs['args'].no_kl,
            kl_only=getattr(kvs['args'], 'kl_only', False)),
]

    if not kvs['args'].siamese:
        resize_val = slc.Stream([
            slt.ResizeTransform((kvs['args'].inp_size, kvs['args'].inp_size)),
            slt.CropTransform(crop_size=(kvs['args'].crop_size, kvs['args'].crop_size), crop_mode='c'),
        ])
    else:
        resize_val = slc.Stream()

    val_trf = [
        wrap2solt,
        slc.Stream([
            slt.PadTransform(pad_to=(kvs['args'].imsize, kvs['args'].imsize)),
            slt.CropTransform(crop_size=(kvs['args'].imsize, kvs['args'].imsize), crop_mode='c'),
            resize_val,
        ]),
        unpack_solt_data,
        partial(pack_tensors, no_kl=kvs['args'].no_kl,
                kl_only=getattr(kvs['args'], 'kl_only', False)),
    ]

    if norm_trf is not None:
        train_trf.append(norm_trf)
        val_trf.append(norm_trf)

    train_trf = transforms.Compose(train_trf)
    val_trf = transforms.Compose(val_trf)

    return train_trf, val_trf


def verify_train_augmentation(train_trf, train_meta, n_samples=3, n_repeats=4):
    """
    Sanity-check that the train pipeline is actually mutating pixel values.

    Augmentation doesn't change the *number* of images, only their content.
    This helper:
      1. Prints the dataset size (number of images entering training).
      2. Picks ``n_samples`` images and applies ``train_trf`` ``n_repeats`` times.
      3. Compares statistics (mean / std / sum of the resulting tensors) across
         repeats.  If augmentation is a no-op, every repeat will be identical.
         If it is real, the stats will jitter between calls.
    """
    from termcolor import colored
    from oarsigrading.dataset.utils import read_gs

    n_images_before = len(train_meta)              # what goes INTO the loader
    n_images_after  = n_images_before              # loader returns 1 sample / image
    print(colored('====> ', 'magenta') +
          f'Images before data augmentation: {n_images_before}')
    print(colored('====> ', 'magenta') +
          f'Images after  data augmentation: {n_images_after}  '
          f'(augmentation is per-pixel, not per-image; count is unchanged)')

    if n_images_before == 0:
        print(colored('====> ', 'red') + 'Empty training set — skipping sanity check.')
        return

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(n_images_before,
                            size=min(n_samples, n_images_before),
                            replace=False)

    print(colored('====> ', 'magenta') +
          f'Running train_trf {n_repeats} times on {len(sample_idx)} '
          f'random sample(s) to check that augmentation is not a no-op...')

    any_change = False
    for s_i, idx in enumerate(sample_idx):
        entry = train_meta.iloc[int(idx)]
        raw_img = read_gs(entry.fname)
        raw_mean = float(np.asarray(raw_img, dtype=np.float32).mean())

        outs = []
        for r in range(n_repeats):
            img_res, img_med, img_lat, _ = train_trf((raw_img.copy(), entry))
            outs.append((img_res, img_med, img_lat))

        # Stats of the first repeat
        m0 = float(outs[0][0].mean())
        s0 = float(outs[0][0].std())
        sum0 = float(outs[0][0].sum())

        diffs_from_first = []
        for img_res, _, _ in outs[1:]:
            diffs_from_first.append(float((img_res - outs[0][0]).abs().sum()))

        max_diff = max(diffs_from_first) if diffs_from_first else 0.0
        changed = max_diff > 1e-3
        any_change = any_change or changed

        print(colored('    ', 'magenta') +
              f'sample[{s_i}] id={entry.ID} side={entry.SIDE} | '
              f'raw_mean={raw_mean:.2f}  |  '
              f'aug_mean={m0:.4f}  aug_std={s0:.4f}  aug_sum={sum0:.2f}  |  '
              f'max |Δ| vs 1st repeat across {n_repeats} runs = {max_diff:.4f}'
              + ('  (CHANGED ✓)' if changed else '  (IDENTICAL ✗ NO-OP!)'))

    if any_change:
        print(colored('====> ', 'green') +
              'Data augmentation is ACTIVE — train_trf produces different outputs each call.')
    else:
        print(colored('====> ', 'red') +
              'Data augmentation appears to be a NO-OP — train_trf output is identical across calls!')



"""
Data augmentations

(c) Aleksei Tiulpin, University of Oulu, 2017
"""

class CorrectGamma(object):
    """
    Does random gamma correction

    """
    def __init__(self, g_min, g_max, res=8):
        self.g_min = g_min
        self.g_max = g_max
        self.res = res

    def __call__(self, img):
        gamma = random.random()*self.g_max+self.g_min
        if self.res == 8:
            return correct_gamma8(img, gamma)
        return correct_gamma16(img, gamma)


class Jitter(object):
    """
    Makes a crop of a fixed size with random offset

    """
    def __init__(self, crop_size, j_min, j_max):
        self.crop_size = crop_size
        self.j_min = j_min
        self.j_max = j_max

    def __call__(self, img):
        x1 = random.randint(self.j_min, self.j_max)
        y1 = random.randint(self.j_min, self.j_max)
        return img.crop([x1, y1, x1+self.crop_size, y1+self.crop_size])


class Rotate(object):
    """
    Performs random rotation

    """
    def __init__(self, a_min, a_max, interp=Image.BICUBIC):
        self.a_min = a_min
        self.a_max = a_max
        self.interp = interp

    def __call__(self, img):
        angle = random.uniform(self.a_min, self.a_max)
        return img.rotate(angle,resample=self.interp)


class CorrectBrightness(object):
    """
    Performs random brightness change

    """
    def __init__(self, b_min, b_max):
        self.b_min = b_min
        self.b_max = b_max

    def __call__(self, img):
        enhancer = ImageEnhance.Brightness(img)
        factor = random.uniform(self.b_min, self.b_max)
        return enhancer.enhance(factor)


class CorrectContrast(object):
    """
    Performs random contrast change

    """
    def __init__(self, b_min, b_max):
        self.b_min = b_min
        self.b_max = b_max

    def __call__(self, img):
        enhancer = ImageEnhance.Contrast(img)
        factor = random.uniform(self.b_min, self.b_max)
        return enhancer.enhance(factor)

class ScaleToZeroOne(object):
    """Scales a tensor with values [0, MAX_VAL] to [0, 1]."""
    def __init__(self, max_val=65535.0):
        self.max_val = max_val

    def __call__(self, tensor):
        return tensor.float() / self.max_val # Ensure float division
    
def correct_gamma16(img, gamma):
    """
    Gamma correction of a 16-bit image
    """
    img = np.array(img).astype(np.float64)
    img = (img/65535.)**gamma
    img = np.uint16(img*65535)
    img = Image.fromarray(img)
    return img


def correct_gamma8(img, gamma):
    """
    Gamma correction of an 8-bit image
    """
    img = np.array(img).astype(np.float64)
    img = (img/255.)**gamma
    img = np.uint8(img*255)
    img = Image.fromarray(img)
    return img