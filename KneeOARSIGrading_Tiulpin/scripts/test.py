import cv2
import sys
import pickle
import argparse
import os
import glob
import json
from functools import partial
import numpy as np

from termcolor import colored
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SequentialSampler
from torchvision.transforms import Compose
from tqdm import tqdm


from oarsigrading.kvs import GlobalKVS
from oarsigrading.training.dataset import OARSIGradingDataset
from oarsigrading.training.fixed_split import load_test_metadata
from oarsigrading.evaluation import metrics
from oarsigrading.training.model_zoo import backbone_name
from oarsigrading.training.model import OARSIGradingNet, OARSIGradingNetSiamese
import oarsigrading.evaluation.tta as tta
from oarsigrading.training.transforms import apply_by_index
import pandas as pd

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

DEBUG = sys.gettrace() is not None

TASK_NAMES = ['kl', 'ostl', 'osfl', 'jsl', 'ostm', 'osfm', 'jsm']


def _mean_kappa(metrics_dict):
    kappa_vals = [v for k, v in metrics_dict.items() if k.startswith('kappa_')]
    return float(np.mean(kappa_vals)) if len(kappa_vals) > 0 else float('-inf')


if __name__ == "__main__":
    kvs = GlobalKVS()
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', default='')
    parser.add_argument('--meta_root', default='')
    parser.add_argument('--tta', type=bool, default=False)
    parser.add_argument('--bs', type=int, default=32)
    parser.add_argument('--n_threads', type=int, default=12)
    parser.add_argument('--snapshots_root', default='')
    parser.add_argument('--snapshot', default='')
    parser.add_argument('--save_dir', default='')
    args = parser.parse_args()

    with open(os.path.join(args.snapshots_root, args.snapshot, 'session.pkl'), 'rb') as f:
        session_backup = pickle.load(f)

    snapshot_dir = os.path.join(args.snapshots_root, args.snapshot)
    protocol_sha256 = session_backup.get('split_protocol_sha256', (None,))[0]
    if protocol_sha256:
        metadata = load_test_metadata(
            os.path.join(snapshot_dir, 'test_meta.pkl'),
            os.path.join(snapshot_dir, 'cv_folds.json'), protocol_sha256)
    else:
        oai_meta = pd.read_pickle(os.path.join(args.snapshots_root, 'oai_meta.pkl'))
        most_meta = pd.read_pickle(os.path.join(args.snapshots_root, 'most_meta.pkl'))

        most_meta = most_meta[(most_meta.XRKL >= 0) & (most_meta.XRKL <= 4)]
        oai_meta = oai_meta[(oai_meta.XRKL >= 0) & (oai_meta.XRKL <= 4)]

        if session_backup["args"][0].train_set == 'oai':
            metadata = most_meta
        else:
            metadata = oai_meta
        metadata.fname = metadata.fname.apply(lambda x: x.replace('/media/lext/FAST/OARSI_grading_project/Data/datasets/',
                                                                  args.dataset_root))

    layers, dw, se = session_backup['args'][0].backbone_depth, \
        session_backup['args'][0].dw, \
        session_backup['args'][0].se

    bb_name = backbone_name(layers, se, dw)
    print(colored('====> ', 'blue') + f'[{args.snapshot}] {bb_name}')

    no_kl = getattr(session_backup['args'][0], 'no_kl', False)

    fold_results = {}

    for fold_id in range(session_backup['args'][0].n_folds):

        predicts_oarsi = list()
        predicts_kl = list()
        gt = list()
        visits = list()
        sides = list()
        ids = list()

        print(colored('====> ', 'red') + f'Loading fold [{fold_id}]')
        snapshot_name = glob.glob(os.path.join(args.snapshots_root, args.snapshot, f'fold_{fold_id}*.pth'))
        if len(snapshot_name) == 0:
            continue
        snapshot_name = snapshot_name[0]
        if getattr(session_backup['args'][0], 'siamese', False):
            net = OARSIGradingNetSiamese(backbone=session_backup['args'][0].siamese_bb,
                                         dropout=session_backup['args'][0].dropout_rate)
        else:
            net = OARSIGradingNet(bb_depth=layers, dropout=session_backup['args'][0].dropout_rate,
                                  cls_bnorm=session_backup['args'][0].use_bnorm, se=se, dw=dw,
                                  use_gwap=getattr(session_backup['args'][0], 'use_gwap', False),
                                  use_gwap_hidden=getattr(session_backup['args'][0], 'use_gwap_hidden', False),
                                  no_kl=no_kl)

        net.load_state_dict(torch.load(snapshot_name)['net'])

        if torch.cuda.device_count() > 1:
            net = torch.nn.DataParallel(net).to('cuda')
        net.eval()
        net = net.to('cuda')

        if args.tta:
            print(colored('====> ', 'green') + f'5-crop TTA will be used')
            tta_cropper = partial(apply_by_index,
                                  transform=partial(tta.five_crop, size=session_backup['args'][0].crop_size),
                                  idx=0)

            test_trf = Compose([session_backup['val_trf'][0], tta_cropper])
        else:
            test_trf = session_backup['val_trf'][0]

        test_dataset = OARSIGradingDataset(metadata, test_trf)
        val_loader = DataLoader(test_dataset, batch_size=args.bs,
                                num_workers=args.n_threads,
                                sampler=SequentialSampler(test_dataset))

        with torch.no_grad():
            for batch in tqdm(val_loader, total=len(val_loader), desc=f'Predicting fold {fold_id}:'):
                if getattr(session_backup['args'][0], 'siamese', False):
                    inp_med = batch['img_med']
                    inp_lat = batch['img_lat']
                    tmp_preds = tta.eval_batch(net, (inp_med, inp_lat),
                                               batch['target'], return_probs=True)
                else:
                    tmp_preds = tta.eval_batch(net, batch['img'],
                                               batch['target'], return_probs=True)

                if isinstance(tmp_preds, tuple):
                    kl_probs, oarsi_probs = tmp_preds
                else:
                    oarsi_probs = tmp_preds
                    kl_probs = np.zeros((oarsi_probs.shape[0], 5))

                predicts_kl.append(kl_probs)
                predicts_oarsi.append(oarsi_probs)

                gt.append(batch['target'].to('cpu').numpy().squeeze())
                ids.extend(batch['ID'])
                visits.extend(batch['VISIT'])
                sides.extend(batch['SIDE'])

        gt, predicts_kl, predicts_oarsi = np.vstack(gt).squeeze(), np.vstack(predicts_kl), np.vstack(predicts_oarsi)

        # Per-fold predictions and metrics
        kl_preds = predicts_kl.argmax(1)
        oarsi_preds = predicts_oarsi.argmax(2)
        stacked = np.hstack((kl_preds.reshape(kl_preds.shape[0], 1), oarsi_preds))
        if no_kl:
            stacked = stacked[:, 1:]

        print(colored('====> ', 'magenta') + f'Metrics for fold [{fold_id}]:')
        fold_metrics = metrics.compute_metrics(gt, stacked, no_kl=no_kl)

        fold_results[fold_id] = {
            'metrics': fold_metrics,
            'gt': gt,
            'stacked': stacked,
            'predicts_kl': predicts_kl,
            'predicts_oarsi': predicts_oarsi,
            'ids': list(ids),
            'visits': list(visits),
            'sides': list(sides),
            'mean_kappa': _mean_kappa(fold_metrics),
        }
        print(colored('====> ', 'cyan') + f'Fold [{fold_id}] mean quadratic kappa: '
                                          f'{fold_results[fold_id]["mean_kappa"]:.4f}')

    if len(fold_results) == 0:
        raise RuntimeError(f'No folds were evaluated for snapshot {args.snapshot}')

    # Pick best fold by mean quadratic kappa across the 7 (or 6) tasks
    best_fold = max(fold_results.keys(), key=lambda f: fold_results[f]['mean_kappa'])
    print(colored('====> ', 'yellow') + f'Best fold: [{best_fold}] '
                                        f'(mean kappa = {fold_results[best_fold]["mean_kappa"]:.4f})')

    best = fold_results[best_fold]

    save_fld = os.path.join(args.snapshots_root, args.snapshot, 'test_inference')
    os.makedirs(save_fld, exist_ok=True)

    np.savez_compressed(os.path.join(save_fld, f'results_{"TTA" if args.tta else "plain"}.npz'),
                        ids=best['ids'],
                        sides=best['sides'],
                        visits=best['visits'],
                        gt=best['gt'],
                        predicts_kl=best['predicts_kl'],
                        predicts_oarsi=best['predicts_oarsi'],
                        best_fold=best_fold)

    metrics_dict = dict(best['metrics'])
    model_info = dict()
    model_info['backbone'] = bb_name
    model_info['gwap'] = getattr(session_backup['args'][0], 'use_gwap', False)
    model_info['gwap_hidden'] = getattr(session_backup['args'][0], 'use_gwap_hidden', False)
    model_info['weighted_sampling'] = getattr(session_backup['args'][0], 'weighted_sampling', False)

    metrics_dict['model'] = model_info
    metrics_dict['best_fold'] = int(best_fold)
    metrics_dict['mean_kappa'] = best['mean_kappa']
    metrics_dict['per_fold_mean_kappa'] = {int(f): fold_results[f]['mean_kappa'] for f in fold_results}

    with open(os.path.join(save_fld, f'metrics_{"TTA" if args.tta else "plain"}.json'), 'w') as f:
        json.dump(metrics_dict, f)

    # Plot and save confusion matrices for each task for the best fold
    gt_best = best['gt']
    stacked_best = best['stacked']
    col = 0
    for task_idx, task_name in enumerate(TASK_NAMES):
        if no_kl and task_name == 'kl':
            continue
        save_path = os.path.join(save_fld, f'confusion_{task_name}.png')
        metrics.plot_confusion(gt_best[:, col], stacked_best[:, col], save_path, name=task_name)
        col += 1
        print(colored('====> ', 'green') + f'Saved confusion matrix for {task_name}: {save_path}')
