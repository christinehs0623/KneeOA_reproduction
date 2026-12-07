"""
test_kl_only.py
---------------
Test evaluation script for **KL-grade classification only**.  Mirrors
test_patient_aware.py but is simplified for a single KL head (no OARSI tasks).

Typical usage (called automatically from train_kl_only.py after each fold):

    python scripts/test_kl_only.py \
        --snapshots_root /path/to/snapshots \
        --snapshot       2024_01_01_12_00 \
        --dataset_root   /path/to/images \
        --test_meta_path /path/to/snapshots/2024_01_01_12_00/test_meta.pkl \
        --fold_id        0 \
        --save_dir       test_kl_inference_fold_0

Can also be run standalone over all folds by omitting --fold_id (defaults to -1).
"""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SequentialSampler
from torchvision.transforms import Compose
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import f1_score

from oarsigrading.kvs import GlobalKVS
from oarsigrading.training.dataset import OARSIGradingDataset
from oarsigrading.training.fixed_split import load_test_metadata
from oarsigrading.evaluation import metrics
from oarsigrading.training.model_zoo import backbone_name
from oarsigrading.training.model import OARSIGradingNet
from oarsigrading.training.transforms import apply_by_index
import oarsigrading.evaluation.tta as tta

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

DEBUG = sys.gettrace() is not None


if __name__ == "__main__":
    kvs = GlobalKVS()
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root',   default='')
    parser.add_argument('--meta_root',      default='')
    parser.add_argument('--tta',            type=bool, default=False)
    parser.add_argument('--bs',             type=int,  default=32)
    parser.add_argument('--n_threads',      type=int,  default=12)
    parser.add_argument('--snapshots_root', default='')
    parser.add_argument('--snapshot',       default='')
    parser.add_argument('--save_dir',       default='test_kl_inference',
                        help='Sub-folder inside the snapshot dir where results are written.')
    # ── patient-aware specific ────────────────────────────────────────────────
    parser.add_argument('--test_meta_path', default='',
                        help='Path to test_meta.pkl produced by train_kl_only.py. '
                             'If empty, falls back to the cross-dataset OAI/MOST pkl files '
                             '(same behaviour as test.py).')
    parser.add_argument('--fold_id',        type=int,  default=-1,
                        help='Evaluate only this fold (-1 = evaluate all folds, default).')
    args = parser.parse_args()

    # ── Load session backup ───────────────────────────────────────────────────
    with open(os.path.join(args.snapshots_root, args.snapshot, 'session.pkl'), 'rb') as f:
        session_backup = pickle.load(f)

    # ── Load test metadata ────────────────────────────────────────────────────
    snapshot_dir = os.path.join(args.snapshots_root, args.snapshot)
    protocol_sha256 = session_backup.get('split_protocol_sha256', (None,))[0]
    if protocol_sha256 and not args.test_meta_path:
        args.test_meta_path = os.path.join(snapshot_dir, 'test_meta.pkl')
    if args.test_meta_path:
        print(colored('====> ', 'cyan') + f'Loading test metadata from: {args.test_meta_path}')
        metadata = load_test_metadata(
            args.test_meta_path,
            os.path.join(snapshot_dir, 'cv_folds.json') if protocol_sha256 else None,
            protocol_sha256)
    else:
        # Fall back to cross-dataset behaviour (same as test.py)
        print(colored('====> ', 'yellow') +
              'No --test_meta_path provided; falling back to cross-dataset OAI/MOST metadata.')
        oai_meta  = pd.read_pickle(os.path.join(args.snapshots_root, 'oai_meta.pkl'))
        most_meta = pd.read_pickle(os.path.join(args.snapshots_root, 'most_meta.pkl'))

        most_meta = most_meta[(most_meta.XRKL >= 0) & (most_meta.XRKL <= 4)]
        oai_meta  = oai_meta[(oai_meta.XRKL  >= 0) & (oai_meta.XRKL  <= 4)]

        if session_backup["args"][0].train_set == 'oai':
            metadata = most_meta
        else:
            metadata = oai_meta

        metadata.fname = metadata.fname.apply(
            lambda x: x.replace(
                '/media/lext/FAST/OARSI_grading_project/Data/datasets/',
                args.dataset_root
            )
        )

    # ── Model architecture info ───────────────────────────────────────────────
    layers, dw, se = (
        session_backup['args'][0].backbone_depth,
        session_backup['args'][0].dw,
        session_backup['args'][0].se,
    )
    bb_name = backbone_name(layers, se, dw)
    print(colored('====> ', 'blue') + f'[{args.snapshot}] {bb_name} (KL-only)')

    # ── Determine which folds to evaluate ────────────────────────────────────
    all_fold_ids = list(range(session_backup['args'][0].n_folds))
    folds_to_run = [args.fold_id] if args.fold_id != -1 else all_fold_ids

    fold_results = {}

    for fold_id in folds_to_run:

        predicts_kl = []
        gt_kl       = []
        ids     = []
        visits  = []
        sides   = []

        print(colored('====> ', 'red') + f'Loading fold [{fold_id}]')
        snapshot_name = glob.glob(
            os.path.join(args.snapshots_root, args.snapshot, f'fold_{fold_id}*.pth')
        )
        if len(snapshot_name) == 0:
            print(colored('====> ', 'yellow') + f'No checkpoint found for fold {fold_id}, skipping.')
            continue
        snapshot_name = snapshot_name[0]

        # ── Build KL-only model ───────────────────────────────────────────────
        net = OARSIGradingNet(
            bb_depth=layers,
            dropout=session_backup['args'][0].dropout_rate,
            cls_bnorm=session_backup['args'][0].use_bnorm,
            se=se, dw=dw,
            use_gwap=getattr(session_backup['args'][0], 'use_gwap', False),
            use_gwap_hidden=getattr(session_backup['args'][0], 'use_gwap_hidden', False),
            no_kl=False,
            kl_only=True,
        )

        net.load_state_dict(torch.load(snapshot_name)['net'])

        # if torch.cuda.device_count() > 1:
        #     net = torch.nn.DataParallel(net).to('cuda')
        net.eval()
        net = net.to('cuda')

        # ── Transforms / DataLoader ───────────────────────────────────────────
        if args.tta:
            print(colored('====> ', 'green') + '5-crop TTA will be used')
            tta_cropper = partial(
                apply_by_index,
                transform=partial(tta.five_crop, size=session_backup['args'][0].crop_size),
                idx=0,
            )
            test_trf = Compose([session_backup['val_trf'][0], tta_cropper])
        else:
            test_trf = session_backup['val_trf'][0]

        test_dataset = OARSIGradingDataset(metadata, test_trf)
        val_loader   = DataLoader(
            test_dataset,
            batch_size=args.bs,
            num_workers=args.n_threads,
            sampler=SequentialSampler(test_dataset),
        )

        # ── Inference ─────────────────────────────────────────────────────────
        with torch.no_grad():
            for batch in tqdm(val_loader, total=len(val_loader),
                              desc=f'Predicting fold {fold_id} (KL-only):'):
                inputs = batch['img']
                if inputs.device != torch.device('cuda'):
                    inputs = inputs.to('cuda').squeeze()

                # Model outputs a list of 1 tensor: [tensor(B, 5)]
                if len(inputs.size()) == 5:
                    bs, n_crops, c, h, w = inputs.size()
                    outputs = net(inputs.view(-1, c, h, w))
                    kl_logits = F.softmax(outputs[0], 1).view(bs, n_crops, -1).mean(1)
                else:
                    outputs = net(inputs)
                    kl_logits = outputs[0]

                kl_probs = F.softmax(kl_logits, dim=1).to('cpu').numpy()
                predicts_kl.append(kl_probs)

                # Ground truth — target shape is [B, 1, 1] from pack_tensors(kl_only=True)
                target = batch['target'].to('cpu').numpy().squeeze(1)  # [B, 1]
                gt_kl.append(target)
                ids.extend(batch['ID'])
                visits.extend(batch['VISIT'])
                sides.extend(batch['SIDE'])

        gt_kl       = np.vstack(gt_kl)         # [N, 1]
        predicts_kl = np.vstack(predicts_kl)    # [N, 5]

        # ── Per-fold metrics (KL only) ────────────────────────────────────────
        kl_preds = predicts_kl.argmax(1).reshape(-1, 1)   # [N, 1]

        print(colored('====> ', 'magenta') + f'Metrics for fold [{fold_id}] (KL-only):')
        fold_metrics = metrics.compute_metrics(gt_kl, kl_preds, kl_only=True)

        # ── Add F1 macro (not computed by compute_metrics) ────────────────────
        f1_macro_kl = f1_score(gt_kl[:, 0].astype(int), kl_preds[:, 0].astype(int),
                               average='macro')
        fold_metrics['f1_macro_kl'] = float(f1_macro_kl)
        print(colored('==> ', 'red') + f'f1_macro_kl : {f1_macro_kl:.4f}')

        kappa_kl = fold_metrics.get('kappa_kl', float('-inf'))
        fold_results[fold_id] = {
            'metrics':     fold_metrics,
            'gt':          gt_kl,
            'kl_preds':    kl_preds,
            'predicts_kl': predicts_kl,
            'ids':         list(ids),
            'visits':      list(visits),
            'sides':       list(sides),
            'kappa_kl':    kappa_kl,
            'f1_macro_kl': f1_macro_kl,
        }
        print(colored('====> ', 'cyan') +
              f'Fold [{fold_id}] KL quadratic kappa: {kappa_kl:.4f}')

    if len(fold_results) == 0:
        raise RuntimeError(f'No folds were evaluated for snapshot {args.snapshot}')

    # ── Best fold (trivially the only fold when --fold_id is set) ─────────────
    best_fold = max(fold_results.keys(), key=lambda f: fold_results[f]['kappa_kl'])
    print(colored('====> ', 'yellow') +
          f'Best fold: [{best_fold}] '
          f'(kappa_kl = {fold_results[best_fold]["kappa_kl"]:.4f})')

    best = fold_results[best_fold]

    # ── Save results inside the snapshot folder ───────────────────────────────
    save_fld = os.path.join(args.snapshots_root, args.snapshot, args.save_dir)
    os.makedirs(save_fld, exist_ok=True)

    np.savez_compressed(
        os.path.join(save_fld, f'results_{"TTA" if args.tta else "plain"}.npz'),
        ids=best['ids'],
        sides=best['sides'],
        visits=best['visits'],
        gt=best['gt'],
        predicts_kl=best['predicts_kl'],
        best_fold=best_fold,
    )

    metrics_dict = dict(best['metrics'])
    model_info = {
        'backbone':          bb_name,
        'gwap':              getattr(session_backup['args'][0], 'use_gwap',           False),
        'gwap_hidden':       getattr(session_backup['args'][0], 'use_gwap_hidden',    False),
        'weighted_sampling': getattr(session_backup['args'][0], 'weighted_sampling',  False),
        'kl_only':           True,
    }
    metrics_dict['model']               = model_info
    metrics_dict['best_fold']           = int(best_fold)
    metrics_dict['kappa_kl']            = best['kappa_kl']
    metrics_dict['f1_macro_kl']         = best['f1_macro_kl']
    metrics_dict['per_fold_kappa_kl']   = {int(f): fold_results[f]['kappa_kl'] for f in fold_results}
    metrics_dict['per_fold_f1_macro_kl'] = {int(f): fold_results[f]['f1_macro_kl'] for f in fold_results}

    with open(os.path.join(save_fld, f'metrics_{"TTA" if args.tta else "plain"}.json'), 'w') as f:
        json.dump(metrics_dict, f)

    # ── Confusion matrix (KL only) ────────────────────────────────────────────
    gt_best = best['gt']          # [N, 1]
    kl_pred = best['kl_preds']    # [N, 1]
    save_path = os.path.join(save_fld, 'confusion_kl.png')
    metrics.plot_confusion(gt_best[:, 0], kl_pred[:, 0], save_path, name='kl')
    print(colored('====> ', 'green') + f'Saved KL confusion matrix: {save_path}')