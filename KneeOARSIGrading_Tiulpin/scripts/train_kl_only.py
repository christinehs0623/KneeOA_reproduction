"""
train_kl_only.py
----------------
Patient-aware training script for **KL-grade classification only** (no OARSI
multi-task heads).  Mirrors train_patient_aware.py but forces --kl_only=True
so the model has a single classification head with 5 output classes (KL 0–4).

Usage example:
    python scripts/train_kl_only.py \
        --dataset_root /path/to/images \
        --meta_root    /path/to/meta \
        --train_set    oai \
        --backbone_depth 50 \
        --pretrained True \
        --n_epochs 20 \
        --bs 32
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import json
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, balanced_accuracy_score, cohen_kappa_score)

import cv2
import os
import sys
import subprocess
import numpy as np
import pandas as pd
import torch
from termcolor import colored
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from oarsigrading.kvs import GlobalKVS
from oarsigrading.training import session
from oarsigrading.training import utils
from oarsigrading.evaluation import metrics
import torch.backends.cudnn as cudnn
cudnn.benchmark = False
cudnn.deterministic = True

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)
DEBUG = sys.gettrace() is not None

SIDE_MAP = {1: 'R', 2: 'L'}   # SIDE column → L/R suffix in filename


def build_filename(row):
    """Maps a label row to its image filename stem, e.g. '9158313_00_R'."""
    side_str = SIDE_MAP.get(int(row['SIDE']), None)
    if side_str is None:
        raise ValueError(f"Unknown SIDE value: {row['SIDE']} for ID {row['ID']}")
    return f"{row['ID']}_00_{side_str}"


def patient_aware_split(meta, test_size=0.20, n_folds=5, seed=42):
    """
    Splits at the PATIENT level (ID column), so both knees of a patient
    always land in the same set / fold.

    Returns: trainval_meta, test_meta, cv_splits (dict fold_id -> (train_idx, val_idx))
    """
    meta = meta.copy()

    # Add filename stem so downstream loaders can find the image
    meta['filename'] = meta.apply(build_filename, axis=1)

    # Patient groups — both L and R rows share the same ID
    unique_patients = meta['ID'].unique()
    n_patients = len(unique_patients)
    n_images   = len(meta)
    print(colored('====> ', 'cyan') +
          f'Unique patients: {n_patients} | Total images: {n_images}')

    # ── 1. Patient-level trainval / test split ───────────────────────────────
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_pat_idx, test_pat_idx = next(
        gss.split(unique_patients, groups=unique_patients)
    )
    trainval_patients = set(unique_patients[trainval_pat_idx])
    test_patients     = set(unique_patients[test_pat_idx])

    trainval_meta = meta[meta['ID'].isin(trainval_patients)].reset_index(drop=True)
    test_meta     = meta[meta['ID'].isin(test_patients)].reset_index(drop=True)

    # ── Sanity checks ────────────────────────────────────────────────────────
    assert trainval_patients.isdisjoint(test_patients), \
        "DATA LEAK: same patient in trainval AND test!"

    n_tv   = len(trainval_meta)
    n_test = len(test_meta)
    n_val_approx   = int(n_tv * (1 / n_folds))
    n_train_approx = n_tv - n_val_approx

    print(colored('====> ', 'cyan') + f'Total images  : {n_images}')
    print(colored('====> ', 'cyan') +
          f'Train (approx): {n_train_approx:5d} images ({100*n_train_approx/n_images:.2f}%)')
    print(colored('====> ', 'cyan') +
          f'Val   (approx): {n_val_approx:5d} images ({100*n_val_approx/n_images:.2f}%)')
    print(colored('====> ', 'cyan') +
          f'Test          : {n_test:5d} images ({100*n_test/n_images:.2f}%)')

    # ── 2. Patient-level GroupKFold on trainval ──────────────────────────────
    groups    = trainval_meta['ID'].values
    gkf       = GroupKFold(n_splits=n_folds)
    cv_splits = {}

    for fold_id, (train_idx, val_idx) in enumerate(
        gkf.split(trainval_meta, groups=groups)
    ):
        train_pats = set(trainval_meta['ID'].iloc[train_idx])
        val_pats   = set(trainval_meta['ID'].iloc[val_idx])

        assert train_pats.isdisjoint(val_pats), \
            f"DATA LEAK fold {fold_id}: same patient in train AND val!"
        assert train_pats.isdisjoint(test_patients), \
            f"DATA LEAK fold {fold_id}: same patient in train AND test!"
        assert val_pats.isdisjoint(test_patients), \
            f"DATA LEAK fold {fold_id}: same patient in val AND test!"

        cv_splits[fold_id] = (train_idx, val_idx)
        print(colored('====> ', 'yellow') +
              f'Fold {fold_id} — '
              f'train: {len(train_idx):5d} imgs ({len(train_pats)} patients) | '
              f'val: {len(val_idx):5d} imgs ({len(val_pats)} patients)')

    return trainval_meta, test_meta, cv_splits


if __name__ == "__main__":
    kvs = GlobalKVS()
    session.init_session()

    # ── Force KL-only mode ────────────────────────────────────────────────────
    kvs['args'].kl_only = True
    kvs['args'].no_kl = False        # mutually exclusive
    print(colored('====> ', 'green') + 'KL-only classification mode enabled')

    session.init_metadata()

    # OAI metadata already contains Joint's fixed test set and shared folds.
    # Preserve the original patient holdout behavior for MOST training.
    if kvs['args'].train_set != 'oai':
        full_meta = kvs[f'{kvs["args"].train_set}_meta']
        trainval_meta, test_meta, cv_splits = patient_aware_split(
            full_meta, test_size=0.20, n_folds=kvs['args'].n_folds, seed=42)
        kvs.update(f'{kvs["args"].train_set}_meta', trainval_meta)
        kvs.update('test_meta', test_meta)
        kvs.update('cv_split_all_folds', list(cv_splits.values()))

    test_meta_path = os.path.join(kvs['args'].snapshots, kvs['snapshot_name'], 'test_meta.pkl')
    kvs['test_meta'].to_pickle(test_meta_path)
    print(colored('====> ', 'cyan') + f'Saved held-out test metadata to: {test_meta_path}')
    writers = session.init_folds()
    session.init_data_processing()

    for fold_id in kvs['cv_split_train']:
        if kvs['args'].fold != -1 and fold_id != kvs['args'].fold:
            continue

        kvs.update('cur_fold', fold_id)
        kvs.update('prev_model', None)
        print(colored('====> ', 'blue') + f'Training fold {fold_id} (KL-only)....')

        train_index, val_index = kvs['cv_split_train'][fold_id]
        train_loader, val_loader = session.init_loaders(
            kvs[f'{kvs["args"].train_set}_meta'].iloc[train_index],
            kvs[f'{kvs["args"].train_set}_meta'].iloc[val_index]
        )
        net, criterion = utils.init_model()

        if kvs['args'].pretrained:
            net.train(False)
            utils.net_core(net).classifier.train(True)
            optimizer = utils.init_optimizer(utils.layer_params(net, 'classifier'))
        else:
            print(colored('====> ', 'red') + 'The model will be trained from scratch!')
            net.train(True)
            optimizer = utils.init_optimizer(net.parameters())

        scheduler = utils.init_scheduler(optimizer, 0)

        for epoch in range(kvs['args'].n_epochs):
            scheduler.step()
            kvs.update('cur_epoch', epoch)

            if kvs['args'].pretrained:
                if epoch == kvs['args'].unfreeze_epoch:
                    print(colored('====> ', 'red') + 'Unfreezing the layers!')
                    net.train(True)
                    optimizer.add_param_group({'params': utils.layer_params(net, 'encoder')})
                    scheduler = utils.init_scheduler(optimizer, epoch)

            print(colored('====> ', 'green') + 'Snapshot::', kvs['snapshot_name'])
            print(colored('====> ', 'red') + 'LR:', scheduler.get_lr())

            train_loss = utils.epoch_pass(net, train_loader, criterion, optimizer, writers[fold_id])
            val_out    = utils.epoch_pass(net, val_loader, criterion, None, None)
            val_loss, val_ids, gt, preds = val_out
            metrics.log_metrics(writers[fold_id], train_loss, val_loss, gt, preds)
            session.save_checkpoint(net, optimizer)

        # ── Test evaluation after fold training (via test_kl_only.py) ────────
        print(colored('====> ', 'magenta') +
              f'Running test_kl_only.py for fold {fold_id}...')
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), 'test_kl_only.py'),
                '--snapshots_root', kvs['args'].snapshots,
                '--snapshot',       kvs['snapshot_name'],
                '--dataset_root',   kvs['args'].dataset_root,
                '--test_meta_path', test_meta_path,
                '--fold_id',        str(fold_id),
                '--save_dir',       f'test_kl_inference_fold_{fold_id}',
                '--bs',             str(kvs['args'].bs),
                '--n_threads',      str(kvs['args'].n_threads),
            ],
            check=True,
        )
        # ─────────────────────────────────────────────────────────────────────

    # ── Aggregate metrics across all 5 folds ──────────────────────────────────
    snapshot_dir = os.path.join(kvs['args'].snapshots, kvs['snapshot_name'])
    all_folds = list(kvs['cv_split_train'].keys())

    per_fold = {}
    raw_cms = []          # raw (non-normalized) confusion matrices

    for fold_id in all_folds:
        npz_path = os.path.join(snapshot_dir, f'test_kl_inference_fold_{fold_id}',
                                'results_plain.npz')

        if not os.path.isfile(npz_path):
            print(colored('====> ', 'yellow') +
                  f'Fold {fold_id} results not found at {npz_path}, skipping.')
            continue

        data = np.load(npz_path, allow_pickle=True)
        gt = data['gt']                    # [N, 1]
        predicts_kl = data['predicts_kl']  # [N, 5] softmax probabilities
        gt_flat = gt[:, 0].astype(int)
        pred_flat = predicts_kl.argmax(1).astype(int)

        acc   = balanced_accuracy_score(gt_flat, pred_flat)
        f1    = f1_score(gt_flat, pred_flat, average='macro')
        kappa = cohen_kappa_score(gt_flat, pred_flat, weights='quadratic')

        per_fold[fold_id] = {'acc': acc, 'f1_macro': f1, 'kappa': kappa}
        print(colored('====> ', 'cyan') +
              f'Fold {fold_id} — Acc: {acc:.4f} | F1(macro): {f1:.4f} | Kappa: {kappa:.4f}')

        # Raw (non-normalized) confusion matrix
        raw_cms.append(confusion_matrix(gt_flat, pred_flat, labels=list(range(5))))

    if len(per_fold) == 0:
        raise RuntimeError('No fold results found for aggregation.')

    # Compute mean ± std
    accs   = np.array([v['acc']   for v in per_fold.values()])
    f1s    = np.array([v['f1_macro'] for v in per_fold.values()])
    kappas = np.array([v['kappa'] for v in per_fold.values()])

    acc_mean,   acc_std   = accs.mean(),   accs.std(ddof=1)
    f1_mean,    f1_std    = f1s.mean(),    f1s.std(ddof=1)
    kappa_mean, kappa_std = kappas.mean(), kappas.std(ddof=1)

    print(colored('=' * 70, 'green'))
    print(colored('====> AGGREGATED 5-FOLD TEST RESULTS (KL-only)', 'green'))
    print(colored('=' * 70, 'green'))
    print(f'Balanced Accuracy : {acc_mean:.4f} ± {acc_std:.4f}')
    print(f'F1 (macro)        : {f1_mean:.4f} ± {f1_std:.4f}')
    print(f'Kappa (quadratic) : {kappa_mean:.4f} ± {kappa_std:.4f}')
    print(colored('=' * 70, 'green'))

    # Aggregate confusion matrix: sum raw counts, then normalize
    if raw_cms:
        summed_cm = np.sum(np.stack(raw_cms), axis=0).astype(np.float64)
        # Row-wise normalization
        row_sums = summed_cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid division by zero
        norm_cm = summed_cm / row_sums

        # Save aggregated confusion matrix
        matplotlib.rcParams.update({'font.size': 16})
        plt.figure(figsize=(8, 8))
        disp = ConfusionMatrixDisplay(norm_cm, display_labels=range(5))
        disp.plot(cmap=plt.cm.Blues, values_format='.2f')
        plt.title('KL (Aggregated)')
        plt.tight_layout()
        save_cm_path = os.path.join(snapshot_dir, 'confusion_kl_aggregated.png')
        os.makedirs(os.path.dirname(save_cm_path), exist_ok=True)
        plt.savefig(save_cm_path, bbox_inches='tight')
        plt.close()
        print(colored('====> ', 'cyan') +
              f'Aggregated confusion matrix saved to: {save_cm_path}')

    # ── Save aggregated metrics JSON ────────────────────────────────────────
    agg_metrics = {
        'fold_results': {int(f): v for f, v in per_fold.items()},
        'mean_balanced_accuracy': float(acc_mean),
        'std_balanced_accuracy':  float(acc_std),
        'mean_f1_macro':          float(f1_mean),
        'std_f1_macro':           float(f1_std),
        'mean_kappa_quadratic':   float(kappa_mean),
        'std_kappa_quadratic':    float(kappa_std),
    }
    agg_json_path = os.path.join(snapshot_dir, 'aggregated_metrics_kl.json')
    with open(agg_json_path, 'w') as f:
        json.dump(agg_metrics, f, indent=2)
    print(colored('====> ', 'cyan') +
          f'Aggregated metrics saved to: {agg_json_path}')
