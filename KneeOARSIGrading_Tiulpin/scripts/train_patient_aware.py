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
from termcolor import colored
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from oarsigrading.kvs import GlobalKVS
from oarsigrading.training import session
from oarsigrading.training import utils
from oarsigrading.evaluation import metrics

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
        print(colored('====> ', 'blue') + f'Training fold {fold_id}....')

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

        # ── Test evaluation after fold training (via test_patient_aware.py) ──
        print(colored('====> ', 'magenta') +
              f'Running test_patient_aware.py for fold {fold_id}...')
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), 'test_patient_aware.py'),
                '--snapshots_root', kvs['args'].snapshots,
                '--snapshot',       kvs['snapshot_name'],
                '--dataset_root',   kvs['args'].dataset_root,
                '--test_meta_path', test_meta_path,
                '--fold_id',        str(fold_id),
                '--save_dir',       f'test_inference_fold_{fold_id}',
                '--bs',             str(kvs['args'].bs),
                '--n_threads',      str(kvs['args'].n_threads),
            ],
            check=True,
        )
        # ─────────────────────────────────────────────────────────────────────

    # ── Aggregate metrics across all 5 folds (all tasks) ─────────────────────
    import pickle
    snapshot_dir = os.path.join(kvs['args'].snapshots, kvs['snapshot_name'])
    all_folds = list(kvs['cv_split_train'].keys())

    # Determine no_kl from session backup (affects task list and column alignment)
    session_backup_path = os.path.join(snapshot_dir, 'session.pkl')
    with open(session_backup_path, 'rb') as f:
        session_backup = pickle.load(f)
    no_kl = getattr(session_backup['args'][0], 'no_kl', False)

    TASK_NAMES = ['kl', 'ostl', 'osfl', 'jsl', 'ostm', 'osfm', 'jsm']
    if no_kl:
        TASK_NAMES = [t for t in TASK_NAMES if t != 'kl']

    # Accumulators per task
    task_metrics = {t: {'acc': [], 'f1_macro': [], 'kappa': []} for t in TASK_NAMES}
    task_raw_cms = {t: [] for t in TASK_NAMES}

    for fold_id in all_folds:
        npz_path = os.path.join(snapshot_dir, f'test_inference_fold_{fold_id}',
                                'results_plain.npz')

        if not os.path.isfile(npz_path):
            print(colored('====> ', 'yellow') +
                  f'Fold {fold_id} results not found at {npz_path}, skipping.')
            continue

        data = np.load(npz_path, allow_pickle=True)
        gt = data['gt']                          # [N, 7]
        predicts_kl = data['predicts_kl']        # [N, 5]
        predicts_oarsi = data['predicts_oarsi']  # [N, 6, C_per_feat]

        # Reconstruct stacked predictions (mirrors test_patient_aware.py)
        kl_preds = predicts_kl.argmax(1)              # [N]
        oarsi_preds = predicts_oarsi.argmax(2)        # [N, 6]
        stacked = np.hstack((kl_preds.reshape(-1, 1), oarsi_preds))  # [N, 7]

        if no_kl:
            stacked = stacked[:, 1:]   # drop KL column → [N, 6]

        gt_int = gt.astype(int)
        stacked_int = stacked.astype(int)

        print(colored('====> ', 'cyan') + f'Fold {fold_id} per-task metrics:')
        col = 0
        for task_idx, task_name in enumerate(TASK_NAMES):
            if no_kl and task_name == 'kl':
                continue
            y_true = gt_int[:, task_idx]
            y_pred = stacked_int[:, col]
            col += 1
            y_true, y_pred = metrics.observed_targets(y_true, y_pred)
            if not len(y_true):
                continue

            acc   = balanced_accuracy_score(y_true, y_pred)
            f1    = f1_score(y_true, y_pred, average='macro')
            kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')

            task_metrics[task_name]['acc'].append(acc)
            task_metrics[task_name]['f1_macro'].append(f1)
            task_metrics[task_name]['kappa'].append(kappa)

            print(colored('    ', 'cyan') +
                  f'{task_name:6s} — Acc: {acc:.4f} | F1(macro): {f1:.4f} | Kappa: {kappa:.4f}')

            # Raw (non-normalized) confusion matrix
            n_classes = 5 if task_name == 'kl' else 4
            task_raw_cms[task_name].append(
                confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
            )

    if len(task_metrics[TASK_NAMES[0]]['acc']) == 0:
        raise RuntimeError('No fold results found for aggregation.')

    # ── Print aggregated results ───────────────────────────────────────────
    print(colored('=' * 70, 'green'))
    print(colored('====> AGGREGATED 5-FOLD TEST RESULTS (patient-aware)', 'green'))
    print(colored('=' * 70, 'green'))

    agg_results = {}
    for task_name in TASK_NAMES:
        accs   = np.array(task_metrics[task_name]['acc'])
        f1s    = np.array(task_metrics[task_name]['f1_macro'])
        kappas = np.array(task_metrics[task_name]['kappa'])

        acc_mean,   acc_std   = accs.mean(),   accs.std(ddof=1)
        f1_mean,    f1_std    = f1s.mean(),    f1s.std(ddof=1)
        kappa_mean, kappa_std = kappas.mean(), kappas.std(ddof=1)

        agg_results[task_name] = {
            'mean_balanced_accuracy': float(acc_mean),
            'std_balanced_accuracy':  float(acc_std),
            'mean_f1_macro':          float(f1_mean),
            'std_f1_macro':           float(f1_std),
            'mean_kappa_quadratic':   float(kappa_mean),
            'std_kappa_quadratic':    float(kappa_std),
            'per_fold_acc':           [float(x) for x in accs],
            'per_fold_f1_macro':      [float(x) for x in f1s],
            'per_fold_kappa':         [float(x) for x in kappas],
        }

        print(colored(f'{task_name:6s} — Acc: {acc_mean:.4f} ± {acc_std:.4f}  |  '
                      f'F1(macro): {f1_mean:.4f} ± {f1_std:.4f}  |  '
                      f'Kappa: {kappa_mean:.4f} ± {kappa_std:.4f}', 'green'))

        # Aggregate confusion matrix: sum raw counts, then normalize
        raw_cms = task_raw_cms[task_name]
        if raw_cms:
            summed_cm = np.sum(np.stack(raw_cms), axis=0).astype(np.float64)
            row_sums = summed_cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            norm_cm = summed_cm / row_sums

            matplotlib.rcParams.update({'font.size': 16})
            plt.figure(figsize=(8, 8))
            disp = ConfusionMatrixDisplay(norm_cm)
            disp.plot(cmap=plt.cm.Greens, values_format='.2f')
            disp.ax_.set_xlabel('Predicted label', fontsize=14)
            disp.ax_.set_ylabel('True label', fontsize=14)
            plt.title(task_name.upper())
            plt.tight_layout()
            save_cm_path = os.path.join(snapshot_dir, f'confusion_{task_name}_aggregated.png')
            os.makedirs(os.path.dirname(save_cm_path), exist_ok=True)
            plt.savefig(save_cm_path, bbox_inches='tight')
            plt.close()
            print(colored('====> ', 'cyan') +
                  f'Aggregated confusion matrix ({task_name}) saved to: {save_cm_path}')

    print(colored('=' * 70, 'green'))

    # ── Save aggregated metrics JSON ────────────────────────────────────────
    agg_json_path = os.path.join(snapshot_dir, 'aggregated_metrics.json')
    with open(agg_json_path, 'w') as f:
        json.dump(agg_results, f, indent=2)
    print(colored('====> ', 'cyan') +
          f'Aggregated metrics saved to: {agg_json_path}')
