"""
test_most_patient_aware.py
---------------------------
Cross-dataset evaluation on MOST for **full multi-task** models trained on OAI
via train_patient_aware.py.

Evaluates all 5 OAI-trained folds on the MOST dataset and produces per-task
aggregated metrics (accuracy, F1 macro, kappa mean ± std) and summed+normalized
confusion matrices.

Usage:
    python scripts/test_most_patient_aware.py \
        --snapshots_root snapshots \
        --snapshot       2026_07_07_15_08 \
        --dataset_root    /data/net/datasets/MOST/preprocess_Knee_Radiographs_Tiulpin_png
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
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SequentialSampler
from torchvision.transforms import Compose
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, balanced_accuracy_score, cohen_kappa_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from oarsigrading.kvs import GlobalKVS
from oarsigrading.training.dataset import OARSIGradingDataset
from oarsigrading.training.model_zoo import backbone_name
from oarsigrading.training.model import OARSIGradingNet, OARSIGradingNetSiamese
from oarsigrading.training.transforms import apply_by_index
import oarsigrading.evaluation.tta as tta

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

DEBUG = sys.gettrace() is not None

TASK_NAMES = ['kl', 'ostl', 'osfl', 'jsl', 'ostm', 'osfm', 'jsm']


if __name__ == "__main__":
    kvs = GlobalKVS()
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root',   default='/data/net/datasets/MOST/preprocess_Knee_Radiographs_Tiulpin_png',
                        help='Root directory containing MOST images (subdirs 0,1,2,3,4,other).')
    parser.add_argument('--snapshots_root', default='snapshots')
    parser.add_argument('--snapshot',       default='2026_07_07_15_08',
                        help='Name of the OAI-trained snapshot folder.')
    parser.add_argument('--tta',            type=bool, default=False)
    parser.add_argument('--bs',             type=int,  default=32)
    parser.add_argument('--n_threads',      type=int,  default=0,
                        help='Number of DataLoader workers (0 = main process only).')
    args = parser.parse_args()

    # ── Load session backup ───────────────────────────────────────────────────
    with open(os.path.join(args.snapshots_root, args.snapshot, 'session.pkl'), 'rb') as f:
        session_backup = pickle.load(f)

    # ── Load MOST metadata ────────────────────────────────────────────────────
    print(colored('====> ', 'cyan') + 'Loading MOST metadata...')
    try:
        most_meta = pd.read_pickle(os.path.join(args.snapshots_root, 'most_meta.pkl'))
    except FileNotFoundError:
        raise FileNotFoundError(
            'most_meta.pkl not found in snapshots_root. '
            'Run train_patient_aware.py once with --meta_root to generate it, '
            'or place the cached file there.'
        )

    most_meta = most_meta[(most_meta.XRKL >= 0) & (most_meta.XRKL <= 4)]
    most_meta = most_meta.copy()
    most_meta.fname = most_meta.fname.apply(
        lambda x: x.replace('/media/lext/FAST/OARSI_grading_project/Data/datasets/',
                            args.dataset_root)
    )

    print(colored('====> ', 'cyan') + f'MOST images after KL filter: {len(most_meta)}')

    # ── Model architecture info ───────────────────────────────────────────────
    layers, dw, se = (
        session_backup['args'][0].backbone_depth,
        session_backup['args'][0].dw,
        session_backup['args'][0].se,
    )
    bb_name = backbone_name(layers, se, dw)
    print(colored('====> ', 'blue') + f'[{args.snapshot}] {bb_name} on MOST')

    no_kl = getattr(session_backup['args'][0], 'no_kl', False)
    active_tasks = [t for t in TASK_NAMES if not (no_kl and t == 'kl')]

    n_folds = session_backup['args'][0].n_folds
    all_fold_ids = list(range(n_folds))

    # Accumulators per task
    task_metrics = {t: {'acc': [], 'f1_macro': [], 'kappa': []} for t in active_tasks}
    task_raw_cms = {t: [] for t in active_tasks}

    for fold_id in all_fold_ids:
        predicts_oarsi = []
        predicts_kl    = []
        gt      = []
        visits  = []
        sides   = []
        ids     = []

        print(colored('====> ', 'red') + f'Loading fold [{fold_id}]')
        snapshot_name = glob.glob(
            os.path.join(args.snapshots_root, args.snapshot, f'fold_{fold_id}*.pth')
        )
        if len(snapshot_name) == 0:
            print(colored('====> ', 'yellow') +
                  f'No checkpoint found for fold {fold_id}, skipping.')
            continue
        snapshot_name = snapshot_name[0]

        # ── Build model ───────────────────────────────────────────────────────
        use_siamese = getattr(session_backup['args'][0], 'siamese', False)
        if use_siamese:
            net = OARSIGradingNetSiamese(
                backbone=session_backup['args'][0].siamese_bb,
                dropout=session_backup['args'][0].dropout_rate,
            )
        else:
            net = OARSIGradingNet(
                bb_depth=layers,
                dropout=session_backup['args'][0].dropout_rate,
                cls_bnorm=session_backup['args'][0].use_bnorm,
                se=se, dw=dw,
                use_gwap=getattr(session_backup['args'][0], 'use_gwap', False),
                use_gwap_hidden=getattr(session_backup['args'][0], 'use_gwap_hidden', False),
                no_kl=no_kl,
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

        test_dataset = OARSIGradingDataset(most_meta, test_trf)
        val_loader   = DataLoader(
            test_dataset,
            batch_size=args.bs,
            num_workers=args.n_threads,
            sampler=SequentialSampler(test_dataset),
        )

        # ── Inference (using tta.eval_batch – same as test_patient_aware.py) ──
        with torch.no_grad():
            for batch in tqdm(val_loader, total=len(val_loader),
                              desc=f'Predicting fold {fold_id} on MOST:'):
                if use_siamese:
                    inp_med = batch['img_med']
                    inp_lat = batch['img_lat']
                    tmp_preds = tta.eval_batch(
                        net, (inp_med, inp_lat), batch['target'], return_probs=True
                    )
                else:
                    tmp_preds = tta.eval_batch(
                        net, batch['img'], batch['target'], return_probs=True
                    )

                if isinstance(tmp_preds, tuple):
                    kl_probs, oarsi_probs = tmp_preds
                else:
                    oarsi_probs = tmp_preds
                    kl_probs    = np.zeros((oarsi_probs.shape[0], 5))

                predicts_kl.append(kl_probs)
                predicts_oarsi.append(oarsi_probs)

                gt.append(batch['target'].to('cpu').numpy().squeeze())
                ids.extend(batch['ID'])
                visits.extend(batch['VISIT'])
                sides.extend(batch['SIDE'])

        gt, predicts_kl, predicts_oarsi = (
            np.vstack(gt).squeeze(),
            np.vstack(predicts_kl),
            np.vstack(predicts_oarsi),
        )

        # ── Per-fold metrics ──────────────────────────────────────────────────
        kl_preds    = predicts_kl.argmax(1)
        oarsi_preds = predicts_oarsi.argmax(2)
        stacked     = np.hstack((kl_preds.reshape(-1, 1), oarsi_preds))
        if no_kl:
            stacked = stacked[:, 1:]

        gt_int = gt.astype(int)
        stacked_int = stacked.astype(int)

        print(colored('====> ', 'magenta') + f'MOST Fold {fold_id} per-task metrics:')
        col = 0
        for task_idx, task_name in enumerate(TASK_NAMES):
            if no_kl and task_name == 'kl':
                continue
            y_true = gt_int[:, task_idx]
            y_pred = stacked_int[:, col]
            col += 1

            acc   = balanced_accuracy_score(y_true, y_pred)
            f1    = f1_score(y_true, y_pred, average='macro')
            kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')

            task_metrics[task_name]['acc'].append(float(acc))
            task_metrics[task_name]['f1_macro'].append(float(f1))
            task_metrics[task_name]['kappa'].append(float(kappa))

            print(colored('    ', 'cyan') +
                  f'{task_name:6s} — Acc: {acc:.4f} | F1(macro): {f1:.4f} | Kappa: {kappa:.4f}')

            # Raw (non-normalized) confusion matrix
            n_classes = int(max(y_true.max(), y_pred.max()) + 1)
            task_raw_cms[task_name].append(
                confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
            )

    if len(task_metrics[active_tasks[0]]['acc']) == 0:
        raise RuntimeError(f'No folds were evaluated for snapshot {args.snapshot}')

    # ── Aggregation ───────────────────────────────────────────────────────────
    print(colored('=' * 70, 'green'))
    print(colored('====> AGGREGATED 5-FOLD RESULTS ON MOST (patient-aware)', 'green'))
    print(colored('=' * 70, 'green'))

    save_fld = os.path.join(args.snapshots_root, args.snapshot, 'test_most_inference')
    os.makedirs(save_fld, exist_ok=True)

    agg_results = {}
    for task_name in active_tasks:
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

        # Aggregated confusion matrix: sum raw counts, then normalize
        raw_cms = task_raw_cms[task_name]
        if raw_cms:
            summed_cm = np.sum(np.stack(raw_cms), axis=0).astype(np.float64)
            row_sums = summed_cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            norm_cm = summed_cm / row_sums

            matplotlib.rcParams.update({'font.size': 16})
            plt.figure(figsize=(8, 8))
            disp = ConfusionMatrixDisplay(norm_cm)
            disp.plot(cmap=plt.cm.Blues, values_format='.2f')
            plt.title(f'{task_name.upper()} on MOST')
            plt.tight_layout()
            cm_path = os.path.join(save_fld, f'confusion_{task_name}_aggregated.png')
            plt.savefig(cm_path, bbox_inches='tight')
            plt.close()
            print(colored('====> ', 'cyan') +
                  f'Aggregated confusion matrix ({task_name}) saved to: {cm_path}')

    print(colored('=' * 70, 'green'))

    # ── Save aggregated metrics JSON ──────────────────────────────────────────
    agg_results['n_images'] = int(len(most_meta))
    agg_json_path = os.path.join(save_fld, 'aggregated_metrics_most.json')
    with open(agg_json_path, 'w') as f:
        json.dump(agg_results, f, indent=2)
    print(colored('====> ', 'cyan') +
          f'Aggregated metrics saved to: {agg_json_path}')