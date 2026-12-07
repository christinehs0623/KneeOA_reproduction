"""
test_most_kl_only.py
--------------------
Cross-dataset evaluation on MOST for **KL-grade classification only** models
trained on OAI via train_kl_only.py.

Evaluates all 5 OAI-trained folds on the MOST dataset and produces aggregated
metrics (accuracy, F1 macro, kappa mean ± std) and a summed+normalized
confusion matrix.

Usage:
    python scripts/test_most_kl_only.py \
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

import numpy as np
from termcolor import colored
import torch
import torch.nn.functional as F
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
from oarsigrading.training.model import OARSIGradingNet
from oarsigrading.training.transforms import apply_by_index
import oarsigrading.evaluation.tta as tta

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

DEBUG = sys.gettrace() is not None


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
    parser.add_argument('--n_threads',      type=int,  default=12)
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
            'Run train_kl_only.py once with --meta_root to generate it, '
            'or place the cached file there.'
        )

    most_meta = most_meta[(most_meta.XRKL >= 0) & (most_meta.XRKL <= 4)]
    most_meta = most_meta.copy()
    most_meta.fname = most_meta.fname.apply(
        lambda x: x.replace('/media/lext/FAST/OARSI_grading_project/Data/datasets/',
                            args.dataset_root)
    )

    print(colored('====> ', 'cyan') + f'MOST images after KL filter: {len(most_meta)}')
    from PIL import Image

    # --- Quick check: size of one example image on disk ---
    example_path = most_meta.fname.iloc[0]
    example_size_kb = os.path.getsize(example_path) / 1024

    with Image.open(example_path) as img:
        width, height = img.size
        channels = len(img.getbands())

    print(colored('====> ', 'yellow') +
        f'Example image size: {example_size_kb:.2f} KB ({example_path})')
    print(colored('====> ', 'yellow') +
        f'Example image shape: {height} x {width} x {channels} ({example_path})')

    # ── Model architecture info ───────────────────────────────────────────────
    layers, dw, se = (
        session_backup['args'][0].backbone_depth,
        session_backup['args'][0].dw,
        session_backup['args'][0].se,
    )
    bb_name = backbone_name(layers, se, dw)
    print(colored('====> ', 'blue') + f'[{args.snapshot}] {bb_name} (KL-only) on MOST')

    n_folds = session_backup['args'][0].n_folds
    all_fold_ids = list(range(n_folds))

    per_fold = {}
    raw_cms = []

    for fold_id in all_fold_ids:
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
            print(colored('====> ', 'yellow') +
                  f'No checkpoint found for fold {fold_id}, skipping.')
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

        # ── Inference ─────────────────────────────────────────────────────────
        with torch.no_grad():
            for batch in tqdm(val_loader, total=len(val_loader),
                              desc=f'Predicting fold {fold_id} on MOST (KL-only):'):
                inputs = batch['img']
                if inputs.device != torch.device('cuda'):
                    inputs = inputs.to('cuda').squeeze()

                if len(inputs.size()) == 5:
                    bs, n_crops, c, h, w = inputs.size()
                    outputs = net(inputs.view(-1, c, h, w))
                    kl_logits = F.softmax(outputs[0], 1).view(bs, n_crops, -1).mean(1)
                else:
                    outputs = net(inputs)
                    kl_logits = outputs[0]

                kl_probs = F.softmax(kl_logits, dim=1).to('cpu').numpy()
                predicts_kl.append(kl_probs)

                target = batch['target'].to('cpu').numpy().squeeze(1)  # [B, 1]
                gt_kl.append(target)
                ids.extend(batch['ID'])
                visits.extend(batch['VISIT'])
                sides.extend(batch['SIDE'])

        gt_kl       = np.vstack(gt_kl)         # [N, 1]
        predicts_kl = np.vstack(predicts_kl)    # [N, 5]

        gt_flat = gt_kl[:, 0].astype(int)
        pred_flat = predicts_kl.argmax(1).astype(int)

        # ── Per-fold metrics ──────────────────────────────────────────────────
        acc   = balanced_accuracy_score(gt_flat, pred_flat)
        f1    = f1_score(gt_flat, pred_flat, average='macro')
        kappa = cohen_kappa_score(gt_flat, pred_flat, weights='quadratic')

        per_fold[fold_id] = {'acc': float(acc), 'f1_macro': float(f1), 'kappa': float(kappa)}
        print(colored('====> ', 'magenta') +
              f'MOST Fold {fold_id} — Acc: {acc:.4f} | F1(macro): {f1:.4f} | Kappa: {kappa:.4f}')

        # Raw (non-normalized) confusion matrix
        raw_cms.append(confusion_matrix(gt_flat, pred_flat, labels=list(range(5))))

    if len(per_fold) == 0:
        raise RuntimeError(f'No folds were evaluated for snapshot {args.snapshot}')

    # ── Aggregation ───────────────────────────────────────────────────────────
    accs   = np.array([v['acc']   for v in per_fold.values()])
    f1s    = np.array([v['f1_macro'] for v in per_fold.values()])
    kappas = np.array([v['kappa'] for v in per_fold.values()])

    acc_mean,   acc_std   = accs.mean(),   accs.std(ddof=1)
    f1_mean,    f1_std    = f1s.mean(),    f1s.std(ddof=1)
    kappa_mean, kappa_std = kappas.mean(), kappas.std(ddof=1)

    print(colored('=' * 70, 'green'))
    print(colored('====> AGGREGATED 5-FOLD RESULTS ON MOST (KL-only)', 'green'))
    print(colored('=' * 70, 'green'))
    print(f'Balanced Accuracy : {acc_mean:.4f} ± {acc_std:.4f}')
    print(f'F1 (macro)        : {f1_mean:.4f} ± {f1_std:.4f}')
    print(f'Kappa (quadratic) : {kappa_mean:.4f} ± {kappa_std:.4f}')
    print(colored('=' * 70, 'green'))

    # ── Save outputs ──────────────────────────────────────────────────────────
    save_fld = os.path.join(args.snapshots_root, args.snapshot, 'test_most_kl_inference')
    os.makedirs(save_fld, exist_ok=True)

    # Aggregated confusion matrix: sum raw counts, then normalize
    if raw_cms:
        summed_cm = np.sum(np.stack(raw_cms), axis=0).astype(np.float64)
        row_sums = summed_cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        norm_cm = summed_cm / row_sums

        matplotlib.rcParams.update({'font.size': 16})
        plt.figure(figsize=(8, 8))
        disp = ConfusionMatrixDisplay(norm_cm, display_labels=range(5))
        disp.plot(cmap=plt.cm.Blues, values_format='.2f')
        plt.title('KL on MOST (Aggregated)')
        plt.tight_layout()
        cm_path = os.path.join(save_fld, 'confusion_kl_aggregated.png')
        plt.savefig(cm_path, bbox_inches='tight')
        plt.close()
        print(colored('====> ', 'cyan') +
              f'Aggregated confusion matrix saved to: {cm_path}')

    # Aggregated metrics JSON
    agg_metrics = {
        'fold_results': {int(f): v for f, v in per_fold.items()},
        'mean_balanced_accuracy': float(acc_mean),
        'std_balanced_accuracy':  float(acc_std),
        'mean_f1_macro':          float(f1_mean),
        'std_f1_macro':           float(f1_std),
        'mean_kappa_quadratic':   float(kappa_mean),
        'std_kappa_quadratic':    float(kappa_std),
        'n_images':               int(len(most_meta)),
    }
    agg_json_path = os.path.join(save_fld, 'aggregated_metrics_most_kl.json')
    with open(agg_json_path, 'w') as f:
        json.dump(agg_metrics, f, indent=2)
    print(colored('====> ', 'cyan') +
          f'Aggregated metrics saved to: {agg_json_path}')