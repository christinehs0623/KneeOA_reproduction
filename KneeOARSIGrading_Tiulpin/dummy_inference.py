"""
dummy_inference.py
================
Minimal inference script for KneeOARSIGrading.
Scans a folder of PNG images, builds dummy metadata (all grades = 0),
loads a trained model from a snapshot, runs inference and prints predictions.

Usage:
    python dummy_inference.py \
        --image_dir   /path/to/png/images/ \
        --snapshots_root /path/to/snapshots/ \
        --snapshot    2019_03_09_22_39 \
        --fold        0 \
        --bs          8

Image filenames must follow the convention:  <PatientID>_<Visit>_<Side>.png
    e.g.  9000099_00_R.png   or   M0001_00_L.png
"""
import sys
import os
import glob
import pickle
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SequentialSampler
from torchvision.transforms import Compose
from tqdm import tqdm

from oarsigrading.training.dataset import OARSIGradingDataset
from oarsigrading.training.model import OARSIGradingNet, OARSIGradingNetSiamese
from oarsigrading.training.model_zoo import backbone_name

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

# ── grade column names expected by the dataset ────────────────────────────────
GRADE_COLS = ['XRKL', 'XROSTL', 'XROSFL', 'XRJSL', 'XROSTM', 'XROSFM', 'XRJSM']


def build_dummy_meta(image_dir: str) -> pd.DataFrame:
    """
    Scan image_dir for *.png files and build a metadata dataframe with
    all grade columns set to 0 (dummy values — only used as placeholder
    targets, not for evaluation here).
    """
    img_paths = sorted(glob.glob(os.path.join(image_dir, '*.png')))
    if not img_paths:
        raise FileNotFoundError(f"No PNG files found in {image_dir}")

    records = []
    for fpath in img_paths:
        fname = os.path.basename(fpath)
        parts = fname.replace('.png', '').split('_')
        if len(parts) == 2:
            patient_id = parts[0]
            visit = "00"  # dummy visit
            side_str = parts[1]

        elif len(parts) >= 3:
            patient_id = parts[0]
            visit = parts[1]
            side_str = parts[-1]

        else:
            print(f"  [SKIP] Unexpected filename format: {fname}")
            continue
        patient_id = parts[0]
        visit      = parts[1]
        side_str   = parts[-1]          # 'R' or 'L'
        side       = 1 if side_str == 'R' else 2

        record = {
            'fname': fpath,
            'ID':    patient_id,
            'VISIT': visit,
            'SIDE':  side,
        }
        # dummy grades — model still needs these columns to build the batch
        for col in GRADE_COLS:
            record[col] = 0

        records.append(record)

    df = pd.DataFrame(records)
    print(f"  Found {len(df)} image(s) in {image_dir}")
    return df


def load_model(session_backup: dict, snapshot_path: str, device: str):
    """Load the model weights from a .pth checkpoint."""
    args = session_backup['args'][0]
    layers = args.backbone_depth
    se     = args.se
    dw     = args.dw

    if args.siamese:
        net = OARSIGradingNetSiamese(
            backbone=args.siamese_bb,
            dropout=args.dropout_rate,
        )
    else:
        net = OARSIGradingNet(
            bb_depth=layers,
            dropout=args.dropout_rate,
            cls_bnorm=args.use_bnorm,
            se=se,
            dw=dw,
            use_gwap=getattr(args, 'use_gwap', False),
            use_gwap_hidden=getattr(args, 'use_gwap_hidden', False),
            no_kl=getattr(args, 'no_kl', False),
               pretrained=False,
        )

    state = torch.load(snapshot_path, map_location=device)
    net.load_state_dict(state['net'])
    net = net.to(device)
    net.eval()
    return net


def run_inference(net, loader, session_backup, device):
    """Run the model over the dataloader and return raw probabilities."""
    args = session_backup['args'][0]
    all_probs_kl    = []
    all_probs_oarsi = []
    all_ids         = []
    all_sides       = []
    all_visits      = []

    with torch.no_grad():
        for batch in tqdm(loader, desc='Inferring'):
            if args.siamese:
                inp = (batch['img_med'].to(device), batch['img_lat'].to(device))
                out = net(*inp)
            else:
                out = net(batch['img'].to(device))
                print(type(out))

                if isinstance(out, list):
                    print("len(out) =", len(out))
                    print("first element =", type(out[0]), out[0].shape)
                    # exit()

            # out can be a tuple (kl_probs, oarsi_probs) or just oarsi_probs
            if isinstance(out, list):
                # Old model API: 7 tensors returned
                probs_kl = out[0]
                probs_oarsi = torch.stack(out[1:], dim=1)  # [B, 6, 5]

                all_probs_kl.append(probs_kl.cpu().numpy())
                all_probs_oarsi.append(probs_oarsi.cpu().numpy())

            elif isinstance(out, tuple):
                probs_kl, probs_oarsi = out
                all_probs_kl.append(probs_kl.cpu().numpy())
                all_probs_oarsi.append(probs_oarsi.cpu().numpy())

            else:
                all_probs_oarsi.append(out.cpu().numpy())

            all_probs_oarsi.append(probs_oarsi.cpu().numpy())
            all_ids.extend(batch['ID'])
            all_sides.extend(batch['SIDE'].numpy().tolist())
            all_visits.extend(batch['VISIT'])

    probs_oarsi = np.vstack(all_probs_oarsi)
    probs_kl    = np.vstack(all_probs_kl) if all_probs_kl else np.zeros((probs_oarsi.shape[0], 5))

    return probs_kl, probs_oarsi, all_ids, all_sides, all_visits


def print_results(probs_kl, probs_oarsi, ids, sides, visits):
    """Print a per-image prediction summary."""
    task_names = ['XROSTL', 'XROSFL', 'XRJSL', 'XROSTM', 'XROSFM', 'XRJSM']
    side_map   = {1: 'R', 2: 'L'}

    print("\n" + "="*70)
    print(f"{'ID':<12} {'Visit':<6} {'Side':<5} {'KL':<4}  " +
          "  ".join(f"{t:<6}" for t in task_names))
    print("="*70)

    for i, (pid, side, visit) in enumerate(zip(ids, sides, visits)):
        kl_pred    = probs_kl[i].argmax()
        oarsi_pred = probs_oarsi[i].argmax(axis=-1) if probs_oarsi.ndim == 3 \
                     else [probs_oarsi[i, t*5:(t+1)*5].argmax()
                           for t in range(len(task_names))]
        oarsi_str  = "  ".join(f"{int(p):<6}" for p in oarsi_pred)
        print(f"{str(pid):<12} {str(visit):<6} {side_map.get(side, '?'):<5} "
              f"{int(kl_pred):<4}  {oarsi_str}")

    print("="*70)
    print(f"Total images processed: {len(ids)}")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run KneeOARSIGrading inference on a folder of PNG images.'
    )
    parser.add_argument('--image_dir',      required=True,
                        help='Folder containing *.png knee images')
    parser.add_argument('--snapshots_root', required=True,
                        help='Root folder that contains snapshot subfolders')
    parser.add_argument('--snapshot',       required=True,
                        help='Snapshot name, e.g. 2019_03_09_22_39')
    parser.add_argument('--fold',           type=int, default=0,
                        help='Which fold checkpoint to use (default: 0)')
    parser.add_argument('--bs',             type=int, default=8,
                        help='Batch size')
    parser.add_argument('--n_threads',      type=int, default=4)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # ── load session ─────────────────────────────────────────────────────────
    session_pkl = os.path.join(args.snapshots_root, args.snapshot, 'session.pkl')
    print(f"Loading session from {session_pkl}")
    with open(session_pkl, 'rb') as f:


        import pandas.core.indexes.base
        sys.modules['pandas.core.indexes.numeric'] = pandas.core.indexes.base

        if not hasattr(pd, "Int64Index"):
            pd.Int64Index = pd.Index

        if not hasattr(pandas.core.indexes.base, "Int64Index"):
            pandas.core.indexes.base.Int64Index = pd.Index
            
        session_backup = pickle.load(f)

    train_args = session_backup['args'][0]
    bb_name    = backbone_name(train_args.backbone_depth, train_args.se, train_args.dw)
    print(f"Backbone: {bb_name}")

    # ── find checkpoint ───────────────────────────────────────────────────────
    ckpt_pattern = os.path.join(args.snapshots_root, args.snapshot,
                                f'fold_{args.fold}*.pth')
    ckpts = glob.glob(ckpt_pattern)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found for fold {args.fold} "
                                f"in {args.snapshots_root}/{args.snapshot}/")
    ckpt_path = ckpts[0]
    print(f"Checkpoint: {ckpt_path}")

    # ── build dummy metadata from image filenames ─────────────────────────────
    print(f"\nScanning images in: {args.image_dir}")
    meta = build_dummy_meta(args.image_dir)

    # ── fix dataset_root path stored in session (may point to original machine) ─
    if 'oai_meta' in session_backup:
        pass  # not needed — we're using our own meta

    # ── transforms (val pipeline from training session) ───────────────────────
    val_trf = session_backup['val_trf'][0]

    # ── dataset & loader ─────────────────────────────────────────────────────
    dataset = OARSIGradingDataset(meta, val_trf)
    loader  = DataLoader(
        dataset,
        batch_size=args.bs,
        num_workers=args.n_threads,
        sampler=SequentialSampler(dataset),
    )

    # ── load model & run ─────────────────────────────────────────────────────
    print(f"\nLoading model (fold {args.fold})...")
    net = load_model(session_backup, ckpt_path, device)

    print("\nRunning inference...")
    probs_kl, probs_oarsi, ids, sides, visits = run_inference(
        net, loader, session_backup, device
    )

    # ── print predictions ────────────────────────────────────────────────────
    print_results(probs_kl, probs_oarsi, ids, sides, visits)