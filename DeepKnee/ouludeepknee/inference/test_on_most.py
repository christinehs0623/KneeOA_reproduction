"""
Test 5 pre-trained OAI models on the full MOST dataset (inference only).

Loads fold_1_best.pth through fold_5_best.pth from a snapshot directory,
evaluates each on all MOST images (KL grades 0-4, ignoring the "other" folder),
and aggregates results across folds with mean ± std.

(c) 2026
"""

from __future__ import print_function

import argparse
import os
import gc
import json

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.backends.cudnn as cudnn
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from termcolor import colored

cudnn.benchmark = True

from ouludeepknee.train.dataset import KneeGradingDataset
from ouludeepknee.train.val_utils import validate_epoch
from ouludeepknee.train.model import KneeNet


SNAPSHOTS_KNEE_GRADING = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "snapshots_knee_grading")
)

MOST_DATA_DEFAULT = "/data/net/datasets/MOST/preprocess_Knee_Radiographs_Tiulpin_png"


def build_most_items(data_root):
    """
    Scan MOST folders 0-4 (ignoring 'other/') and return a list of
    (absolute_filepath, label) tuples.
    """
    items = []
    for kl in range(5):
        class_dir = os.path.join(data_root, str(kl))
        if not os.path.isdir(class_dir):
            print(colored(f"==> ", "red") + f"WARNING: class folder not found: {class_dir}")
            continue
        files = sorted(os.listdir(class_dir))
        files = [f for f in files if not f.startswith(".")]
        for fname in files:
            items.append((os.path.join(class_dir, fname), kl))
        print(colored("==> ", "green") + f"KL {kl}: {len(files)} images")
    print(colored("==> ", "green") + f"Total MOST images (0-4): {len(items)}")
    return items


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """
    Plots a normalized confusion matrix and saves it to disk.
    """
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_norm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm_norm[i, j], ".2f"),
                ha="center",
                va="center",
                color="white" if cm_norm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Test 5 OAI folds on the full MOST dataset"
    )
    parser.add_argument(
        "--snapshots",
        default=SNAPSHOTS_KNEE_GRADING,
        help="Path to OAI snapshot directory containing fold_1_best.pth ... fold_5_best.pth",
    )
    parser.add_argument(
        "--data",
        default=MOST_DATA_DEFAULT,
        help="Path to MOST dataset root (folders 0-4)",
    )
    parser.add_argument("--base_width", type=int, default=32)
    parser.add_argument("--drop", type=float, default=0.2)
    parser.add_argument("--val_bs", type=int, default=8)
    parser.add_argument("--n_threads", type=int, default=20)
    parser.add_argument("--output", default="test_most_results")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument(
        "--device", type=torch.device, default="cuda:0",
        help="CUDA device to use (default: cuda:0; e.g. cuda:1)",
    )
    args = parser.parse_args()

    if args.device.type != "cuda":
        parser.error("--device must be a CUDA device, e.g. cuda:0 or cuda:1")
    # validate_epoch also uses .cuda(), so set the process's current device.
    torch.cuda.set_device(args.device)

    print(colored("=" * 60, "cyan"))
    print(colored("  TEST 5 OAI FOLDS ON MOST DATASET", "cyan"))
    print(colored("=" * 60, "cyan"))
    print()
    print(colored("==> ", "yellow") + f"Snapshot dir: {args.snapshots}")
    print(colored("==> ", "yellow") + f"MOST data root: {args.data}")
    print(colored("==> ", "yellow") + f"Output subdir: {args.output}")
    print(colored("==> ", "yellow") + f"Device: {args.device}")
    print()

    # -------------------------------------------------------------------
    # Build MOST dataset (all images from folders 0-4)
    # -------------------------------------------------------------------
    print(colored("==> ", "green") + "Scanning MOST dataset (classes 0-4, skipping 'other/')...")
    most_items = build_most_items(args.data)

    if len(most_items) == 0:
        raise RuntimeError("No MOST images found in folders 0-4!")

    # Reuse mean_std from snapshots if available (OAI's channel stats)
    mean_std_path = os.path.join(args.snapshots, "mean_std.npy")
    if os.path.isfile(mean_std_path):
        mean_vector, std_vector = np.load(mean_std_path)
        print(colored("==> ", "green") + f"Loaded mean/std from {mean_std_path}")
    else:
        # Fallback: compute from MOST itself
        print(colored("==> ", "yellow") +
              "mean_std.npy not found in snapshots — computing from MOST data")
        import torchvision.transforms as transforms
        from tqdm import tqdm

        transf_tens = transforms.Compose([transforms.ToTensor(), lambda x: x.float()])
        tmp_ds = KneeGradingDataset(most_items, transform=transf_tens)
        tmp_loader = data.DataLoader(tmp_ds, batch_size=args.val_bs, num_workers=args.n_threads)
        mean_vector = np.zeros(1)
        std_vector = np.zeros(1)
        for entry in tqdm(tmp_loader, desc="Estimating mean/std"):
            batch_l = entry[0]
            batch_m = entry[1]
            for j in range(mean_vector.shape[0]):
                mean_vector[j] += (batch_l[:, j, :, :].mean() + batch_m[:, j, :, :].mean()) / 2.0
                std_vector[j] += (batch_l[:, j, :, :].std() + batch_m[:, j, :, :].std()) / 2.0
        mean_vector /= len(tmp_loader)
        std_vector /= len(tmp_loader)

    print(colored("==> ", "green") + f"Mean: {mean_vector}")
    print(colored("==> ", "green") + f"Std:  {std_vector}")

    # -------------------------------------------------------------------
    # Build DataLoader for ALL MOST images
    # -------------------------------------------------------------------
    import torchvision.transforms as transforms

    normTransform = transforms.Normalize(mean_vector, std_vector)
    patch_transform = transforms.Compose(
        [transforms.ToTensor(), lambda x: x.float(), normTransform]
    )

    most_ds = KneeGradingDataset(most_items, transform=patch_transform)
    most_loader = data.DataLoader(
        most_ds, batch_size=args.val_bs, num_workers=args.n_threads
    )
    print(
        colored("==> ", "yellow")
        + f"MOST DataLoader ready: {len(most_ds)} images ({len(most_loader)} batches)"
    )
    print()

    # -------------------------------------------------------------------
    # Output directory
    # -------------------------------------------------------------------
    out_dir = os.path.join(args.snapshots, args.output)
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------------
    # Per-fold inference
    # -------------------------------------------------------------------
    cv_results = {"n_folds": args.n_folds, "per_fold": [], "aggregated": {}}
    all_acc = []
    all_f1 = []
    all_kappa = []
    sum_cm = None  # raw integer sum across folds

    criterion = nn.CrossEntropyLoss().cuda()

    for fold in range(args.n_folds):
        print()
        print(colored("=" * 60, "cyan"))
        print(colored(f"  FOLD {fold + 1} / {args.n_folds}", "cyan"))
        print(colored("=" * 60, "cyan"))
        print()

        # --- Load best model for this fold ---
        model_path = os.path.join(args.snapshots, f"fold_{fold + 1}_best.pth")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Best model not found for fold {fold + 1}: {model_path}"
            )

        print(colored("==> ", "yellow") + f"Loading: {model_path}")
        net = KneeNet(args.base_width, args.drop, use_w_init=False).cuda()
        state = torch.load(model_path, map_location=args.device)
        net.load_state_dict(state)

       # --- Compute average image size on disk (only need to do this once) ---
        # --- Show size of one example image (just for info) ---
        if fold == 0:
            from PIL import Image

            example_path = most_items[0][0]  # first item, first element = filepath
            example_size_kb = os.path.getsize(example_path) / 1024

            with Image.open(example_path) as img:
                width, height = img.size
                channels = len(img.getbands())  # e.g. 3 for RGB, 1 for grayscale

            print(colored("==> ", "yellow") +
                f"Example image size: {example_size_kb:.2f} KB ({example_path})")
            print(colored("==> ", "yellow") +
                f"Example image shape: {height} x {width} x {channels} ({example_path})")

        # --- Run inference on full MOST dataset ---
        print(colored("==> ", "yellow") +
              f"Running inference on {len(most_ds)} MOST images...")
        test_loss, test_probs, test_truth, _ = validate_epoch(
            net, most_loader, criterion
        )

        test_preds = test_probs.argmax(1)
        test_cm = confusion_matrix(test_truth, test_preds)
        test_kappa = np.round(
            cohen_kappa_score(test_truth, test_preds, weights="quadratic"), 4
        )
        test_acc = np.round(
            np.mean(test_cm.diagonal().astype(float) / test_cm.sum(axis=1)), 4
        )
        test_f1 = np.round(f1_score(test_truth, test_preds, average="macro"), 4)

        print(colored("==> ", "yellow") +
              f"Fold {fold + 1} | Accuracy:    {test_acc}")
        print(colored("==> ", "yellow") +
              f"Fold {fold + 1} | F1 (macro):  {test_f1}")
        print(colored("==> ", "yellow") +
              f"Fold {fold + 1} | Kappa:       {test_kappa}")
        print(colored("==> ", "yellow") +
              f"Fold {fold + 1} | Test Loss:   {test_loss}")
        print(colored("==> ", "yellow") +
              f"Fold {fold + 1} | Confusion Matrix:\n{test_cm}")

        # --- Store per-fold ---
        fold_result = {
            "fold": fold + 1,
            "accuracy": float(test_acc),
            "f1_macro": float(test_f1),
            "kappa": float(test_kappa),
            "test_loss": float(test_loss),
            "confusion_matrix_raw": test_cm.tolist(),
        }
        cv_results["per_fold"].append(fold_result)

        all_acc.append(test_acc)
        all_f1.append(test_f1)
        all_kappa.append(test_kappa)

        # --- Accumulate raw confusion matrix as integers ---
        if sum_cm is None:
            sum_cm = test_cm.astype(np.int64).copy()
        else:
            sum_cm += test_cm.astype(np.int64)

        # --- Save per-fold confusion matrix plot ---
        fold_cm_path = os.path.join(out_dir, f"confusion_matrix_fold_{fold + 1}.png")
        plot_confusion_matrix(
            test_cm,
            class_names=["0", "1", "2", "3", "4"],
            save_path=fold_cm_path,
            title=f"Fold {fold + 1} Confusion Matrix (MOST)",
        )
        print(colored("==> ", "green") +
              f"Saved fold confusion matrix: {fold_cm_path}")

        gc.collect()

    # -------------------------------------------------------------------
    # Aggregate results across folds
    # -------------------------------------------------------------------
    all_acc = np.array(all_acc)
    all_f1 = np.array(all_f1)
    all_kappa = np.array(all_kappa)

    mean_acc, std_acc = np.round(np.mean(all_acc), 4), np.round(np.std(all_acc), 4)
    mean_f1, std_f1 = np.round(np.mean(all_f1), 4), np.round(np.std(all_f1), 4)
    mean_kappa, std_kappa = (
        np.round(np.mean(all_kappa), 4),
        np.round(np.std(all_kappa), 4),
    )

    # Normalize the summed raw confusion matrix
    sum_cm_normalized = sum_cm.astype("float") / sum_cm.sum(axis=1, keepdims=True)

    cv_results["aggregated"] = {
        "accuracy_mean": float(mean_acc),
        "accuracy_std": float(std_acc),
        "f1_macro_mean": float(mean_f1),
        "f1_macro_std": float(std_f1),
        "kappa_mean": float(mean_kappa),
        "kappa_std": float(std_kappa),
    }
    cv_results["confusion_matrix_summed_raw"] = sum_cm.tolist()
    cv_results["confusion_matrix_summed_normalized"] = np.round(
        sum_cm_normalized, 4
    ).tolist()

    # -------------------------------------------------------------------
    # Print final results
    # -------------------------------------------------------------------
    print()
    print(colored("=" * 60, "cyan"))
    print(colored("  AGGREGATED RESULTS (5 folds on MOST)", "cyan"))
    print(colored("=" * 60, "cyan"))
    print()
    print(colored("Per-fold results:", "yellow"))
    for fr in cv_results["per_fold"]:
        print(
            f"  Fold {fr['fold']}: Acc={fr['accuracy']:.4f}, "
            f"F1={fr['f1_macro']:.4f}, Kappa={fr['kappa']:.4f}"
        )
    print()
    print(colored("Aggregated (mean ± std):", "yellow"))
    print(f"  Accuracy:   {mean_acc} ± {std_acc}")
    print(f"  F1 (macro): {mean_f1} ± {std_f1}")
    print(f"  Kappa:      {mean_kappa} ± {std_kappa}")
    print()
    print(colored("Summed Confusion Matrix (raw counts):", "yellow"))
    print(sum_cm)
    print()
    print(colored("Summed Confusion Matrix (row-normalized):", "yellow"))
    print(np.round(sum_cm_normalized, 4))

    # -------------------------------------------------------------------
    # Save JSON
    # -------------------------------------------------------------------
    json_path = os.path.join(out_dir, "cv_results_most.json")
    with open(json_path, "w") as f:
        json.dump(cv_results, f, indent=2)
    print(colored("==> ", "green") + f"Saved cv_results_most.json to {json_path}")

    # Save aggregated confusion matrix plot
    cm_path = os.path.join(out_dir, "confusion_matrix_aggregated.png")
    plot_confusion_matrix(
        sum_cm,
        class_names=["0", "1", "2", "3", "4"],
        save_path=cm_path,
        title="Aggregated Confusion Matrix – 5 folds (MOST)",
    )
    print(colored("==> ", "green") + f"Saved aggregated confusion matrix: {cm_path}")

    # Save numpy backup
    np.save(os.path.join(out_dir, "cv_results_most.npy"), cv_results)

    print()
    print(colored("==> ", "cyan") + "All done!")


if __name__ == "__main__":
    main()
