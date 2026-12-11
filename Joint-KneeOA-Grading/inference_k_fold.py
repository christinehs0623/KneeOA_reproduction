from pathlib import Path
import json
from cv_protocol import FOLDS_PATH, SPLITS_PATH, digest, validate_protocol, validate_reference_rows
from patch_experiment import validate_evaluation_dataset
import os
import shutil
import numpy as np
import h5py
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from config import build_config
from dataset import KneeMILDataset, mil_collate_fn
from losses import coral_predict, coral_multitask_predict
from myutils import (
    calculate_mean_std,
    build_CAM_attention_tool,
    compute_metrics,
    get_criterion,
    labels_to_levels,
    create_transforms,
    prepare_data,
    get_model,
    get_model_org,
    process_CAM, 
    visualize_attention_on_img,
    normalize_attention_scores,
    visualize_cam_comparisons,
    patchFromPoint,
    process_xray,
    create_redsalpha,
)
# from inference import run_epoch, Config
PATH_TO_MODEL_DIRECTORY = "original_data/V00/train_KL_only"
class Config:
    def __init__(self, config_dict):
        for k, v in config_dict.items():
            setattr(self, k, v)


def save_fold_predictions(path, sample_ids, labels, preds, probs, *, fold,
                          checkpoint, protocol_sha256, config):
    """Save aligned per-task arrays, sufficient to recompute test metrics."""
    if config.multitask_type == "off":
        labels, preds, probs = {"kl": labels}, {"kl": preds}, {"kl": probs}
    tasks = {}
    for task in labels:
        if not (len(sample_ids) == len(labels[task]) == len(preds[task]) == len(probs[task])):
            raise ValueError(f"Prediction/label/ID count mismatch for {task}")
        tasks[task] = {
            "y_true": np.asarray(labels[task], dtype=int).tolist(),
            "y_pred": np.asarray(preds[task], dtype=int).tolist(),
            "probabilities": np.asarray(probs[task], dtype=float).tolist(),
        }
    payload = {
        "schema_version": 1,
        "fold": fold,  # One-based, matching the checkpoint and output filenames.
        "checkpoint": str(checkpoint),
        "h5_file": str(config.H5_FILE),
        "protocol_sha256": protocol_sha256,
        "multitask_type": config.multitask_type,
        "predict_criteria": config.predict_criteria,
        "probability_type": (
            "cumulative_P(y>k)" if config.predict_criteria.startswith("Coral")
            else "class_P(y=k)"
        ),
        "sample_ids": list(sample_ids),
        "tasks": tasks,
        "metric_settings": {"f1_average": "weighted", "f1_zero_division": 0,
                            "kappa_weights": "quadratic"},
    }
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run_epoch(loader, model, model_org, criterion, optimizer, device, is_training, config, desc=""):
    """
    Run one epoch of training/validation
    config: parsed argparse with flags like config.use_multitask, config.use_ordinal, config.training_type
    """
    model.train() if is_training else model.eval()
    total_loss, num_processed_samples = 0.0, 0
    all_ids = []

    # Prepare prediction containers
    if config.multitask_type == "off":
        all_preds, all_labels, all_probs = [], [], []
        all_attentions = []
        all_patch_embeddings = []
        all_aggregated_features = []
    else:
        all_preds = {task: [] for task in config.OARSI_TASKS.keys()}
        all_labels = {task: [] for task in config.OARSI_TASKS.keys()}
        all_probs = {task: [] for task in config.OARSI_TASKS.keys()}
        all_attentions = {task: [] for task in config.OARSI_TASKS.keys()}
        all_patch_embeddings = {task: [] for task in config.OARSI_TASKS.keys()}
        all_aggregated_features = {task: [] for task in config.OARSI_TASKS.keys()}
        

    # Setup attention tool if applicable
    attention_tool = build_CAM_attention_tool(config.feedback_cam, model_org) if model_org else None
    if model_org:
        model_org.eval()

    progress_bar = tqdm(loader, desc=desc, leave=False)

    for list_of_patch_bags, labels_batch, group_name, list_of_features in progress_bar:
        if not list_of_patch_bags:
            continue

        # Move valid bags + features
        moved_bags, moved_features, valid_indices = [], [], []
        for i, bag in enumerate(list_of_patch_bags):
            if bag.nelement() > 0:
                moved_bags.append(bag.to(device, non_blocking=True))
                moved_features.append(list_of_features[i][0].to(device, non_blocking=True))
                valid_indices.append(i)

        if not moved_bags:
            continue

        labels_batch = labels_batch[valid_indices].to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            # Forward pass
            if config.feedback_type == "off":
                outputs, att_scores, patch_embeddings, aggregated_features = model(moved_bags)
            else:
                outputs, att_scores, patch_embeddings, aggregated_features = model(moved_bags, model_org, attention_tool)

            # Target handling
            if config.multitask_type == "off":
                loss = criterion(outputs, labels_batch)
                
            else:
                if config.multitask_type == "all":
                    targets = {
                        "kl":   labels_batch,
                        "jsnm": torch.tensor([f[0] for f in moved_features], device=device),
                        "jsnl": torch.tensor([f[1] for f in moved_features], device=device),
                        "osfm": torch.tensor([f[2] for f in moved_features], device=device),
                        "ostm": torch.tensor([f[3] for f in moved_features], device=device),
                        "ostl": torch.tensor([f[4] for f in moved_features], device=device),
                        "osfl": torch.tensor([f[5] for f in moved_features], device=device),
                    }
                    # Replace -999 with 0
                    for k, v in targets.items():
                        targets[k] = torch.where(v == -999, torch.tensor(0, device=device), v)
 
                                
                elif config.multitask_type == "kl_jsn":
                    targets = {
                        "kl":   labels_batch,
                        "jsnm": torch.tensor([f[0] for f in moved_features], device=device),
                        "jsnl": torch.tensor([f[1] for f in moved_features], device=device),
                    }
                
                if config.lossfcn_type == "CoralLoss_MultiTask":
                    targets_levels = {}
                    for k, v in targets.items():
                        num_classes = config.OARSI_TASKS[k]  # your dict of num classes per task
                        targets_levels[k] = labels_to_levels(v, num_classes)
                    loss, loss_dict = criterion(outputs, targets_levels)
                else:
                    loss, loss_dict = criterion(outputs, targets)


            # Backward
            if is_training:
                loss.backward()
                optimizer.step()

        # Update running loss
        total_loss += loss.item() * labels_batch.size(0)
        num_processed_samples += labels_batch.size(0)
        all_ids.extend(group_name[i] for i in valid_indices)

        # Predictions
        if config.multitask_type == "off":
            if config.predict_criteria == "Coral":
                predicted, probs = coral_predict(outputs)
            elif config.predict_criteria == "Max":
                _, predicted = torch.max(outputs.data, 1)
                probs = torch.softmax(outputs.detach(), dim=1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())
        else:
            if config.predict_criteria == "Coral_Multitask":
                predicted, probs = coral_multitask_predict(outputs)
                for task in config.OARSI_TASKS.keys():
                    all_preds[task].extend(predicted[task][0].cpu().numpy())
                    all_labels[task].extend(targets[task].cpu().numpy())
                    # coral_multitask_predict returns (predictions, probabilities) tuples.
                    all_probs[task].extend(probs[task][1].detach().cpu().numpy())
                    all_attentions[task].extend(att_scores.detach().cpu().numpy())
                    all_patch_embeddings[task].extend(patch_embeddings.detach().cpu().numpy())
                    all_aggregated_features[task].extend(aggregated_features.detach().cpu().numpy())


            elif config.predict_criteria == "Max_Multitask":
                predicted = {}
                for task, out in outputs.items():
                    _, pred = torch.max(out.data, 1)
                    predicted[task] = pred
                for task in config.OARSI_TASKS.keys():
                    all_preds[task].extend(predicted[task].cpu().numpy())
                    all_labels[task].extend(targets[task].cpu().numpy())
                    all_probs[task].extend(torch.softmax(outputs[task].detach(), dim=1).cpu().numpy())
                    all_attentions[task].extend(att_scores.detach().cpu().numpy())
                    all_patch_embeddings[task].extend(patch_embeddings.detach().cpu().numpy())
                    all_aggregated_features[task].extend(aggregated_features.detach().cpu().numpy())


        progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / num_processed_samples if num_processed_samples > 0 else 0
    return avg_loss, all_labels, all_preds, all_probs, all_attentions, all_patch_embeddings, all_aggregated_features, all_ids

def main(config):

    # ----------------- Setup ----------------- #
    files_to_copy = ["inference.py"]
    for file in files_to_copy:
        if os.path.exists(file):
            shutil.copy(file, config.CHECKPOINT_DIR)
            print(f"Copied {file} to {config.CHECKPOINT_DIR}")
        else:
            print(f"WARNING: {file} not found and was not copied.")

    # ----------------- Data ----------------- #
    groups, grades = prepare_data(config.H5_FILE)
    # Evaluate every fold on the exact saved test IDs/order; never resplit here.
    with open(FOLDS_PATH, 'r') as handle:
        protocol = json.load(handle)
    with open(SPLITS_PATH, 'r') as handle:
        reference = json.load(handle)
    validate_protocol(protocol, reference)
    validate_reference_rows(protocol, groups, grades)
    test_pids = protocol['test_ids']
    config.K_FOLDS = protocol['n_folds']
    model_directory = Path(config.CV_MODEL_DIRECTORY or PATH_TO_MODEL_DIRECTORY)
    validate_evaluation_dataset(config.H5_FILE, model_directory)
    with open(model_directory / 'cv_folds.json', 'r') as handle:
        saved_protocol = json.load(handle)
    if digest(saved_protocol) != digest(protocol):
        raise ValueError('Checkpoint directory uses a different fold/test protocol')
    print(f'Loaded shared protocol from {FOLDS_PATH}: {digest(protocol)}; {len(test_pids)} fixed test knees')

    # ======================================================================
    #                           K-FOLD INFERENCE
    # ======================================================================
    # ----------------- Model ----------------- #
    all_fold_preds = []
    all_fold_probs = []
    all_fold_metrics = []
    metrics = config.CV_SELECTION_METRIC
    # metrics = "acc"
    # metrics = "f1"

    metrics_per_task = {}   # record acc/f1/kappa across folds

    # accumulators for aggregated (summed across folds) raw confusion matrices
    agg_cm_raw = None          # single-task (KL-only)
    agg_cm_raw_mt = {}         # multi-task: {task_name: np.ndarray}

    for fold in range(config.K_FOLDS):

        print(f"\n========== Inference Fold {fold+1}/{config.K_FOLDS} ==========")

        # ----------------- Model ----------------- #
        model = get_model(config)
        model_org = get_model_org(config)

        ckpt_name = f"best_model_kl_{metrics}_fold{fold+1}.pth"
        ckpt_path = str(model_directory / ckpt_name)

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f'Missing validation-best checkpoint: {ckpt_path}')
        metadata = json.loads(Path(ckpt_path + '.json').read_text())
        completed = json.loads((model_directory / f'training_complete_fold{fold+1}.json').read_text())
        for info in (metadata, completed):
            if info['fold'] != fold or info['protocol_sha256'] != digest(protocol):
                raise ValueError('Fold checkpoint provenance mismatch')
        if metadata['selection_metric'] != metrics:
            raise ValueError('Validation checkpoint selection metric mismatch')
        mean, std = np.load(model_directory / f'mean_std_train_patches_fold{fold+1}.npy')
        _, val_transform = create_transforms(mean, std)
        test_ds = KneeMILDataset(config.H5_FILE, test_pids, transform=val_transform)
        test_loader = DataLoader(test_ds, config.BATCH_SIZE, shuffle=False, collate_fn=mil_collate_fn,
                                 num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)

        print(f"[INFO] Loading checkpoint: {ckpt_name}")
        model.load_state_dict(torch.load(ckpt_path, map_location=config.DEVICE))

        if model_org:
            model_org.load_state_dict(torch.load(config.PRETRAINED_MODEL_PATH, map_location=config.DEVICE))

        # ----------------- Criterion ----------------- #
        criterion = get_criterion(config.lossfcn_type, None, config.OARSI_TASKS)

        # ----------------- Run inference ----------------- #
        test_loss, test_labels, test_preds, test_probs, \
        all_attentions, all_patch_embeddings, all_aggregated_features, test_ids = run_epoch(
            test_loader, model, model_org, criterion,
            optimizer=None, device=config.DEVICE,
            is_training=False, config=config,
            desc=f"[Test Fold {fold+1}]"
        )

        print(f"[Fold {fold+1}] Test Loss = {test_loss:.4f}")

        # Save before reports/plots so predictions survive a later reporting failure.
        prediction_path = Path(config.CHECKPOINT_DIR) / f"test_pred_fold{fold+1}.json"
        save_fold_predictions(
            prediction_path, test_ids, test_labels, test_preds, test_probs,
            fold=fold+1, checkpoint=ckpt_path, protocol_sha256=digest(protocol), config=config,
        )
        print(f"[INFO] Predictions saved to: {prediction_path}")

        # ----------------- Compute metrics ----------------- #
        test_metrics = compute_metrics(config.multitask_type, test_labels, test_preds)
        all_fold_metrics.append(test_metrics)
        all_fold_preds.append(test_preds)
        all_fold_probs.append(test_probs)

        # ----------------- Save predictions ----------------- #
        np.savez(
            os.path.join(config.CHECKPOINT_DIR, f"test_pred_fold{fold+1}.npz"),
            id=test_ids,
            prob=test_probs,
            pred=test_preds,
            true_kl=test_labels if config.multitask_type == "off" else test_labels["kl"],
            all_attentions=all_attentions,
            all_patch_embeddings=all_patch_embeddings,
            all_aggregated_features=all_aggregated_features,
        )

        # ----------------- Confusion Matrix & Report ----------------- #
        if config.multitask_type == "off":
            task = "kl"
            labels = test_labels
            preds = test_preds

            acc = test_metrics[task]["acc"]
            f1 = test_metrics[task]["f1"]
            kappa = test_metrics[task]["kappa"]

            print(f"[Fold {fold+1}] KL - Acc={acc:.4f} F1={f1:.4f} Kappa={kappa:.4f}")

            report = classification_report(labels, preds)

            # save report
            with open(os.path.join(config.CHECKPOINT_DIR, f"classification_fold{fold+1}.txt"), "w") as f:
                f.write(report)
                f.write("\n")
                f.write(f"Acc   = {acc:.4f}\n")
                f.write(f"F1    = {f1:.4f}\n")
                f.write(f"Kappa = {kappa:.4f}\n")

            # accumulate raw confusion matrix (sum across folds)
            fold_cm_raw = confusion_matrix(labels, preds)
            if agg_cm_raw is None:
                agg_cm_raw = fold_cm_raw.copy()
            else:
                agg_cm_raw += fold_cm_raw

            # confusion matrix
            plt.rcParams.update({
                "font.size": 16,
                "axes.titlesize": 14,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
            })
            disp = ConfusionMatrixDisplay.from_predictions(
                labels, preds, normalize="true", cmap=plt.cm.Greens, values_format='.2f'
            )
            ax = disp.ax_
            for text in ax.texts:
                text.set_fontsize(16)

            ax.tick_params(axis='both', which='major', labelsize=14)
            ax.xaxis.label.set_size(14)
            ax.yaxis.label.set_size(14)
            plt.tight_layout()
            plt.savefig(os.path.join(config.CHECKPOINT_DIR, f"cm_fold{fold+1}.png"))
            plt.close()
            print(report)

            # store for final stats
            if "kl" not in metrics_per_task:
                metrics_per_task["kl"] = {"acc": [], "f1": [], "kappa": []}
            metrics_per_task["kl"]["acc"].append(acc)
            metrics_per_task["kl"]["f1"].append(f1)
            metrics_per_task["kl"]["kappa"].append(kappa)


        else:
            # MULTI-TASK CASE
            for task in test_labels.keys():
                labels = test_labels[task]
                preds = test_preds[task]

                acc = test_metrics[task]["acc"]
                f1 = test_metrics[task]["f1"]
                kappa = test_metrics[task]["kappa"]

                print(f"[Fold {fold+1}] {task} - Acc={acc:.4f} F1={f1:.4f} Kappa={kappa:.4f}")

                report = classification_report(labels, preds)

                # accumulate raw confusion matrix (sum across folds)
                fold_cm_raw = confusion_matrix(labels, preds)
                if task not in agg_cm_raw_mt:
                    agg_cm_raw_mt[task] = fold_cm_raw.copy()
                else:
                    agg_cm_raw_mt[task] += fold_cm_raw

                # save report
                with open(os.path.join(config.CHECKPOINT_DIR, f"classification_{task}_fold{fold+1}.txt"), "w") as f:
                    f.write(report)
                    f.write("\n")
                    f.write(f"Acc   = {acc:.4f}\n")
                    f.write(f"F1    = {f1:.4f}\n")
                    f.write(f"Kappa = {kappa:.4f}\n")

                # confusion matrix
                plt.rcParams.update({
                    "font.size": 16,
                    "axes.titlesize": 14,
                    "xtick.labelsize": 14,
                    "ytick.labelsize": 14,
                })
                disp = ConfusionMatrixDisplay.from_predictions(
                    labels, preds, normalize="true", cmap=plt.cm.Greens, values_format='.2f'
                )
                ax = disp.ax_
                for text in ax.texts:
                    text.set_fontsize(16)

                ax.tick_params(axis='both', which='major', labelsize=14)
                ax.xaxis.label.set_size(14)
                ax.yaxis.label.set_size(14)
                plt.tight_layout()
                plt.savefig(os.path.join(config.CHECKPOINT_DIR, f"cm_{task}_fold{fold+1}.png"))
                plt.close()
                print(report)

                # store for final stats
                if task not in metrics_per_task:
                    metrics_per_task[task] = {"acc": [], "f1": [], "kappa": []}
                metrics_per_task[task]["acc"].append(acc)
                metrics_per_task[task]["f1"].append(f1)
                metrics_per_task[task]["kappa"].append(kappa)
            
            # save metrics_per_task after each fold
            np.savez(
                os.path.join(config.CHECKPOINT_DIR, f"metrics_per_task_fold{fold+1}.npz"),
                metrics_per_task=metrics_per_task
            )
        plt.close('all')
    
    print(metrics_per_task)

    # ----------------- AGGREGATED CONFUSION MATRIX ----------------- #
    if agg_cm_raw is not None:
        # normalize the summed raw matrix row-wise
        agg_cm_norm = agg_cm_raw.astype(np.float64)
        row_sums = agg_cm_norm.sum(axis=1, keepdims=True)
        agg_cm_norm = np.divide(agg_cm_norm, row_sums, where=row_sums != 0)

        num_classes = agg_cm_norm.shape[0]
        class_names = [str(i) for i in range(num_classes)]

        plt.rcParams.update({
            "font.size": 16,
            "axes.titlesize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        })
        disp = ConfusionMatrixDisplay(
            agg_cm_norm, display_labels=class_names
        )
        disp.plot(cmap=plt.cm.Greens, values_format='.2f')
        ax = disp.ax_
        for text in ax.texts:
            text.set_fontsize(16)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        plt.tight_layout()
        plt.savefig(os.path.join(config.CHECKPOINT_DIR, "cm_aggregated.png"))
        plt.close()
        print("[INFO] Aggregated confusion matrix saved as cm_aggregated.png")

    for task, cm_raw in agg_cm_raw_mt.items():
        cm_norm = cm_raw.astype(np.float64)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums != 0)

        num_classes = cm_norm.shape[0]
        class_names = [str(i) for i in range(num_classes)]

        plt.rcParams.update({
            "font.size": 16,
            "axes.titlesize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        })
        disp = ConfusionMatrixDisplay(
            cm_norm, display_labels=class_names
        )
        disp.plot(cmap=plt.cm.Greens, values_format='.2f')
        ax = disp.ax_
        for text in ax.texts:
            text.set_fontsize(16)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        plt.tight_layout()
        plt.savefig(os.path.join(config.CHECKPOINT_DIR, f"cm_{task}_aggregated.png"))
        plt.close()
        print(f"[INFO] Aggregated confusion matrix for {task} saved as cm_{task}_aggregated.png")

    # ----------------- CROSS-FOLD STATISTICAL SUMMARY ----------------- #
    print("\n===== Cross-fold Statistical Summary =====")

    summary_path = os.path.join(config.CHECKPOINT_DIR, f"metrics_summary_{metrics}.txt")
    with open(summary_path, "w") as f:

        for task, vals in metrics_per_task.items():
            acc_arr = np.array(vals["acc"])
            f1_arr = np.array(vals["f1"])
            kappa_arr = np.array(vals["kappa"])

            acc_mean, acc_std = acc_arr.mean(), acc_arr.std()
            f1_mean, f1_std  = f1_arr.mean(),  f1_arr.std()
            kappa_mean, kappa_std = kappa_arr.mean(), kappa_arr.std()

            print(f"\nTask: {task}")
            print(f"  Acc   = {acc_mean:.4f} ± {acc_std:.4f}")
            print(f"  F1    = {f1_mean:.4f} ± {f1_std:.4f}")
            print(f"  Kappa = {kappa_mean:.4f} ± {kappa_std:.4f}")

            f.write(f"Task: {task}\n")
            f.write(f"  Acc   = {acc_mean:.4f} ± {acc_std:.4f}\n")
            f.write(f"  F1    = {f1_mean:.4f} ± {f1_std:.4f}\n")
            f.write(f"  Kappa = {kappa_mean:.4f} ± {kappa_std:.4f}\n\n")

    print(f"\nSummary saved to: {summary_path}")

if __name__ == "__main__":
    from config import build_config
    config_dict = build_config()
    cfg = Config(config_dict)
    cfg.DEBUG_MODE = True
    cfg.WANDB = False
    main(cfg)

    
    
