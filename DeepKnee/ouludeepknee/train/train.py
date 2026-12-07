"""
Main training script - 5-fold cross-validation with a single fixed test set

(c) Aleksei Tiulpin, University of Oulu, 2017
"""

from __future__ import print_function

import argparse
import os
import gc
import pickle
import time
import json

from termcolor import colored

from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# import torchvision.transforms as transforms

from torchvision.transforms import v2 as transforms
import torch.utils.data as data
import torch.backends.cudnn as cudnn
from sklearn.metrics import confusion_matrix, mean_squared_error, cohen_kappa_score, f1_score, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from visdom import Visdom

cudnn.benchmark = True

from ouludeepknee.train.dataset import KneeGradingDataset, LimitedRandomSampler, make_fold_split
from ouludeepknee.splits import SPLITS_PATH
from ouludeepknee.cv_protocol import FOLDS_PATH, digest, load_training_protocol, make_training_split
from ouludeepknee.train.train_utils import train_epoch, adjust_learning_rate
from ouludeepknee.train.val_utils import validate_epoch
from ouludeepknee.train.model import KneeNet
from ouludeepknee.train.augmentation import (CenterCrop, CorrectGamma, Jitter, Rotate, CorrectBrightness, CorrectContrast)


SNAPSHOTS_KNEE_GRADING = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '../snapshots_knee_grading'))


def plot_confusion_matrix(cm, class_names, save_path, title='Confusion Matrix'):
    """
    Plots a normalized confusion matrix and saves it to disk.
    """
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm_norm[i, j], '.2f'),
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png',
                        help='Path to folder containing class subfolders 0-4')
    parser.add_argument('--snapshots',  default=SNAPSHOTS_KNEE_GRADING)
    parser.add_argument('--experiment',  default='own_net')
    parser.add_argument('--patch_size', type=int, default=130)
    parser.add_argument('--base_width', type=int, default=32)
    parser.add_argument('--start_val', type=int, default=-1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_drop', type=int, default=20)
    parser.add_argument('--lr_min', type=float, default=1e-5)
    parser.add_argument('--wd', type=float, default=5e-5)
    parser.add_argument('--drop', type=float, default=0.2)
    parser.add_argument('--bs', type=int, default=32)
    parser.add_argument('--val_bs', type=int, default=8)
    parser.add_argument('--n_epoch', type=int, default=40)
    parser.add_argument('--bootstrap', type=int, default=1)
    parser.add_argument('--n_batches', type=int, default=-1)
    parser.add_argument('--n_threads', type=int, default=20)
    parser.add_argument('--use_visdom', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=1,
                        help='CUDA device index for training and evaluation (default: 1)')
    parser.add_argument('--n_folds', type=int, choices=[5], default=5,
                        help='Five frozen folds shared with Joint-KneeOA-Grading')
    args = parser.parse_args()

    # All model and batch .cuda() calls use this device, including validation.
    torch.cuda.set_device(args.gpu)
    print(colored('==> ', 'green') + f'Using cuda:{args.gpu}')

    protocol = load_training_protocol()
    protocol_sha256 = digest(protocol)
    pool_items, test_items = make_training_split(args.data, protocol=protocol)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    if not os.path.isdir(args.snapshots):
        os.mkdir(args.snapshots)

    cur_snapshot = time.strftime('%Y_%m_%d_%H_%M_%S')
    os.mkdir(os.path.join(args.snapshots, cur_snapshot))
    with open(os.path.join(args.snapshots, cur_snapshot, 'args.pkl'), 'wb') as f:
        pickle.dump(args, f)

    # Shared OAI folds with the approved missing-PNG exclusion, independent of cwd.
    print(colored('==> ', 'green') + f'Fixed shared test set: {SPLITS_PATH}')
    print(colored('==> ', 'green') + f'Shared folds: {FOLDS_PATH} ({protocol_sha256})')
    print(colored('==> ', 'yellow') + f"Local excluded knees: {protocol['local_excluded_ids']}")
    with open(os.path.join(args.snapshots, cur_snapshot, 'cv_folds.json'), 'w') as f:
        json.dump(protocol, f, indent=2)
    import hashlib
    with open(os.path.join(args.snapshots, cur_snapshot, 'test_split.json'), 'w') as f:
        json.dump({'source': str(SPLITS_PATH.resolve()),
                   'sha256': hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(),
                   'test_ids': protocol['test_ids'], 'test_knees': len(test_items),
                   'protocol_sha256': protocol_sha256,
                   'source_protocol_sha256': protocol['source_protocol_sha256'],
                   'local_excluded_ids': protocol['local_excluded_ids'],
                   'label_source': protocol['label_source'],
                   'training_validation_knees': len(pool_items)}, f, indent=2)

    # Print test-set sizes per class for transparency
    print(colored('==> ', 'yellow') + '--- Fixed test set (shared across all folds) ---')
    for kl in range(5):
        n_te = sum(1 for _, lbl in test_items if lbl == kl)
        n_po = sum(1 for _, lbl in pool_items if lbl == kl)
        print(colored('==> ', 'yellow') +
              f'  KL {kl}: pool={n_po}, test={n_te}')

    # Estimate channel mean / std on the training set
    # We use a quick sampling from the pool for estimation
    if os.path.isfile(os.path.join(args.snapshots, 'mean_std.npy')):
        tmp = np.load(os.path.join(args.snapshots, 'mean_std.npy'))
        mean_vector, std_vector = tmp
    else:
        transf_tens = transforms.Compose([
            transforms.ToTensor(),
            lambda x: x.float()
        ])

        # Build a quick oversampled list from pool for mean/std estimation
        pool_by_class = {kl: [] for kl in range(5)}
        for item in pool_items:
            pool_by_class[item[1]].append(item)

        pool_cats_length = [len(pool_by_class[kl]) for kl in range(5)]
        oversample_size = int(sum(pool_cats_length) / 5)

        np.random.seed(args.seed)
        init_train_items = []
        for kl in range(5):
            items_kl = np.array(pool_by_class[kl], dtype=object)
            if len(items_kl) > 0:
                chosen_idx = np.random.choice(len(items_kl), size=oversample_size, replace=True)
                init_train_items.extend(items_kl[chosen_idx].tolist())

        train_ds_ms = KneeGradingDataset(init_train_items, transform=transf_tens)
        train_loader_ms = data.DataLoader(train_ds_ms, batch_size=args.bs,
                                          num_workers=args.n_threads)

        mean_vector = np.zeros(1)
        std_vector  = np.zeros(1)

        print(colored('==> ', 'green') + 'Estimating the mean')
        pbar = tqdm(total=len(train_loader_ms))
        for entry in train_loader_ms:
            batch_l = entry[0]
            batch_m = entry[1]
            for j in range(mean_vector.shape[0]):
                mean_vector[j] += (batch_l[:, j, :, :].mean() + batch_m[:, j, :, :].mean()) / 2.
                std_vector[j]  += (batch_l[:, j, :, :].std()  + batch_m[:, j, :, :].std())  / 2.
            pbar.update()
        mean_vector /= len(train_loader_ms)
        std_vector  /= len(train_loader_ms)
        np.save(os.path.join(args.snapshots, 'mean_std.npy'), [mean_vector, std_vector])
        pbar.close()

    print(colored('==> ', 'green') + 'Mean: ', mean_vector)
    print(colored('==> ', 'green') + 'Std: ',  std_vector)

    # Transforms
    normTransform = transforms.Normalize(mean_vector, std_vector)
    patch_transform = transforms.Compose([
        transforms.ToTensor(),
        lambda x: x.float(),
        normTransform,
    ])

    augment_transforms = transforms.Compose([
        CorrectBrightness(0.7, 1.3),
        CorrectContrast(0.7, 1.3),
        CorrectGamma(0.5, 2.5, res=8),
        # transforms.Resize((300, 300)),
        # transforms.ColorJitter(brightness=(0.7, 1.3), contrast=(0.7, 1.3)),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.RandomAffine(2.5, translate=(0.025, 0.025), scale=(1, 1.05)),
        # transforms.RandomInvert(p=0.1),
        # transforms.Grayscale(),
        transforms.ToTensor(), 
        # transforms.GaussianNoise(mean=0.0, sigma=0.01), 
        # transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)
    ])



    # FIXED test loader (built ONCE, shared across all folds)
    test_ds = KneeGradingDataset(test_items, transform=patch_transform)
    test_loader = data.DataLoader(test_ds,
                                  batch_size=args.val_bs,
                                  num_workers=args.n_threads)
    print(colored('==> ', 'yellow') +
          f'Fixed test loader ready: {len(test_ds)} images')

    # Accumulators for cross-validation results
    cv_results = {
        'n_folds': args.n_folds,
        'protocol_sha256': protocol_sha256,
        'source_protocol_sha256': protocol['source_protocol_sha256'],
        'local_excluded_ids': protocol['local_excluded_ids'],
        'label_source': protocol['label_source'],
        'per_fold': [],
        'aggregated': {}
    }
    all_acc = []
    all_f1 = []
    all_kappa = []
    sum_cm = None  # Will be initialized with the first fold's CM

    # 5-FOLD CROSS-VALIDATION LOOP
    time_whole_training = time.time()
    for fold in range(args.n_folds):
        print()
        print(colored('=' * 60, 'cyan'))
        print(colored(f'  FOLD {fold + 1} / {args.n_folds}', 'cyan'))
        print(colored('=' * 60, 'cyan'))
        print()

        # --- Split pool into train / val for this fold ---
        train_items, val_items = make_fold_split(
            pool_items, seed=args.seed, fold=fold, n_folds=args.n_folds, protocol=protocol
        )
        test_paths = {p for p, _ in test_items}
        train_paths = {p for p, _ in train_items}
        val_paths = {p for p, _ in val_items}

        leak_train = train_paths & test_paths
        leak_val = val_paths & test_paths

        assert not leak_train, f"Test leakage into train set: {leak_train}"
        assert not leak_val, f"Test leakage into val set: {leak_val}"

        # Print split sizes per class
        for kl in range(5):
            n_tr = sum(1 for _, lbl in train_items if lbl == kl)
            n_va = sum(1 for _, lbl in val_items   if lbl == kl)
            print(colored('==> ', 'green') +
                  f'  KL {kl}: train={n_tr}, val={n_va}')

        # --- Oversampling: balance classes in the train set ---
        train_by_class = {kl: [] for kl in range(5)}
        for item in train_items:
            train_by_class[item[1]].append(item)

        train_cats_length = [len(train_by_class[kl]) for kl in range(5)]
        oversample_size = int(sum(train_cats_length) / 5)
        print(colored('==> ', 'green') +
              f'Oversample target size per class: {oversample_size}')

        # --- Validation loader (fixed; no oversampling) ---
        val_ds = KneeGradingDataset(val_items, transform=patch_transform)
        val_loader = data.DataLoader(val_ds,
                                     batch_size=args.val_bs,
                                     num_workers=args.n_threads)

        print(colored('==> ', 'blue') + 'Initialized the loaders....')

        # --- Network, optimizer, criterion ---
        net = KneeNet(args.base_width, args.drop, True).cuda()
        optimizer = optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
        criterion = F.cross_entropy
        cur_lr = args.lr

        # Visdom
        if args.use_visdom:
            vis = Visdom()
        else:
            vis = None
        win = None
        win_metrics = None

        train_losses = []
        val_losses   = []
        val_mse      = []
        val_kappa    = []
        val_acc      = []

        best_kappa = -1
        prev_model = None

        train_started = time.time()

        # --- Training loop for this fold ---
        for epoch in range(args.n_epoch):

            # Per-epoch oversampling: re-sample from each class
            np.random.seed(args.seed + epoch + fold * 1000)
            epoch_train_items = []
            for kl in range(5):
                items_kl = np.array(train_by_class[kl], dtype=object)
                if len(items_kl) == 0:
                    continue
                chosen_idx = np.random.choice(
                    len(items_kl),
                    size=oversample_size * args.bootstrap,
                    replace=True
                )
                epoch_train_items.extend(items_kl[chosen_idx].tolist())

            # Shuffle the combined oversampled list
            np.random.shuffle(epoch_train_items)

            train_ds = KneeGradingDataset(epoch_train_items, transform=patch_transform, augment=augment_transforms)

            N_batches = None
            if args.n_batches > 0:
                N_batches = args.n_batches

            if N_batches is not None:
                train_loader = data.DataLoader(
                    train_ds, batch_size=args.bs,
                    num_workers=args.n_threads,
                    sampler=LimitedRandomSampler(train_ds, N_batches, args.bs)
                )
            else:
                train_loader = data.DataLoader(
                    train_ds,
                    batch_size=args.bs,
                    num_workers=args.n_threads,
                    shuffle=True
                )

            print(colored('==> ', 'blue') +
                  f'[Fold {fold+1}] Epoch: {epoch + 1}, {cur_snapshot}')
            optimizer, cur_lr = adjust_learning_rate(optimizer, epoch + 1, args)
            print(colored('==> ', 'red') + 'LR:', cur_lr)

            start = time.time()
            train_loss = train_epoch(epoch, net, optimizer, train_loader, criterion, args.n_epoch)
            epoch_time = np.round(time.time() - start, 4)
            print(colored('==> ', 'green') +
                  'Epoch training time: {} s.'.format(epoch_time))

            if epoch >= args.start_val:
                start = time.time()
                val_loss, probs, truth, _ = validate_epoch(net, val_loader, criterion)

                preds = probs.argmax(1)
                cm    = confusion_matrix(truth, preds)
                kappa = np.round(cohen_kappa_score(truth, preds, weights="quadratic"), 4)
                acc   = np.round(np.mean(cm.diagonal().astype(float) / cm.sum(axis=1)), 4)
                mse   = np.round(mean_squared_error(truth, preds), 4)
                val_time = np.round(time.time() - start, 4)

                print(colored('==> ', 'green') + 'Kappa:', kappa)
                print(colored('==> ', 'green') + 'Avg. class accuracy', acc)
                print(colored('==> ', 'green') + 'MSE', mse)
                print(colored('==> ', 'green') + 'Val loss:', val_loss)
                print(colored('==> ', 'green') +
                      'Epoch val time: {} s.'.format(val_time))

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                val_mse.append(mse)
                val_acc.append(acc)
                val_kappa.append(kappa)

            # Visdom visualisation
            if epoch > args.start_val + 1 and args.use_visdom:
                if win is None:
                    win = vis.line(
                        X=np.column_stack((np.arange(epoch, epoch + 2),
                                          np.arange(epoch, epoch + 2))),
                        Y=np.column_stack((np.array(train_losses[-2:]),
                                          np.array(val_losses[-2:]))),
                        opts=dict(
                            title='[{}][Fold {}]\nTrain / val loss [{}]'.format(
                                args.experiment, fold + 1, cur_snapshot),
                            legend=['Train', 'Validation'])
                    )
                else:
                    vis.line(
                        X=np.column_stack((np.arange(epoch, epoch + 2),
                                          np.arange(epoch, epoch + 2))),
                        Y=np.column_stack((np.array(train_losses[-2:]),
                                          np.array(val_losses[-2:]))),
                        win=win,
                        update='append'
                    )

                if win_metrics is None:
                    win_metrics = vis.line(
                        X=np.column_stack((np.arange(epoch, epoch + 2),) * 3),
                        Y=np.column_stack((1 - np.array(val_mse[-2:]),
                                           np.array(val_kappa[-2:]),
                                           np.array(val_acc[-2:]))),
                        opts=dict(
                            title='[{}][Fold {}]\nMetrics[{}]'.format(
                                args.experiment, fold + 1, cur_snapshot),
                            legend=['1-MSE', 'Kappa', 'Accuracy'])
                    )
                else:
                    vis.line(
                        X=np.column_stack((np.arange(epoch, epoch + 2),) * 3),
                        Y=np.column_stack((1 - np.array(val_mse[-2:]),
                                           np.array(val_kappa[-2:]),
                                           np.array(val_acc[-2:]))),
                        win=win_metrics,
                        update='append'
                    )

            # Save logs
            np.save(os.path.join(args.snapshots, cur_snapshot,
                                 f'fold_{fold+1}_logs.npy'),
                    [train_losses, val_losses, val_mse, val_acc, val_kappa])

            if epoch >= args.start_val:
                cur_snapshot_name = os.path.join(
                    args.snapshots, cur_snapshot,
                    f'fold_{fold+1}_epoch_{epoch + 1}.pth')
                if prev_model is None:
                    torch.save(net.state_dict(), cur_snapshot_name)
                    prev_model = cur_snapshot_name
                    best_kappa = kappa
                else:
                    if kappa > best_kappa:
                        os.remove(prev_model)
                        best_kappa = kappa
                        print('Saved snapshot:', cur_snapshot_name)
                        torch.save(net.state_dict(), cur_snapshot_name)
                        prev_model = cur_snapshot_name

            gc.collect()

        print(colored('==> ', 'cyan') +
              f'Fold {fold+1} training took: {time.time() - train_started:.2f} seconds')

        # --- After training: load best model and evaluate on FIXED TEST SET ---
        print(colored('==> ', 'yellow') +
              f'Evaluating fold {fold+1} best model on the fixed test set...')

        best_model_path = os.path.join(args.snapshots, cur_snapshot,
                                       f'fold_{fold+1}_best.pth')

        # The best model is currently stored in prev_model (last saved snapshot)
        # We save a dedicated "best" copy for this fold
        best_state = torch.load(prev_model)
        torch.save(best_state, best_model_path)
        net.load_state_dict(best_state)

        test_loss, test_probs, test_truth, _ = validate_epoch(net, test_loader, criterion)
        test_preds = test_probs.argmax(1)
        test_cm    = confusion_matrix(test_truth, test_preds)
        test_kappa = np.round(cohen_kappa_score(test_truth, test_preds, weights="quadratic"), 4)
        test_acc   = np.round(np.mean(test_cm.diagonal().astype(float) / test_cm.sum(axis=1)), 4)
        test_f1    = np.round(f1_score(test_truth, test_preds, average='macro'), 4)

        print(colored('==> ', 'yellow') +
              f'Fold {fold+1} | Test Accuracy: {test_acc}')
        print(colored('==> ', 'yellow') +
              f'Fold {fold+1} | Test F1 (macro): {test_f1}')
        print(colored('==> ', 'yellow') +
              f'Fold {fold+1} | Test Kappa: {test_kappa}')
        print(colored('==> ', 'yellow') +
              f'Fold {fold+1} | Test Loss: {test_loss}')
        print(colored('==> ', 'yellow') +
              f'Fold {fold+1} | Confusion Matrix:\n{test_cm}')

        # Store per-fold results
        fold_result = {
            'fold': fold + 1,
            'accuracy': float(test_acc),
            'f1_macro': float(test_f1),
            'kappa': float(test_kappa),
            'test_loss': float(test_loss),
            'confusion_matrix_raw': test_cm.tolist()
        }
        cv_results['per_fold'].append(fold_result)

        all_acc.append(test_acc)
        all_f1.append(test_f1)
        all_kappa.append(test_kappa)

        # Accumulate raw confusion matrix
        if sum_cm is None:
            sum_cm = test_cm.astype(np.float64).copy()
        else:
            sum_cm += test_cm.astype(np.float64)

        # Save individual fold confusion matrix plot
        fold_cm_path = os.path.join(args.snapshots, cur_snapshot,
                                    f'confusion_matrix_fold_{fold+1}.png')
        plot_confusion_matrix(test_cm, class_names=['0', '1', '2', '3', '4'],
                              save_path=fold_cm_path,
                              title=f'Fold {fold+1} Confusion Matrix')

        gc.collect()

    # AGGREGATE RESULTS ACROSS ALL FOLDS
    all_acc = np.array(all_acc)
    all_f1 = np.array(all_f1)
    all_kappa = np.array(all_kappa)

    mean_acc, std_acc = np.round(np.mean(all_acc), 4), np.round(np.std(all_acc), 4)
    mean_f1, std_f1   = np.round(np.mean(all_f1), 4), np.round(np.std(all_f1), 4)
    mean_kappa, std_kappa = np.round(np.mean(all_kappa), 4), np.round(np.std(all_kappa), 4)

    # Normalize the summed confusion matrix
    sum_cm_normalized = sum_cm.astype('float') / sum_cm.sum(axis=1, keepdims=True)

    cv_results['aggregated'] = {
        'accuracy_mean': float(mean_acc),
        'accuracy_std': float(std_acc),
        'f1_macro_mean': float(mean_f1),
        'f1_macro_std': float(std_f1),
        'kappa_mean': float(mean_kappa),
        'kappa_std': float(std_kappa)
    }
    cv_results['confusion_matrix_summed_raw'] = sum_cm.astype(np.int64).tolist()
    cv_results['confusion_matrix_summed_normalized'] = np.round(sum_cm_normalized, 4).tolist()

    print()
    print(colored('=' * 60, 'cyan'))
    print(colored('  5-FOLD CROSS-VALIDATION RESULTS', 'cyan'))
    print(colored('=' * 60, 'cyan'))
    print()
    print(colored('Per-fold results:', 'yellow'))
    for fr in cv_results['per_fold']:
        print(f"  Fold {fr['fold']}: Acc={fr['accuracy']:.4f}, "
              f"F1={fr['f1_macro']:.4f}, Kappa={fr['kappa']:.4f}")
    print()
    print(colored('Aggregated (mean ± std):', 'yellow'))
    print(f"  Accuracy: {mean_acc} ± {std_acc}")
    print(f"  F1 (macro): {mean_f1} ± {std_f1}")
    print(f"  Kappa: {mean_kappa} ± {std_kappa}")
    print()
    print(colored('Summed Confusion Matrix (raw):', 'yellow'))
    print(sum_cm.astype(np.int64))
    print()
    print(colored('Summed Confusion Matrix (normalized):', 'yellow'))
    print(np.round(sum_cm_normalized, 4))

    # Save results
    # Save JSON
    json_path = os.path.join(args.snapshots, cur_snapshot, 'cv_results.json')
    with open(json_path, 'w') as f:
        json.dump(cv_results, f, indent=2)
    print(colored('==> ', 'green') + f'Saved cv_results.json to {json_path}')

    # Save summed confusion matrix plot
    cm_path = os.path.join(args.snapshots, cur_snapshot, 'confusion_matrix.png')
    plot_confusion_matrix(sum_cm.astype(np.int64),
                          class_names=['0', '1', '2', '3', '4'],
                          save_path=cm_path,
                          title='Aggregated Confusion Matrix (5 folds)')
    print(colored('==> ', 'green') + f'Saved confusion_matrix.png to {cm_path}')

    # Also save numpy backup
    np.save(os.path.join(args.snapshots, cur_snapshot, 'cv_results.npy'), cv_results)

    print()
    print( f' training total took: {time.time() - time_whole_training:.2f} seconds')
    print(colored('==> ', 'cyan') + 'All done!')