from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score
from termcolor import colored
import os
from oarsigrading.kvs import GlobalKVS
from tqdm import tqdm
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def observed_targets(y_true, y_pred):
    """Exclude unobserved targets while retaining their knees in the test cohort."""
    valid = np.isfinite(y_true) & (y_true >= 0)
    return y_true[valid], y_pred[valid]


def compute_metrics(val_gt, val_pred, no_kl=False, kl_only=False):
    kappas = []
    acc = []
    for task_id in range(val_gt.shape[1]):
        y_true, y_pred = observed_targets(val_gt[:, task_id], val_pred[:, task_id])
        kappas.append(cohen_kappa_score(y_true, y_pred, weights='quadratic') if len(y_true) else np.nan)
        acc.append(balanced_accuracy_score(y_true, y_pred) if len(y_true) else np.nan)

    res = {}
    ind = 0
    if kl_only:
        features = ['kl']
    else:
        features = ['kl', 'ostl', 'osfl', 'jsl', 'ostm', 'osfm', 'jsm']

    for feature in features:
        if no_kl and feature == 'kl':
            continue
        res[f"kappa_{feature}"] = kappas[ind]
        res[f"acc_{feature}"] = acc[ind]
        ind += 1

    print(colored('==> ', 'green') + f' Kappas:')
    for k in res:
        if 'kappa' in k:
            print(colored('==> ', 'red') + f'{k} : {res[k]:.4f}')
    print(colored('==> ', 'green') + f' Balanced Accuracy:')
    for k in res:
        if 'acc' in k:
            print(colored('==> ', 'red') + f'{k} : {res[k]:.4f}')

    return res


def log_metrics(boardlogger, train_loss, val_loss, val_gt, val_pred):
    kvs = GlobalKVS()
    res = {
        'epoch': kvs['cur_epoch'],
        'val_loss': val_loss
    }
    print(colored('==> ', 'green') + f'Train loss: {train_loss:.4f} / Val loss: {val_loss:.4f}')

    res.update(compute_metrics(val_gt, val_pred, no_kl=kvs['args'].no_kl,
                               kl_only=getattr(kvs['args'], 'kl_only', False)))

    boardlogger.add_scalars('Losses', {'train': train_loss, 'val': val_loss}, kvs['cur_epoch'])
    boardlogger.add_scalars('Metrics', {metric: res[metric] for metric in res if metric.startswith('kappa')},
                            kvs['cur_epoch'])

    kvs.update(f'losses_fold_[{kvs["cur_fold"]}]', {'epoch': kvs['cur_epoch'],
                                                    'train_loss': train_loss,
                                                    'val_loss': val_loss})

    kvs.update(f'val_metrics_fold_[{kvs["cur_fold"]}]', res)

    kvs.save_pkl(os.path.join(kvs['args'].snapshots, kvs['snapshot_name'], 'session.pkl'))


def bootstrap_ci(metric, y, preds, n_bootstrap, seed=12345, stratified=True, alpha=95):
    """
    Parameters
    ----------
    metric : fucntion
        Metric to compute, e.g. AUC for ROC curve or AP for PR curve
    y : numpy.array
        Ground truth
    preds : numpy.array
        Predictions
    n_bootstrap:
        Number of bootstrap samples to draw
    seed : int
        Random seed
    stratified : bool
        Whether to do a stratified bootstrapping
    alpha : float
        Confidence intervals width
    """

    np.random.seed(seed)
    metric_vals = []
    classes = np.unique(y)
    inds = []
    for cls in classes:
        inds.append(np.where(y == cls)[0])

    for _ in tqdm(range(n_bootstrap), total=n_bootstrap, desc='Bootstrap:'):
        if stratified:
            ind_bs = []
            for ind_cur in inds:
                ind_bs.append(np.random.choice(ind_cur, ind_cur.shape[0]))
            ind = np.hstack(ind_bs)
        else:
            ind = np.random.choice(y.shape[0], y.shape[0])

        m = metric(y[ind], preds[ind])
        if m is not None:
            metric_vals.append(m)

    metric_val = metric(y, preds)
    ci_l = np.percentile(metric_vals, (100 - alpha) // 2)
    ci_h = np.percentile(metric_vals, alpha + (100 - alpha) // 2)

    return metric_val, ci_l, ci_h


def plot_confusion(y_gt, y_pred, save_name, name, show=False, font=16):
    y_gt, y_pred = observed_targets(y_gt, y_pred)
    if not len(y_gt):
        return
    matplotlib.rcParams.update({"font.size": font})
    plt.figure(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_gt,
        y_pred,
        normalize="true",
        cmap=plt.cm.Blues,
        values_format=".2f",
    )
    title = os.path.basename(save_name).replace("_", " ").replace(".png", "")
    plt.title(f"{name.upper()}")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_name), exist_ok=True)
    plt.savefig(save_name, bbox_inches="tight")
    if not show:
        plt.close()
    else:
        plt.show()
