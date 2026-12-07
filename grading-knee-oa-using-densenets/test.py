#!/usr/bin/env python
# coding: utf-8

# #1. Import modules

# In[ ]:


from torchvision.transforms import v2 as transforms
from torchvision import datasets
from pathlib import Path
from split_data import image_subset, load_split_ids
import numpy as np
import PIL
import torch
import torch.nn as nn
import torchvision.datasets as dset

import torch.utils.data
import torchvision


# #2. Set main parameters 

# In[ ]:


n_classes = 5
batch_size = 64
frame_size = (224, 224)
# dataset_dir = '/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/test'
train_dataset_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/train" #'dataset/train'
valid_dataset_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/val"
test_not_used_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/test"

# choose torch device
if torch.cuda.is_available():
    device = 'cuda:1'
else:
    device = 'cpu'


# #2.1. Choose architecture and model checkpoint

# In[ ]:


import custom_models

base_checkpoints_dir = '/usagers3/sigha/grading-knee-oa-using-densenets/output/densenet161_model42'
n_folds = 5


def my_custom_model_fold(fold_id):
    cnn_model = custom_models.densenet161_model(num_class=n_classes)
    checkpoint_path = base_checkpoints_dir + '/fold_' + str(fold_id) + '/best_model.ckpt'
    cnn_model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device(device)))
    return cnn_model


# #3. Prepare dataset

# In[ ]:


from torch.utils.data.sampler import SequentialSampler

transforms_to_test = transforms.Compose([
              transforms.Resize(frame_size), 
              transforms.ToTensor(),
              transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))])

# Every fold is evaluated on the same held-out test IDs from splits.json.
splits_path = Path(__file__).resolve().with_name("splits.json")
split_ids = load_split_ids(splits_path)
test_ids = split_ids["test"]
dataset_paths = (train_dataset_path, valid_dataset_path, test_not_used_path)
test_dataset = image_subset(dataset_paths, test_ids, transforms_to_test, "test")

test_idx = list(range(len(test_dataset)))
test_sampler = SequentialSampler(test_idx)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler)


# #4. Evaluate on all 5 folds

# In[ ]:


import utils
import sklearn.metrics as metrics
from sklearn.metrics import confusion_matrix

fold_accuracies = []
fold_precisions = []
fold_recalls = []
fold_f1_scores = []
fold_kappas = []
fold_per_class_precision = []
fold_per_class_recall = []
fold_per_class_fscore = []
fold_per_class_accuracy = []
fold_confusion_matrices = []
fold_raw_predictions_list = []
fold_predictions_list = []
fold_ground_truth_list = []

for fold_id in range(n_folds):
    print("\n===== Evaluating Fold " + str(fold_id + 1) + "/" + str(n_folds) + " =====")

    cnn_model = my_custom_model_fold(fold_id)
    cnn_model.type(torch.FloatTensor)

    if fold_id == 0:
        total_params = sum(p.numel() for p in cnn_model.parameters())
        total_trainable_params = sum(p.numel() for p in cnn_model.parameters() if p.requires_grad)
        print("parameters number: ", total_params)
        print("trainable parameters number: ", total_trainable_params)

    with torch.no_grad():
        print("compute accuracy...")
        test_accuracy, predictions, ground_truth, raw_predictions = utils.compute_accuracy(cnn_model, test_loader)
        print("test accuracy:", test_accuracy)

    # Store predictions for ROC
    fold_predictions_list.append(predictions)
    fold_raw_predictions_list.append(raw_predictions)
    fold_ground_truth_list.append(ground_truth)

    # Compute per-fold metrics
    precision = metrics.precision_score(ground_truth, predictions, average='weighted')
    recall = metrics.recall_score(ground_truth, predictions, average='weighted')
    accuracy = metrics.accuracy_score(ground_truth, predictions)
    f1_score = metrics.f1_score(ground_truth, predictions, average='weighted')
    # Match the quadratic-weighted kappa used by Joint-KneeOA-Grading.
    kappa = metrics.cohen_kappa_score(ground_truth, predictions, weights="quadratic")

    fold_accuracies.append(accuracy)
    fold_precisions.append(precision)
    fold_recalls.append(recall)
    fold_f1_scores.append(f1_score)
    fold_kappas.append(kappa)

    # Per-class precision, recall, fscore, support
    p, r, f, s = metrics.precision_recall_fscore_support(ground_truth, predictions)
    fold_per_class_precision.append(p)
    fold_per_class_recall.append(r)
    fold_per_class_fscore.append(f)

    # Per-class accuracy from confusion matrix diagonal
    cm_fold = confusion_matrix(ground_truth, predictions)
    fold_confusion_matrices.append(cm_fold)
    cm_norm = cm_fold.astype('float') / cm_fold.sum(axis=1)[:, np.newaxis]
    fold_per_class_accuracy.append(cm_norm.diagonal())

    print("  precision: %.4f, recall: %.4f, accuracy: %.4f, f1: %.4f, quadratic-weighted kappa (%%): %.4f" %
          (precision * 100, recall * 100, accuracy * 100, f1_score * 100, kappa * 100))


# #5. Aggregated metrics (mean ± std)

# In[ ]:


fold_accuracies = np.array(fold_accuracies)
fold_precisions = np.array(fold_precisions)
fold_recalls = np.array(fold_recalls)
fold_f1_scores = np.array(fold_f1_scores)
fold_kappas = np.array(fold_kappas)
fold_per_class_precision = np.array(fold_per_class_precision)
fold_per_class_recall = np.array(fold_per_class_recall)
fold_per_class_fscore = np.array(fold_per_class_fscore)
fold_per_class_accuracy = np.array(fold_per_class_accuracy)

print("\n===== Aggregated Metrics (mean ± std over " + str(n_folds) + " folds) =====")
print("Accuracy:              %.2f ± %.2f" % (fold_accuracies.mean() * 100, fold_accuracies.std() * 100))
print("Weighted Precision:    %.2f ± %.2f" % (fold_precisions.mean() * 100, fold_precisions.std() * 100))
print("Weighted Recall:       %.2f ± %.2f" % (fold_recalls.mean() * 100, fold_recalls.std() * 100))
print("Weighted F1-score:     %.2f ± %.2f" % (fold_f1_scores.mean() * 100, fold_f1_scores.std() * 100))
print("Quadratic Kappa (%%):   %.2f ± %.2f" % (fold_kappas.mean() * 100, fold_kappas.std() * 100))

print("\nPer-class Precision (mean ± std):")
for i in range(n_classes):
    print("  Grade %d: %.2f ± %.2f" % (i, fold_per_class_precision[:, i].mean() * 100, fold_per_class_precision[:, i].std() * 100))

print("\nPer-class Recall (mean ± std):")
for i in range(n_classes):
    print("  Grade %d: %.2f ± %.2f" % (i, fold_per_class_recall[:, i].mean() * 100, fold_per_class_recall[:, i].std() * 100))

print("\nPer-class F1-score (mean ± std):")
for i in range(n_classes):
    print("  Grade %d: %.2f ± %.2f" % (i, fold_per_class_fscore[:, i].mean() * 100, fold_per_class_fscore[:, i].std() * 100))

print("\nPer-class Balanced Accuracy (mean ± std):")
for i in range(n_classes):
    print("  Grade %d: %.2f ± %.2f" % (i, fold_per_class_accuracy[:, i].mean() * 100, fold_per_class_accuracy[:, i].std() * 100))


# #6. Tabular display of per-fold and mean metrics

# In[ ]:


from tabulate import tabulate

print("\n===== Per-Fold Metrics Table =====")
headers = ['Fold', 'Accuracy', 'Precision', 'Recall', 'F1', 'Quadratic Kappa (%)']
table = []
for i in range(n_folds):
    table.append([
        str(i + 1),
        "%.2f" % (fold_accuracies[i] * 100),
        "%.2f" % (fold_precisions[i] * 100),
        "%.2f" % (fold_recalls[i] * 100),
        "%.2f" % (fold_f1_scores[i] * 100),
        "%.2f" % (fold_kappas[i] * 100),
    ])
table.append([
    'Mean ± Std',
    "%.2f ± %.2f" % (fold_accuracies.mean() * 100, fold_accuracies.std() * 100),
    "%.2f ± %.2f" % (fold_precisions.mean() * 100, fold_precisions.std() * 100),
    "%.2f ± %.2f" % (fold_recalls.mean() * 100, fold_recalls.std() * 100),
    "%.2f ± %.2f" % (fold_f1_scores.mean() * 100, fold_f1_scores.std() * 100),
    "%.2f ± %.2f" % (fold_kappas.mean() * 100, fold_kappas.std() * 100),
])
print(tabulate(table, headers=headers, tablefmt='orgtbl'))

print("\n===== Per-Class Metrics (mean ± std) =====")
pc_headers = ['Grade', 'Precision', 'Recall', 'F1-score', 'Accuracy']
pc_table = []
for i in range(n_classes):
    pc_table.append([
        str(i),
        "%.2f ± %.2f" % (fold_per_class_precision[:, i].mean() * 100, fold_per_class_precision[:, i].std() * 100),
        "%.2f ± %.2f" % (fold_per_class_recall[:, i].mean() * 100, fold_per_class_recall[:, i].std() * 100),
        "%.2f ± %.2f" % (fold_per_class_fscore[:, i].mean() * 100, fold_per_class_fscore[:, i].std() * 100),
        "%.2f ± %.2f" % (fold_per_class_accuracy[:, i].mean() * 100, fold_per_class_accuracy[:, i].std() * 100),
    ])
print(tabulate(pc_table, headers=pc_headers, tablefmt='orgtbl'))


# #7. Aggregated confusion matrix (sum of all folds, then normalize)

# In[ ]:


import matplotlib.pyplot as plt

# Sum all 5 confusion matrices
cm_sum = np.sum(fold_confusion_matrices, axis=0)

def plot_confusion_matrix_from_cm(cm, classes, normalize=True, title=None, cmap=plt.cm.Greens):
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_display, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm_display.shape[1]),
           yticks=np.arange(cm_display.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label',
           xlabel='Predicted label')

    ax.set_title(title, fontsize=16, pad=10, loc='center')

    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", fontsize=15)
    plt.setp(ax.get_yticklabels(), fontsize=15)

    ax.tick_params(axis='both', labelsize=15)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)

    fmt = '.2f' if normalize else 'd'
    thresh = cm_display.max() / 2.
    for i in range(cm_display.shape[0]):
        for j in range(cm_display.shape[1]):
            ax.text(j, i, format(cm_display[i, j], fmt),
                    ha="center", va="center", fontsize=9,
                    color="white" if cm_display[i, j] > thresh else "black")
    for text in ax.texts:
        text.set_fontsize(16)

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
    })
    fig.tight_layout()
    return ax

# Plot unnormalized summed confusion matrix
ax = plot_confusion_matrix_from_cm(
    cm_sum, classes=["0", "1", "2", "3", "4"],
    normalize=False,
    title='Summed Confusion Matrix (5 folds, unnormalized)'
)
ax.figure.savefig(Path(base_checkpoints_dir) / 'confusion_matrix.png', dpi=300, bbox_inches='tight')

# Plot normalized summed confusion matrix
ax = plot_confusion_matrix_from_cm(
    cm_sum, classes=["0", "1", "2", "3", "4"],
    normalize=True,
    title='Normalized Confusion Matrix (summed over 5 folds)'
)
ax.figure.savefig(Path(base_checkpoints_dir) / 'confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')


# #8. Original per-fold confusion matrices

# In[ ]:


for fold_id in range(n_folds):
    plot_confusion_matrix_from_cm(
        fold_confusion_matrices[fold_id],
        classes=["0", "1", "2", "3", "4"],
        normalize=True,
        title='Fold ' + str(fold_id + 1) + ' - Normalized Confusion Matrix'
    )


# #9. ROC curves - overlay all 5 folds with mean

# In[ ]:


from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

_colors = ['purple', 'green', 'blue', 'red', 'orange']
mean_fpr = np.linspace(0, 1, 100)

plt.rcParams['figure.figsize'] = [9, 5]
plt.rcParams.update({'font.size': 15})

# Collect per-fold per-class tpr interpolated at mean_fpr
all_tprs = {c: [] for c in range(n_classes)}
all_aucs = {c: [] for c in range(n_classes)}

for fold_id in range(n_folds):
    raw_preds = np.array(fold_raw_predictions_list[fold_id])
    gt = fold_ground_truth_list[fold_id]

    y_test = label_binarize(gt, classes=list(range(n_classes)), neg_label=0, pos_label=1, sparse_output=False)

    for c in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test[:, c], raw_preds[:, c])
        roc_auc_val = auc(fpr, tpr)
        all_aucs[c].append(roc_auc_val)

        tpr_interp = np.interp(mean_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        all_tprs[c].append(tpr_interp)

        # Plot each fold with low alpha
        plt.plot(fpr, tpr, color=_colors[c], alpha=0.2, lw=1)

# Plot mean ROC for each class
for c in range(n_classes):
    mean_tpr = np.mean(all_tprs[c], axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(all_aucs[c])
    std_auc = np.std(all_aucs[c])

    plt.plot(mean_fpr, mean_tpr, color=_colors[c],
             label='Grade %d (AUC = %.2f ± %.2f)' % (c, mean_auc, std_auc),
             lw=2)

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([-0.02, 1.02])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves (5 folds, mean ± std AUCs)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

plt.show()
