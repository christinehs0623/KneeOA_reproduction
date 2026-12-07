

import matplotlib.pyplot as plt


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

    fmt = '.2f'# if normalize else 'd'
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

# # Plot unnormalized summed confusion matrix
# plot_confusion_matrix_from_cm(
#     cm_sum, classes=["0", "1", "2", "3", "4"],
#     normalize=False,
#     title='Summed Confusion Matrix (5 folds, unnormalized)'
# )

import numpy as np

# cm_sum = np.array()
cm_normalized = np.array([
    [0.64, 0.36, 0.00, 0.00],
    [0.24, 0.74, 0.01, 0.01],
    [0.05, 0.74, 0.08, 0.14],
    [0.00, 0.45, 0.16, 0.39],
])

# Plot normalized summed confusion matrix
plot_confusion_matrix_from_cm(
    cm_normalized, classes=["0", "1", "2", "3",] , #"4"
    normalize=False,
    title='Normalized Confusion Matrix (summed over 5 folds)'
)


fig = plt.gcf()
fig.savefig(
    "normalized_confusion_matrix.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

