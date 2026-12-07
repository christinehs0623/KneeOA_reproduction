# @Time    : 2024/06/01 21:09
# @Author  : Yang Xionghui
# @File    : test.py
# @Software: PyCharm

import torch
import torch.nn as nn
import os, sys, pdb
import argparse
import torchvision
from sklearn.metrics import classification_report,confusion_matrix,cohen_kappa_score,f1_score
import pandas as pd
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
# from Cpyramid_vig import Cpvig_ti_224_gelu
def build_cof_mat(num, poly_num=2):
    assert num > 2, "num should bigger than 2"
    cof_mat = np.zeros((num, num), dtype=np.float32)
    for i in range(0, num):
        for j in range(0, num):
            cof_mat[i, j] = np.power(np.absolute(i-j), poly_num)

    return cof_mat
def ordinal_mse(confusion_matrix, poly_num=2):
    category_num = confusion_matrix.shape[0]
    cof_mat = build_cof_mat(category_num, poly_num=poly_num)

    err_mat = np.multiply(confusion_matrix, cof_mat)
    mse_val = np.sum(err_mat) * 1.0 / np.sum(confusion_matrix)

    return mse_val

class ConfusionMatrix(object):
    def __init__(self, args,labels):
        self.matrix = None # 初始化混淆矩阵，元素都为0
        self.args = args
        self.labels = labels  # 类别标签
        # self.save_txt = os.path.join(os.path.dirname(os.path.dirname(args.best_model_path)), "1.txt")
        self.save_txt = os.path.join(os.path.join(args.log_directory, args.log_name), "1.txt")
        self.df = None #用于打印计算的各项指标
        self.accuracy = 0 #当前的准确率
        self.kappa = 0 #当前的kappa值
        self.f1 = 0 #当前的F1值

    def summary(self,labels_all,preds_all):  # 计算指标函数
        # 假设labels_all是真实标签，preds_all是预测结果
        self.matrix = confusion_matrix(labels_all, preds_all)
        report = classification_report(labels_all, preds_all, output_dict=True,zero_division=0)
        self.kappa = cohen_kappa_score(labels_all, preds_all, weights="quadratic")
        self.f1 = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
        self.df = pd.DataFrame(report).transpose()
        self.accuracy = self.df.loc['accuracy', 'precision']
        mse = ordinal_mse(self.matrix, poly_num=2)
        return self.matrix,mse

    # def plot(self,normalize=False,title=None,cmap=plt.cm.Blues):
    #     """
    #     This function prints and plots the confusion matrix.
    #     Normalization can be applied by setting `normalize=True`.
    #     """
    #     #显示DataFrame
    #     # print(self.df)
    #     #self.accuracy = self.df.loc['accuracy', 'precision']
    #     # print("the model accuracy is : ", self.accuracy)
    #     print("the model kappa is: ", self.kappa)
    #     f = open(self.save_txt, mode="w")
    #     f.write(str(self.df.to_string()) + '\n\n\n')


    #     classes=self.labels
    #     if not title:
    #         if normalize:
    #             title = 'Normalized confusion matrix'
    #         else:
    #             title = 'Confusion matrix, without normalization'
                
    #     # Compute confusion matrix
    #     cm = self.matrix
    #     # Only use the labels that appear in the data
    #     #classes = classes[unique_labels(y_true, y_pred)]
    #     if normalize:
    #         cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    #     fig, ax = plt.subplots()
    #     im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    #     ax.figure.colorbar(im, ax=ax)
    #     # We want to show all ticks...
    #     ax.set(xticks=np.arange(cm.shape[1]),
    #         yticks=np.arange(cm.shape[0]),
    #         # ... and label them with the respective list entries
    #         xticklabels=classes, yticklabels=classes,
    #         title=title,
    #         ylabel='True label',
    #         xlabel='Predicted label')
    #     # Rotate the tick labels and set their alignment.
    #     plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
    #             rotation_mode="anchor")
    #     # Loop over data dimensions and create text annotations.
    #     fmt = '.2f' if normalize else 'd'
    #     thresh = cm.max() / 2.
    #     for i in range(cm.shape[0]):
    #         for j in range(cm.shape[1]):
    #             ax.text(j, i, format(cm[i, j], fmt),
    #                     ha="center", va="center",
    #                     color="white" if cm[i, j] > thresh else "black")
    #     fig.tight_layout()
    #     plt.title('Confusion matrix (acc=' + str(self.accuracy) + ')')
    #     plt.savefig(os.path.join(os.path.join(self.args.log_directory, self.args.log_name), 'matrix_{}.png'.format(self.accuracy)), format='png')
    #     plt.close()
    
    def plot(self, title='Normalized Confusion Matrix', cmap=plt.cm.Blues):
        """
        Plot a normalized confusion matrix where each row sums to 1.
        Each cell displays:
            normalized_value
            (raw_count)
        """

        print("the model kappa is: ", self.kappa)

        with open(self.save_txt, mode="w") as f:
            f.write(str(self.df.to_string()) + '\n\n\n')

        classes = self.labels

        # Raw confusion matrix
        cm_counts = self.matrix.astype(np.int32)

        # Row-normalized confusion matrix
        cm = cm_counts.astype(np.float32)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid division by zero
        cm = cm / row_sums

        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=classes,
            yticklabels=classes,
            title=title,
            ylabel='True label',
            xlabel='Predicted label'
        )

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right",
            rotation_mode="anchor"
        )

        # Add normalized values and raw counts
        thresh = cm.max() / 2.0

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black"
                )

        fig.tight_layout()

        plt.title(
            f'Normalized Confusion Matrix\nAcc={self.accuracy:.4f}, Kappa={self.kappa:.4f}'
        )

        plt.savefig(
            os.path.join(
                self.args.log_directory,
                self.args.log_name,
                f'matrix_{self.accuracy:.4f}.png'
            ),
            dpi=300,
            bbox_inches='tight',
            format='png'
        )

        plt.close()
    
    def plot_raw_counts(self, title='Confusion Matrix (Raw Counts)', cmap=plt.cm.Blues):
        """
        Plot confusion matrix with raw integer counts (not normalized).
        """
        print("the model kappa is: ", self.kappa)
        print("the model F1 (weighted) is: ", self.f1)

        with open(self.save_txt, mode="w") as f:
            f.write(str(self.df.to_string()) + '\n\n\n')

        classes = self.labels

        cm_counts = self.matrix.astype(np.int32)

        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(cm_counts, interpolation='nearest', cmap=cmap)
        ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(cm_counts.shape[1]),
            yticks=np.arange(cm_counts.shape[0]),
            xticklabels=classes,
            yticklabels=classes,
            title=title,
            ylabel='True label',
            xlabel='Predicted label'
        )

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right",
            rotation_mode="anchor"
        )

        thresh = cm_counts.max() / 2.0

        for i in range(cm_counts.shape[0]):
            for j in range(cm_counts.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm_counts[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if cm_counts[i, j] > thresh else "black"
                )

        fig.tight_layout()

        plt.title(
            f'Confusion Matrix (Raw Counts)\nAcc={self.accuracy:.4f}, Kappa={self.kappa:.4f}, F1={self.f1:.4f}'
        )

        plt.savefig(
            os.path.join(
                self.args.log_directory,
                self.args.log_name,
                f'matrix_raw_{self.accuracy:.4f}.png'
            ),
            dpi=300,
            bbox_inches='tight',
            format='png'
        )

        plt.close()


def sum_and_normalize_confusion_matrices(matrices):
    """
    Sum a list of raw (count) confusion matrices element-wise,
    then row-normalize the result.
    Returns normalized matrix.
    """
    if len(matrices) == 0:
        return None
    summed = np.sum(np.array(matrices), axis=0).astype(np.float32)
    row_sums = summed.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    normalized = summed / row_sums
    return normalized, summed.astype(np.int32)


def plot_summed_confusion_matrix(summed_raw, normalized, accuracy, kappa, f1, save_path, labels=None, title='Summed Normalized Confusion Matrix', cmap=plt.cm.Blues):
    """
    Plot a summed confusion matrix with normalized values and raw count totals.
    """
    import matplotlib.pyplot as plt

    if labels is None:
        labels = [str(i) for i in range(normalized.shape[0])]

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(normalized, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(normalized.shape[1]),
        yticks=np.arange(normalized.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel='True label',
        xlabel='Predicted label'
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    thresh = normalized.max() / 2.0

    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            ax.text(
                j,
                i,
                f"{normalized[i, j]:.2f}\n({summed_raw[i, j]})",
                ha="center",
                va="center",
                color="white" if normalized[i, j] > thresh else "black",
                fontsize=9
            )

    fig.tight_layout()

    plt.title(
        f'Summed Normalized Confusion Matrix (5 folds)\nAcc={accuracy:.4f}, Kappa={kappa:.4f}, F1={f1:.4f}'
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight', format='png')
    plt.close()
