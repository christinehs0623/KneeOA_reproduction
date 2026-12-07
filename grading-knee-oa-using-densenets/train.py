#!/usr/bin/env python
# coding: utf-8

# #1. Import modules

# In[14]:


from torchvision.transforms import v2 as transforms
from torchvision import datasets
from pathlib import Path
from split_data import image_subset, load_split_ids
import numpy as np
import PIL
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dset
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision import datasets


# #2. Fixed parameters

# In[ ]:


batch_size = 64
frame_size = (224, 224)
epochs = 100
classes_header = ["0", "1", "2", "3", "4"] 

train_dataset_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/train" #'dataset/train'
valid_dataset_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/val"
test_not_used_path = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted/test"


# #3. Changeable parameters

# In[16]:


import random
import custom_models

# Set the parameter for reproducible results
random_seed = 42 # 21, 42 or 84

# Set value to True to use adjustable ordinal loss
use_weighted_loss = False

# Choose CNN architecture and output directory

# cnn_model = custom_models.densenet121_model(num_class=5, use_pretrained=True)
cnn_model = custom_models.densenet161_model(num_class=5, use_pretrained=True)

# cnn_model = custom_models.AntonyCnn(num_classes=5)
checkpoints_dir = 'output/densenet161' + str(random_seed) + '/'


# In[17]:


random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)

# if you are suing GPU
torch.cuda.manual_seed(random_seed)
torch.cuda.manual_seed_all(random_seed)

torch.backends.cudnn.enabled = False 
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# #3. Split dataset to train and validation subsets

# In[18]:


import random
from PIL import Image, ImageEnhance
import numbers
import numpy as np
"""
Data augmentations

(c) Aleksei Tiulpin, University of Oulu, 2017
"""

class CorrectGamma(object):
    """
    Does random gamma correction

    """
    def __init__(self, g_min, g_max, res=8):
        self.g_min = g_min
        self.g_max = g_max
        self.res = res

    def __call__(self, img):
        gamma = random.random()*self.g_max+self.g_min
        if self.res == 8:
            return correct_gamma8(img, gamma)
        return correct_gamma16(img, gamma)


class Jitter(object):
    """
    Makes a crop of a fixed size with random offset

    """
    def __init__(self, crop_size, j_min, j_max):
        self.crop_size = crop_size
        self.j_min = j_min
        self.j_max = j_max

    def __call__(self, img):
        x1 = random.randint(self.j_min, self.j_max)
        y1 = random.randint(self.j_min, self.j_max)
        return img.crop([x1, y1, x1+self.crop_size, y1+self.crop_size])


class Rotate(object):
    """
    Performs random rotation

    """
    def __init__(self, a_min, a_max, interp=Image.BICUBIC):
        self.a_min = a_min
        self.a_max = a_max
        self.interp = interp

    def __call__(self, img):
        angle = random.uniform(self.a_min, self.a_max)
        return img.rotate(angle,resample=self.interp)


class CorrectBrightness(object):
    """
    Performs random brightness change

    """
    def __init__(self, b_min, b_max):
        self.b_min = b_min
        self.b_max = b_max

    def __call__(self, img):
        enhancer = ImageEnhance.Brightness(img)
        factor = random.uniform(self.b_min, self.b_max)
        return enhancer.enhance(factor)


class CorrectContrast(object):
    """
    Performs random contrast change

    """
    def __init__(self, b_min, b_max):
        self.b_min = b_min
        self.b_max = b_max

    def __call__(self, img):
        enhancer = ImageEnhance.Contrast(img)
        factor = random.uniform(self.b_min, self.b_max)
        return enhancer.enhance(factor)

class ScaleToZeroOne(object):
    """Scales a tensor with values [0, MAX_VAL] to [0, 1]."""
    def __init__(self, max_val=65535.0):
        self.max_val = max_val

    def __call__(self, tensor):
        return tensor.float() / self.max_val # Ensure float division

def correct_gamma16(img, gamma):
    """
    Gamma correction of a 16-bit image
    """
    img = np.array(img).astype(np.float64)
    img = (img/65535.)**gamma
    img = np.uint16(img*65535)
    img = Image.fromarray(img)
    return img


def correct_gamma8(img, gamma):
    """
    Gamma correction of an 8-bit image
    """
    img = np.array(img).astype(np.float64)
    img = (img/255.)**gamma
    img = np.uint8(img*255)
    img = Image.fromarray(img)
    return img


# In[19]:


from sklearn import model_selection
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score

# validation_split = .125

# Разделяем данные на тренировочные и валидационные
transforms_to_train = transforms.Compose([         
            #   transforms.ColorJitter(brightness=.33, saturation=.33),
            #   transforms.RandomHorizontalFlip(p=0.5),
            #   transforms.RandomAffine(degrees=(-10, 10), scale=(0.9, 1.10)),
            transforms.ColorJitter(brightness=(0.7, 1.3), contrast=(0.7, 1.3)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(2.5, translate=(0.025, 0.025), scale=(1, 1.05)),
            transforms.RandomInvert(p=0.1),
            transforms.ToTensor(), 
            transforms.GaussianNoise(mean=0.0, sigma=0.01),
            #   CorrectBrightness(0.7,1.3),
            #   CorrectContrast(0.7,1.3),
            #   CorrectGamma(0.5,2.5,res=8),
            transforms.Resize(frame_size), 

            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            ])

# Only the JSON train + val pool participates in five-fold cross-validation.
# The original folder names locate images; they do not determine split membership.
splits_path = Path(__file__).resolve().with_name("splits.json")
split_ids = load_split_ids(splits_path)
train_val_ids = split_ids["train"] | split_ids["val"]
dataset_paths = (train_dataset_path, valid_dataset_path, test_not_used_path)

transforms_to_val = transforms.Compose([
    transforms.Resize(frame_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])
full_dataset = image_subset(dataset_paths, train_val_ids, transforms_to_train, "train + val")
validation_dataset = image_subset(dataset_paths, train_val_ids, transforms_to_val, "train + val (validation)")

# Read labels without loading images or applying random training augmentations.
targets = [
    subset.dataset.targets[index]
    for subset in full_dataset.datasets
    for index in subset.indices
]

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)



# In[20]:


if torch.cuda.is_available():
    device = torch.device("cuda:1")
    device_name = 'cuda:1'
    print("device: CUDA")
else:
    device = torch.device("cpu")
    device_name = 'cpu'
    print("device: CPU")


# In[21]:


def weighted_loss(outputs, labels):
    softmax_op = torch.nn.Softmax(1)
    prob_pred = softmax_op(outputs)

    def set_weights():
        # weight matrix 04 (wm04)
        init_weights = np.array([[1, 3, 6, 7, 9],
                                 [4, 1, 4, 5, 7],
                                 [6, 4, 1, 3, 5],
                                 [7, 5, 3, 1, 3],
                                 [9, 7, 5, 3, 1]], dtype=np.float)

        adjusted_weights = init_weights + 1.0
        np.fill_diagonal(adjusted_weights, 0)

        return adjusted_weights

    cls_weights = set_weights()

    batch_num, class_num = outputs.size()
    class_hot = np.zeros([batch_num, class_num], dtype=np.float32)
    labels_np = labels.data.cpu().numpy()

    for ind in range(batch_num):
        class_hot[ind, :] = cls_weights[labels_np[ind], :]
    class_hot = torch.from_numpy(class_hot)
    class_hot = torch.autograd.Variable(class_hot).cuda()

    loss = torch.sum((prob_pred * class_hot)**2) / batch_num

    return loss


# In[22]:


import re
import os
import utils

def append_to_file(filename, val):
    with open(filename, 'a') as f:
        f.write("%s\n" % val)

def read_file(filename):
    lines = []
    with open(filename, 'r') as f:
        lines = [float(line.strip()) for line in f]

    return lines

def train_model(model, train_loader, val_loader, loss, optimizer, num_epochs, lr_scheduler = None, _use_weighted_loss = False, anneal_epoch = 0): 
    if not os.path.exists(checkpoints_dir):
        os.makedirs(checkpoints_dir)

    start_epoch = 0

    open(checkpoints_dir + 'loss_history.txt', 'w').close()
    open(checkpoints_dir + 'train_history.txt', 'w').close()
    open(checkpoints_dir + 'val_history.txt', 'w').close()
    open(checkpoints_dir + 'val_kappa_history.txt', 'w').close()
    open(checkpoints_dir + 'best_accuracy.txt', 'w').close()
    open(checkpoints_dir + 'best_kappa.txt', 'w').close()
    print("start traning from scratch...")

    best_val_accuracy = 0
    best_val_kappa = float('-inf')

    loss_history = []
    train_history = []
    val_history = []
    for epoch in range(num_epochs):
        model.train() # Enter train mode

        loss_accum = 0
        correct_samples = 0
        total_samples = 0

        # process batches
        for i_step, (x, y) in enumerate(train_loader): 
            x_gpu = x.to(device)
            y_gpu = y.to(device)
            batch_context = f"{checkpoints_dir}: epoch {epoch + 1}, batch {i_step + 1}"
            if not torch.isfinite(x_gpu).all():
                raise FloatingPointError(f"{batch_context}: non-finite training inputs")

            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_gpu)    
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f"{batch_context}: non-finite model outputs")

            if _use_weighted_loss:
                loss_value = weighted_loss(prediction, y_gpu)
            else:     
                loss_value = loss(prediction, y_gpu)

            if not torch.isfinite(loss_value):
                raise FloatingPointError(f"{batch_context}: non-finite loss")
            loss_value.backward()
            # Check gradient finiteness without changing their magnitude.
            try:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float('inf'), error_if_nonfinite=True
                )
            except RuntimeError as exc:
                raise FloatingPointError(f"{batch_context}: gradient norm check failed") from exc
            optimizer.step()

            _, indices = torch.max(prediction, 1)
            correct_samples += torch.sum(indices == y_gpu)
            total_samples += y.shape[0]

            # Store a number rather than retaining each batch's autograd graph.
            loss_accum += loss_value.detach().item() * y.shape[0]

        # check accuracy
        if total_samples == 0:
            raise ValueError(f"{checkpoints_dir}: training loader produced no samples")
        ave_loss = loss_accum / total_samples
        train_accuracy = float(correct_samples) / total_samples

        val_accuracy = 0.0
        with torch.no_grad():
          val_accuracy, val_predictions, val_ground_truth, _ = utils.compute_accuracy(model, val_loader)
        # Match the quadratic-weighted kappa used by Joint-KneeOA-Grading.
        val_kappa = cohen_kappa_score(val_ground_truth, val_predictions, weights="quadratic")

        # write marks to files
        append_to_file(checkpoints_dir + 'loss_history.txt', ave_loss)
        append_to_file(checkpoints_dir + 'train_history.txt', train_accuracy)
        append_to_file(checkpoints_dir + 'val_history.txt', val_accuracy)
        append_to_file(checkpoints_dir + 'val_kappa_history.txt', val_kappa)

        # update learning rate
        if lr_scheduler is not None and epoch >= anneal_epoch:
          lr_scheduler.step()

        stage = epoch + start_epoch

        if val_accuracy > best_val_accuracy:
          best_val_accuracy = val_accuracy
          append_to_file(checkpoints_dir + 'best_accuracy.txt', best_val_accuracy)

        if val_kappa > best_val_kappa:
          best_val_kappa = val_kappa

          # NOTE:
          # uncomment this for saving all best checkpoints
          # 
          # next better model
          # model_save_name2 = 'model.ckpt-' + str(stage)
          # torch.save(model.state_dict(), checkpoints_dir + F"{model_save_name2}")

          # best model
          model_save_name = 'best_model.ckpt'
          torch.save(model.state_dict(), checkpoints_dir + F"{model_save_name}")

          append_to_file(checkpoints_dir + 'best_kappa.txt', best_val_kappa)
          print("update best model with val. quadratic-weighted kappa %f on stage %d" % (best_val_kappa, stage))

        print("epoch %d; average loss: %f, train accuracy: %f, val accuracy: %f, val quadratic-weighted kappa: %f" % (stage, ave_loss, train_accuracy, val_accuracy, val_kappa))

    print("final best accuracy: %f" % (best_val_accuracy))
    print("final best quadratic-weighted kappa: %f" % (best_val_kappa))

    return loss_history, train_history, val_history



# In[ ]:


# 5-fold cross-validation training
for fold_id, (train_idx, val_idx) in enumerate(kfold.split(np.zeros(len(targets)), targets)):
    print(f"\n===== Fold {fold_id + 1}/5 =====")

    # Build data loaders for this fold
    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)

    train_loader = torch.utils.data.DataLoader(
        full_dataset, batch_size=batch_size, sampler=train_sampler, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        validation_dataset, batch_size=batch_size, sampler=val_sampler, drop_last=False
    )

    # Re-initialize model for each fold
    cnn_model = custom_models.densenet161_model(num_class=5, use_pretrained=True)

    # Move directly to the selected device and preserve integer BatchNorm buffers.
    cnn_model.to(device=device, dtype=torch.float32)

    loss = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(cnn_model.parameters(), lr=1e-3, weight_decay=1e-4)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.95)

    fold_checkpoints_dir = 'output/densenet161_model' + str(random_seed) + '/fold_' + str(fold_id) + '/'
    # Override the global checkpoints_dir for train_model to use the fold-specific dir
    checkpoints_dir = fold_checkpoints_dir

    loss_history, train_history, val_history = \
        train_model(cnn_model, train_loader, val_loader, loss, optimizer, epochs,
                    lr_scheduler, _use_weighted_loss=use_weighted_loss)


# In[ ]:


    import matplotlib.pyplot as plt

    train_history = read_file(fold_checkpoints_dir + 'train_history.txt')
    val_history = read_file(fold_checkpoints_dir + 'val_history.txt')

    plt.figure(figsize=(8, 5))

    plt.plot(train_history, label='Training Accuracy')
    plt.plot(val_history, label='Validation Accuracy')

    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Fold ' + str(fold_id + 1) + ' - Training vs Validation Accuracy')
    plt.legend()

    plt.savefig(fold_checkpoints_dir + 'graph.png', bbox_inches='tight')
    plt.show()


# In[ ]:
