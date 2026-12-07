"""
Validation utils

(c) Aleksei Tiulpin, University of Oulu, 2017
"""

import gc
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable


def validate_epoch(net, val_loader, criterion):

    net.train(False)

    running_loss = 0.0
    n_batches = len(val_loader)
    sm = nn.Softmax()
    
    truth = []
    preds = []
    bar = tqdm(total=len(val_loader),desc='Processing', ncols=90)
    names_all = []
    for i, (batch_l, batch_m, targets, names) in enumerate(val_loader):
        labels = Variable(targets.long().cuda())
        
        inputs_l = Variable(batch_l.cuda())
        inputs_m = Variable(batch_m.cuda())

        # --- Quick check: size of one example image (just for info) ---
        if i == 0:
            example_img = batch_l[0]  # one image tensor, shape (C, H, W)
            example_size_kb = example_img.numel() * example_img.element_size() / 1024
            print(f"Example image size: {example_size_kb:.2f} KB (shape={tuple(example_img.shape)}, dtype={example_img.dtype})")
        
        outputs = net(inputs_l, inputs_m)
        
        if batch_l.size(0) != torch.cuda.device_count():
            outputs = outputs.squeeze()
        
        loss = criterion(outputs, labels)
        probs = sm(outputs).data.cpu().numpy()
        preds.append(probs)
        truth.append(targets.cpu().numpy())
        names_all.extend(names)

        running_loss += loss.item()
        bar.update(1)
        gc.collect()
    gc.collect()
    bar.close()
    preds = np.vstack(preds)
    truth = np.hstack(truth)
    
    return running_loss/n_batches, preds, truth, names_all
