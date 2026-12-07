import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

import quantus
from quantus.helpers.model.models import LeNet

import captum
from captum.attr import Saliency, IntegratedGradients

# ------------------------------------------------------------------
# 1. Setup device
# ------------------------------------------------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ------------------------------------------------------------------
# 2. Load MNIST train/test data
# ------------------------------------------------------------------
transformer = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.MNIST(
    root="./sample_data", train=True, transform=transformer, download=True
)
test_set = torchvision.datasets.MNIST(
    root="./sample_data", train=False, transform=transformer, download=True
)
train_loader = torch.utils.data.DataLoader(
    train_set, batch_size=128, shuffle=True, pin_memory=True
)
test_loader = torch.utils.data.DataLoader(
    test_set, batch_size=200, pin_memory=True
)

# ------------------------------------------------------------------
# 3. Train a LeNet model from scratch (quick, ~1-3 epochs is enough
#    for a demo — doesn't need to be highly accurate)
# ------------------------------------------------------------------
model = LeNet().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = nn.CrossEntropyLoss()

epochs = 2
model.train()
for epoch in range(epochs):
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch + 1}/{epochs} - loss: {running_loss / len(train_loader):.4f}")

# Quick test accuracy check
model.eval()
with torch.no_grad():
    inputs, labels = next(iter(test_loader))
    inputs, labels = inputs.to(device), labels.to(device)
    predictions = model(inputs)
    test_acc = np.mean(
        np.argmax(predictions.cpu().numpy(), axis=1) == labels.cpu().numpy()
    )
    print(f"Test accuracy on one batch: {test_acc * 100:.2f}%")

# Optionally save the checkpoint so you don't need to retrain next time
torch.save(model.state_dict(), "mnist_model.pt")
print("Saved trained model to mnist_model.pt")

# ------------------------------------------------------------------
# 4. Grab a batch of inputs/labels to use for XAI evaluation
# ------------------------------------------------------------------
x_batch, y_batch = next(iter(test_loader))
x_batch, y_batch = x_batch.to(device), y_batch.to(device)

# ------------------------------------------------------------------
# 5. Generate explanations with Captum (Saliency, Integrated Gradients)
# ------------------------------------------------------------------
a_batch_saliency = (
    Saliency(model)
    .attribute(inputs=x_batch, target=y_batch, abs=True)
    .sum(axis=1)
    .cpu()
    .detach()
    .numpy()
)

a_batch_intgrad = (
    IntegratedGradients(model)
    .attribute(inputs=x_batch, target=y_batch, baselines=torch.zeros_like(x_batch))
    .sum(axis=1)
    .cpu()
    .detach()
    .numpy()
)

# ------------------------------------------------------------------
# 6. Convert x_batch/y_batch to numpy for Quantus
# ------------------------------------------------------------------
x_batch = x_batch.cpu().numpy()
y_batch = y_batch.cpu().numpy()

assert all(
    isinstance(obj, np.ndarray)
    for obj in [x_batch, y_batch, a_batch_saliency, a_batch_intgrad]
)

# ------------------------------------------------------------------
# 7. Evaluate explanations using Quantus MaxSensitivity metric
# ------------------------------------------------------------------
metric = quantus.MaxSensitivity()

scores_saliency = metric(
    model=model,
    x_batch=x_batch,
    y_batch=y_batch,
    a_batch=a_batch_saliency,
    device=device,
    explain_func=quantus.explain,
    explain_func_kwargs={"method": "Saliency"},
)

scores_intgrad = metric(
    model=model,
    x_batch=x_batch,
    y_batch=y_batch,
    a_batch=a_batch_intgrad,
    device=device,
    explain_func=quantus.explain,
    explain_func_kwargs={"method": "IntegratedGradients"},
)

print("MaxSensitivity (Saliency):", scores_saliency)
print("MaxSensitivity (IntegratedGradients):", scores_intgrad)
print(f"Mean MaxSensitivity (Saliency): {np.mean(scores_saliency):.4f}")
print(f"Mean MaxSensitivity (IntegratedGradients): {np.mean(scores_intgrad):.4f}")

# ------------------------------------------------------------------
# 8. VISUALIZATIONS
# ------------------------------------------------------------------

# --- 8a. Show original digits next to their Saliency / IntGrad heatmaps ---
n_show = 5
fig, axes = plt.subplots(3, n_show, figsize=(3 * n_show, 9))
for i in range(n_show):
    axes[0, i].imshow(x_batch[i, 0], cmap="gray")
    axes[0, i].set_title(f"Digit: {y_batch[i]}")
    axes[0, i].axis("off")

    axes[1, i].imshow(a_batch_saliency[i], cmap="hot")
    axes[1, i].set_title("Saliency")
    axes[1, i].axis("off")

    axes[2, i].imshow(a_batch_intgrad[i], cmap="hot")
    axes[2, i].set_title("Integrated Gradients")
    axes[2, i].axis("off")

plt.tight_layout()
plt.savefig("explanations.png", dpi=150)
print("Saved explanations.png")

# --- 8b. Compare MaxSensitivity distributions between methods ---
fig, ax = plt.subplots(figsize=(6, 5))
ax.boxplot(
    [scores_saliency, scores_intgrad],
    tick_labels=["Saliency", "Integrated Gradients"],
)
ax.set_ylabel("MaxSensitivity (lower = more robust)")
ax.set_title("Robustness comparison: Saliency vs Integrated Gradients")
plt.tight_layout()
plt.savefig("max_sensitivity_comparison.png", dpi=150)
print("Saved max_sensitivity_comparison.png")

plt.show()

# ------------------------------------------------------------------
# 8a. Show original image, Saliency, Integrated Gradients,
#     and overlayed explanations
# ------------------------------------------------------------------

n_show = 5

fig, axes = plt.subplots(n_show, 5, figsize=(15, 3 * n_show))

for i in range(n_show):

    img = x_batch[i, 0]
    sal = a_batch_saliency[i]
    ig = a_batch_intgrad[i]

    # Normalize attribution maps for visualization
    sal_norm = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    ig_norm = (ig - ig.min()) / (ig.max() - ig.min() + 1e-8)

    # Original image
    axes[i, 0].imshow(img, cmap="gray")
    axes[i, 0].set_title(f"Digit {y_batch[i]}")
    axes[i, 0].axis("off")

    # Saliency heatmap
    axes[i, 1].imshow(sal_norm, cmap="hot")
    axes[i, 1].set_title("Saliency")
    axes[i, 1].axis("off")

    # Saliency overlay
    axes[i, 2].imshow(img, cmap="gray")
    axes[i, 2].imshow(sal_norm, cmap="jet", alpha=0.45)
    axes[i, 2].set_title("Overlay")
    axes[i, 2].axis("off")

    # Integrated Gradients heatmap
    axes[i, 3].imshow(ig_norm, cmap="hot")
    axes[i, 3].set_title("Integrated Gradients")
    axes[i, 3].axis("off")

    # Integrated Gradients overlay
    axes[i, 4].imshow(img, cmap="gray")
    axes[i, 4].imshow(ig_norm, cmap="jet", alpha=0.45)
    axes[i, 4].set_title("Overlay")
    axes[i, 4].axis("off")

plt.tight_layout()
plt.savefig("attribution_overlays.png", dpi=200)
plt.show()