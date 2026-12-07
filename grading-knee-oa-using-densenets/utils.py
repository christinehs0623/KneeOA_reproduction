import torch

def compute_accuracy(model, loader):
    model.eval()

    device = next(model.parameters()).device

    predictions = []
    raw_predictions = []
    ground_truth = []

    total_samples = 0
    correct_samples = 0

    with torch.no_grad():
        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            prediction = model(x)

            indices = torch.argmax(prediction, dim=1)

            correct_samples += (indices == y).sum().item()
            total_samples += y.size(0)

            # move tensors back to CPU before converting to lists
            raw_predictions.extend(prediction.tolist())
            predictions.extend(indices.tolist())
            ground_truth.extend(y.tolist())

    return (correct_samples / total_samples, predictions, ground_truth, raw_predictions)