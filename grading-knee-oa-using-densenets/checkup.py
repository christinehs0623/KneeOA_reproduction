from collections import Counter
from torchvision import datasets, transforms

from pathlib import Path
from split_data import image_subset, load_split_ids

source_root = Path('/data/net/datasets/OAI_Extracted/images/xray/V00_sorted')
dataset_paths = [source_root / name for name in ('train', 'val', 'test')]
split_ids = load_split_ids()
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
train_dataset = image_subset(dataset_paths, split_ids['train'], transform, 'train')
val_dataset = image_subset(dataset_paths, split_ids['val'], transform, 'val')
class_to_idx = {str(i): i for i in range(5)}

print("\nTRAIN CLASS MAPPING")
print(class_to_idx)

print("\nVAL CLASS MAPPING")
print(class_to_idx)

print("\nTRAIN DISTRIBUTION")

train_counts = Counter(s.dataset.targets[i] for s in train_dataset.datasets for i in s.indices)
total = len(train_dataset)

for cls in sorted(train_counts):
    print(
        f"Class {cls}: "
        f"{train_counts[cls]} "
        f"({100*train_counts[cls]/total:.2f}%)"
    )

print("\nVAL DISTRIBUTION")

val_counts = Counter(s.dataset.targets[i] for s in val_dataset.datasets for i in s.indices)
total = len(val_dataset)

for cls in sorted(val_counts):
    print(
        f"Class {cls}: "
        f"{val_counts[cls]} "
        f"({100*val_counts[cls]/total:.2f}%)"
    )

print("\nTotal train:", len(train_dataset))
print("Total val:", len(val_dataset))