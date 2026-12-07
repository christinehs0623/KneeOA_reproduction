import torch

state_dict = torch.load(
    "Output/HCGN/fold_0/model/model-28100-best_val_acc_67.10894",
    map_location="cpu"
)

#state_dict = checkpoint["net"]

total = sum(t.numel() for t in state_dict.values())
print("Total parameters:", total)