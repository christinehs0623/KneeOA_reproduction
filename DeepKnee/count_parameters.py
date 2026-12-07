# import torch

# state_dict = torch.load(
#     "ouludeepknee/snapshots_knee_grading/2026_07_13_13_03_03/fold_1_best.pth",
#     map_location="cpu"
# )

# total = sum(v.numel() for v in state_dict.values())
# print("Total parameters:", total)



import torch
from ouludeepknee.train.model import KneeNet

model = KneeNet(32, 0.0001)

state_dict = torch.load(
    "ouludeepknee/snapshots_knee_grading/2026_07_13_13_03_03/fold_1_best.pth",
    map_location="cpu"
)

# Handle common checkpoint wrapping
if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]

# Handle "module." prefix from DataParallel/DDP
state_dict = { (k[7:] if k.startswith("module.") else k): v
               for k, v in state_dict.items() }

missing, unexpected = model.load_state_dict(state_dict, strict=False)
if missing:
    print("Missing keys:", missing)
if unexpected:
    print("Unexpected keys:", unexpected)

pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Trainable", pytorch_total_params)