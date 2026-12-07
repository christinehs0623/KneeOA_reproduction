# [HCGN: Hierarchical Convolution and Graph Network for Predicting Knee Osteoarthritis](https://#)

Official PyTorch implementation of **HCGN**, from the following paper:
[HCGN: Hierarchical Convolution and Graph Network for Predicting Knee Osteoarthritis](https://#)

## Installation

Waiting ...

## Dataset
https://nda.nih.gov/oai

## Training & Evaluation

```
export OMP_NUM_THREADS=2
nohup python -m torch.distributed.run --nproc_per_node 2 --master_port 2488 ./train.py \
--model_name HCGN_CONVNEXT_TINY \
--img_size 224 \
--data_path PATH \
--do_online_eval \
--eval_freq 50 \
--weight_decay 0.001 \
--num_classes 5 \
--total_steps 500000 \
--batch_size 8 \
--cnn_lr 0.0001 \
--lr 0.001 \
--k 1 \
--heads 1 \
--optim sgd \
--smoothing True \
--patience 150 \
--pretrained \
--log_directory PATH \
--log_name NAME \
>> ./out/HCGN_CONVNEXT_TINY.txt &
```

## Citation
Waiting ...
## Fixed OAI test cohort

The single authority is `/usagers3/sigha/Joint-KneeOA-Grading/splits.json`. This repository's `splits.json` links directly to that file. It currently defines 5,368 training knees, 1,791 validation knees, and **1,794 test knees**, with no patient overlap. Active OAI training and evaluation select these IDs regardless of the original image folders or working directory; required test images cannot be silently skipped. Existing checkpoints and historical results are unchanged. Any `test_pid.json` or `test_ids_Victoria.txt` here is a compatibility export of the current test list, not an authority used by the loaders. MOST remains a separate external evaluation dataset.

## Shared Joint-KneeOA training protocol

`cv_protocol.py` and `cv_folds.json` link to the corresponding files in `Joint-KneeOA-Grading`. Both fold trainers load the same five patient-grouped partitions. The generator uses Joint's HDF5 patient order, KL labels, `StratifiedGroupKFold` with split seed 42, and its exclusion of `9491446_R`. The held-out test cohort remains the exact 1,794 knees from the authoritative `splits.json`. Patient sets are disjoint across training, validation, and test, and every eligible non-test knee is validated once. The old split-regeneration path is removed from Joint's fold trainer.

HCGN defaults match Joint's KL cross-entropy settings: 200 epochs, batch size 16, Adam, learning rate 1e-4, weight decay 1e-4, training-fold inverse-frequency class weights, and ReduceLROnPlateau on validation loss (patience 10, factor 0.5). Normalization is computed from each fold's training images only. KL labels come from Joint's HDF5 through the shared manifest, overriding 54 discrepant folder labels (8 in the test set); every run records these differences in `label_corrections.json`. The HCGN architecture and its whole-knee input representation remain model-specific.

Validation runs after every epoch. Each fold retains `model/best_acc.pth`, `best_f1.pth`, and `best_kappa.pth`, updating only on a strict validation improvement. Test data never select checkpoints. `last.pth` preserves optimizer, scheduler, RNG state and the completed epoch for `--resume`. Fold IDs, normalization, validation scores, selected epoch and protocol digest are saved with the run/checkpoints. Joint's KL checkpoint filenames now include the fold number too.

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python -u train.py --log_name HCGN_joint_protocol --pretrained
CUDA_VISIBLE_DEVICES=0 python -u real_test.py --log_name HCGN_joint_protocol --selection_metric kappa
# Continue an interrupted run with exactly the same configuration:
CUDA_VISIBLE_DEVICES=0 python -u train.py --log_name HCGN_joint_protocol --pretrained --resume
```

Use a fresh log name for new training. This replaces the old step-based CLI; validation/checkpoint selection now follows the epoch-based Joint protocol. Evaluation requires all five folds to be complete and validates their protocol digests. Saved validation-best kappa is the default selection; `--selection_metric acc` or `f1` evaluates the corresponding validation-selected checkpoints. Outputs include per-fold/aggregate metrics, per-knee predictions and confusion matrices under `Output/<log_name>/evaluation/<selection_metric>/`. Old checkpoints/results are preserved but are not accepted as new-protocol runs. For Joint evaluation use `inference_k_fold.py --cv_model_dir /path/to/new/checkpoint_directory --cv_selection_metric kappa`; it now loads the same test IDs, checks fold metadata and loads each fold's saved normalization rather than recomputing pooled statistics. The test CLI reads model configuration and fold-specific normalization from the run and does not import the training argument parser or download pretrained weights.
