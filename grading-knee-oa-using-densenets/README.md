# Automatic Grading of Knee Osteoarthritis from Plain Radiographs using Densely Connected Convolutional Networks

Dataset:
https://drive.google.com/file/d/13G_wXTSWDQHJpF8s428eshiGHDS_Opfq/view?usp=sharing

First, download and unpack `oai224.zip` to `dataset/` directory.

## Training (see train.ipynb)
Customize parameters in block `Changeable parameters` and run.

## Testing (see test.ipynb)
Customize parameters in block `Choose architecture and model checkpoint` and run.

## Test ensembles (see test_ensemble.ipynb)
Customize parameters in block `Prepare ensemble parts` and run.

## Fixed OAI test cohort

The single authority is `/usagers3/sigha/Joint-KneeOA-Grading/splits.json`. This repository's `splits.json` links directly to that file. It currently defines 5,368 training knees, 1,791 validation knees, and **1,794 test knees**, with no patient overlap. Active OAI training and evaluation select these IDs regardless of the original image folders or working directory; required test images cannot be silently skipped. Existing checkpoints and historical results are unchanged. Any `test_pid.json` or `test_ids_Victoria.txt` here is a compatibility export of the current test list, not an authority used by the loaders. MOST remains a separate external evaluation dataset.
