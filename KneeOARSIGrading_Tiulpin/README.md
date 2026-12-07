# Automatic Grading of Individual Knee Osteoarthritis Features in Plain Radiographs using Deep Convolutional Neural Networks
(c) Aleksei Tiulpin, University of Oulu, 2019

## About

In this paper, we tackled the problem of automating the process of grading individual osteoarthritis features in
knee plain radiographs. Our method is based on Deep Learning and simultaneously predicts the Kellgren Lawrence grades as well as
the grades for osteophytes and joint space narrowing compartment-wise according to the Osteoarthritis Research Society International (OARSI) grading atlas. In particular, we used transfer learning from ImageNet and trained an ensemble of neural networks to achieve the final results.

<center>
<img src="pics/workflow.png" width="900"/>
</center>

## Codes
We currently have no resources to provide a very thorough documentation to the code, but we believe that it is still possible to use it in your research and get familiar with
our methodology. However, we also provide the pre-trained models under non-commercial license. We understand that performing the first two steps is fairly challenging, therefore, the pre-trained models can be acquired here: http://mipt-ml.oulu.fi/models/KneeOARSIGrading/.

### Installation
Create a new conda envrionment, activate it and install this package:

```
conda env create -f oarsi_grading_env.yml
conda activate oarsi_grading
pip install -e .
```

### Running the experiments
1. To run the experiments, you need to acquire OAI and MOST datasets. OAI dataset is fairly easy to acquire and can be found here: https://oai.epi-ucsf.org/datarelease/. Please contact the MOST dataset owners and request the dataset from them. University of Oulu is not able to release the data.

2. Once the data is acquired, you first need to pre-localize the knee joints which can be done using BoneFinder tool (http://bone-finder.com) or e.g. by training an object detector.

3. Set the paths to MOST and OAI data (localized and converted to `*.png`) as in the code.

4. Execute `run_experiments.sh` script to train all the models.

### Fixed OAI test set and folds

All three OAI training scripts (`train.py`, `train_patient_aware.py`, and
`train_kl_only.py`) load the fixed test IDs and five shared patient folds from
the sibling `Joint-KneeOA-Grading` repository. They do not generate a new split.
Use `--split_protocol /path/to/cv_folds.json` and
`--split_reference /path/to/splits.json` to supply another copy of that protocol.
The model seed does not change the split; OAI requires `--n_folds 5`.

The current Joint protocol contains 1,794 test knees and 7,158 non-test knees,
with `9491446_R` excluded. This repository additionally excludes `9772977_R`
from every training/validation fold because its PNG is unavailable, leaving
7,157 non-test knees. All other knees keep their original fold assignments;
the 1,794 test IDs and their order are unchanged.
Every other required knee must have its baseline PNG
(`ID_00_L.png` or `ID_00_R.png`) under `--dataset_root` and a label row in
the pipe-separated OAI file supplied with `--meta_root`. Training fails with
the missing IDs if coverage is incomplete, rather than changing the cohort.
OAI metadata is rebuilt from these inputs instead of using the old cached
`oai_meta.pkl`. Labels use READPRJ priority 15, 37, 42; unobserved OARSI labels
are masked in loss, sampling weights, and metrics while their knees remain in
the cohort.

Each run saves `test_meta.pkl`, the original `cv_folds.json`, `splits.json`,
and `effective_cv_folds.json` containing the local exclusion and resulting
folds. Both protocol digests and the excluded ID are saved in its session.
The same-dataset evaluation scripts automatically load
and verify this saved test set for new runs. Existing snapshots retain their
original assignments. Normalization for new OAI runs is computed over the
non-test pool and stored inside the run directory.

Run the split and missing-label checks with:

```sh
python -m unittest discover -s tests -v
```

## Results
These are the results of our trained models:

| Side | Grade | F1 score | MSE  | Balanced Accuracy | Cohen's kappa | F1 (SOTA) | Balanced Accuracy (SOTA\*) | Cohen's kappa (SOTA\*) |
|------|-------|----------|------|-------------------|---------------|-----------|--------------------------|----------------------|
| L    | FO    | 0.81     | 0.33 | 63.58             | 0.79          | 0.67      | 44.3                     | 0.47                 |
|      | TO    | 0.83     | 0.22 | 68.85             | 0.84          | 0.72      | 47.6                     | 0.52                 |
|      | JSN   | 0.96     | 0.04 | 78.55             | 0.94          | 0.93      | 69.1                     | 0.80                 |
| M    | FO    | 0.81     | 0.41 | 65.49             | 0.84          | 0.61      | 45.8                     | 0.48                 |
|      | TO    | 0.77     | 0.26 | 72.02             | 0.83          | 0.66      | 47.9                     | 0.61                 |
|      | JSN   | 0.82     | 0.20 | 80.66             | 0.90          | 0.75      | 73.4                     | 0.75                 |
| Both | KL    | 0.65     | 0.68 | 66.68             | 0.82          | 0.60      | 63.6                     | 0.69                 |

\*We compare our method to the data published in the PhD thesis of J.Antony at Insight Centre, Dublin, Ireland (2018).

## How to cite

```
@article{tiulpin2019oarsigrading,
  title={Automatic Grading of Individual Knee Osteoarthritis Features in Plain Radiographs using Deep Convolutional Neural Networks},
  author={Tiulpin, Aleksei and Saarakkala, Simo},
  journal={arXiv preprint arXiv:1907.08020},
  year={2019}
}
```

## License

This code and the pre-trained models are not available for any commercial use.
