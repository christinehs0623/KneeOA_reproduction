## DenseNet-161 regional correlations

`detailed_correlation_densenet.py` selects the new `densenet` adapter. It strictly loads the supplied `models/densenet.ckpt` as a torchvision DenseNet-161 with a five-class linear classifier. No pretrained download or fold ensemble is used. Preprocessing matches `/usagers3/sigha/grading-knee-oa-using-densenets/test.py`: ImageFolder-compatible RGB conversion, bilinear 224×224 resize, ToTensor, and per-channel mean/std 0.5. Left knees are not flipped.

Grad-CAM at `features.norm5` explains expected KL from the final softmax, as in the existing regional pipeline. Signed and positive maps are resized into the original integer DICOM crop without per-image display normalization. Region masks, support coverage, grade filtering, and region-to-knee normalization use the existing pipeline. DenseNet receives one Grad-CAM report column; the MIL models retain their five-method ensembles. Outputs include `measurements.*`, `correlations.json`, `cam_measurements.*`, `cam_correlations.json`, reports, previews, and portable `<id>-cams.npz` files with model-coordinate maps, probabilities, and the raw-to-input affine. Final-head randomization supports the DenseNet classifier; patch shuffling does not apply.

The prepared configuration selects the exact 1,794 test knees from `/usagers3/sigha/Joint-KneeOA-Grading/splits.json` for every model. `splits.json` in this repository links to that file; `test_pid.json` is a generated compatibility list. Filtering happens before `--limit`, which remains an explicit diagnostic subset. Historical evaluation lists and checkpoint associations are recorded separately; current split membership does not establish that an older checkpoint was trained on these partitions.

```bash
python detailed_correlation_densenet.py
python detailed_correlation_densenet.py run --config correlation_config/template.json --limit 6
python detailed_correlation_densenet.py validate --config correlation_config/template.json
```

All four scripts are included in `python run_correlations.py`. The DenseNet device follows the existing `cuda:1` default and can be set to `cpu` in the configuration. A pre-existing `correlation_config/local.json` takes precedence for argument-free runs; prepare that file too if using it.

The V00_sorted crops come from `/usagers3/sigha/HCGN_Sid/process_knees.py`, rather than the Tiulpin PNG pipeline. Its float32 landmarks, fixed 50-pixel horizontal margins, vertical extent, 20-pixel padding, clipping, integer truncation, DICOM windowing, and full-image min/max scaling are reproduced. All 1,794 source PNG dimensions match recovered crop bounds; six predeclared pilot PNGs matched pixel-for-pixel. Each uncached attribution also verifies pixel equality before inference. PNGs, DICOMs, landmarks, normalization, checkpoint, source files, and implementation hashes enter the cache identity.

To regenerate DenseNet configuration and transforms after rebuilding the main manifest, run:

```bash
python -m regional_correlation.recover_densenet
# For a local configuration instead:
python -m regional_correlation.recover_densenet --config correlation_config/local.json
```

This reads source images and split records, writes crop metadata and `models/densenet_mean_std.npy`, and preserves the configured evaluation-split choice. It performs no model inference. Run the existing Tiulpin recovery separately if its metadata also needs regeneration.

Validation: 72 tests passed across the DenseNet, regional runner, Tiulpin field-of-view, and MIL ensemble suites. The real checkpoint loaded strictly on CPU, and logits exactly matched the reference `custom_models.densenet161_model` on `9003380_L`. Grad-CAM was finite and its raw support matched the crop exactly. A separate one-knee CPU run through the new entry point completed with zero processing failures, all six regional measurements, saved CAM outputs, and a randomized-head control. That knee had no eligible positive regional labels, so no correlation coefficient was estimable. No full-cohort evaluation was run and CUDA inference was not tested. See `correlation_config/densenet_transform_report.json` and `correlation_config/densenet_smoke_report.json`.

## Individual CAM outputs plus ensemble

Each new KL-only and KL+OARSI run now retains all five CAM components as well as their ensemble. Rerun the normal entry points or `python run_correlations.py`; old averaged-only caches cannot recover individual methods. The component-tracking cache version ensures a new run computes the missing maps. This change was implemented without running inference or tests.

New outputs in each run directory:

- `cam_report.md`: six regional correlations for each of the five CAM methods and `Ensemble`, with eligible knee counts. The same tables are appended to `report.md`.
- `cam_correlations.json`: full per-method summaries under `models[model][method][region]`, including grade/side counts and left/right correlations. These are descriptive, exploratory results without significance tests.
- `cam_measurements.csv` and `.json`: full-precision per-knee/per-region scores, with a `cam_method` column distinguishing the five methods and ensemble. The original `measurements.*` and `correlations.json` continue to contain the primary ensemble results for MIL and Grad-CAM results for Tiulpin.
- `<model>/<knee>-cams.npz`: portable patch-level maps for all five methods and their ensemble, with source point IDs and extraction bounds. `cam_components` specifies method order; `patch_cam_raw` contains the signed maps before scaling/averaging; `cam_scales` records each method's bag-wide scale; `patch_cam_signed` and `patch_cam_positive` contain the scaled components. The method axis is first, followed by patch, height and width. `patch_signed` and `patch_positive` contain the respective ensemble means. The same component arrays are preserved in the artifact cache.
- `<model>/<knee>-cams.png`: a labeled six-panel preview (five methods plus ensemble) for the first `overlay_count` cases, default six. Individual maps are reconstructed in raw coordinates, then cropped/resized for display only; preview brightness is independently scaled. Green outlines show the existing diagnostic regions. These are attribution/support canvases, not new expert lesion annotations. All knees have saved patch maps even when preview rendering is limited.

Per-method regional scores use the same reconstruction, support, region definitions, positive-grade policy and region-to-knee normalization as the ensemble. Degenerate methods can have different eligible counts, which are reported explicitly. Ensemble correlations are computed from averaged maps; they are not averages of the five correlations. Tiulpin still has one Grad-CAM result, with no five-method ensemble.

## CAM methods by model

KL-only and KL+OARSI now use the equal-weight arithmetic mean of **Grad-CAM, Grad-CAM++, Score-CAM, Ablation-CAM, and Layer-CAM**. Tiulpin continues to use **Grad-CAM only**. The target remains expected KL from the complete model, including MIL attention and final heads.

For the MIL ensemble, each method's positive CAM is scaled by one positive maximum across the entire knee's patch bag before averaging. This makes the five methods comparable in amplitude without independently normalizing patches. Positive maps are rectified before averaging; signed diagnostic maps are retained separately. Region definitions, coverage rules, ground-truth grade filtering, and downstream region-to-knee normalization remain as configured.

Score-CAM masks one patch using each activation-channel mask while retaining the other patches. Ablation-CAM zeros one channel in the selected patch's target-layer activation. Both evaluate the resulting full-bag expected KL, including recomputed attention. Evaluation-mode embeddings for unchanged patches are cached, and replacement predictions are checked against the complete model's original score. `models.kl_only.cam_batch_size` and `models.kl_oarsi.cam_batch_size` optionally control perturbation batch size (default 16). These methods require more inference than Grad-CAM alone.

Run manifests, reports, and cache identities now identify methods per model; the new implementation uses fresh cache identities. The patch-shuffle control uses the same averaged positive patch maps as the primary measurements. The historical single-method helper remains available, but the MIL adapters call the five-method ensemble. No model inference, code execution, or tests were run for this change, as requested by the user.

Formula references: [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam), [Grad-CAM++](https://arxiv.org/abs/1710.11063), [Score-CAM](https://openaccess.thecvf.com/content_CVPRW_2020/html/w1/Wang_Score-CAM_Score-Weighted_Visual_Explanations_for_Convolutional_Neural_Networks_CVPRW_2020_paper.html), [Ablation-CAM](https://openaccess.thecvf.com/content_WACV_2020/html/Desai_Ablation-CAM_Visual_Explanations_for_Deep_Convolutional_Network_via_Gradient-free_Localization_WACV_2020_paper.html).

## Wider Tiulpin field of view

The prepared template now sets Tiulpin's `branch_crop_size` to **200**. In the oriented 300×300 knee image, it takes source windows `(0,64,200,264)` and `(100,64,300,264)`, then resizes each square to the checkpoint's required 128×128 input. This expands coverage vertically and fills the previous central gap. The medial input is still flipped as before. CAMs are resized back to the actual 200×200 source windows, unflipped, and mapped to raw DICOM coordinates; overlapping branch contributions are added once per branch.

This is an **experimental inference variant** of the existing checkpoint: it changes image scale from training and may change predictive accuracy. It does not reproduce the historical Tiulpin preprocessing. Run manifests, measurement rows, and reports identify the effective size and variant. Existing runs are retained, and the configuration and implementation hashes keep cached maps for different fields of view separate. No coverage threshold or region definition was changed.

Run the wider view with the prepared configuration:

```bash
python detailed_correlation_box_tiulpin.py run --config correlation_config/template.json --tiulpin-crop-size 200
```

Use `--limit 6` for a pilot. For the historical baseline, pass `--tiulpin-crop-size 128`. The override accepts integer sizes from 128 to 300; configurations without `branch_crop_size` retain the historical 128 behavior. The source windows remain square and inside the 300×300 image. The repeated-checkpoint configuration is unchanged. Review prediction accuracy and anatomical alignment before interpreting the wider-view correlations.

Validation of this change: 59 tests passed across `tests/test_tiulpin_view.py` and `tests/test_regional_correlation.py`, including exact historical crops, expanded support, overlap reconstruction, medial unflipping, raw-coordinate mapping on both sides, and CLI overrides. A CPU smoke check using the real checkpoint and saved PNG for `9003380_L` produced finite predictions and six CAMs with both crop sizes. No full-cohort inference or new correlation table was generated for this change.

## Existing pipeline notes

Full-cohort diagnostic execution is now enabled at the user’s request. The template sets `diagnostic_scope: full_cohort`, so each of the three wrappers processes all 1,794 manifest knees by default on `cuda:1`. Historical review fields remain unchanged, and results remain diagnostic. `--limit N` still requests a smaller run explicitly; `diagnostic_pilot_size: 6` only applies if `diagnostic_scope` is changed back to `pilot`.

Run all three sequentially:

```bash
python run_correlations.py run --config correlation_config/template.json
```

Each run prints progress, records requested/processed knee counts in its manifest, and saves descriptive regional Spearman coefficients to `correlations.json` and a table in `report.md`. It retains grades 1–3 and valid finite measurements, so individual regional eligible counts can be smaller than 1,794. These standalone coefficients do not constitute paired comparisons; the existing common-support comparison workflow remains separate. This configuration change was tested without launching model inference.

Tiulpin crop transforms have now been recovered from `/usagers3/sigha/KneeOARSIGrading_Tiulpin/knee_box_OAI.py` and `knee_bbox.py`. All 1,794 cases now have saved PNG paths, source `.pts` paths and integer DICOM crop bounds in the separate evaluation manifest. All six predeclared pilot inputs (three left and three right) were reconstructed from the source DICOMs and matched the saved PNGs pixel-for-pixel. This verifies preprocessing inputs, not model predictions or attribution overlays. The adapter enforces the same pixel-equality check for every uncached image before attribution. See `correlation_config/tiulpin_transform_report.json`.

The recovered chain is DICOM → 140 mm landmark-centered crop using the original row-spacing rule and integer clipping → 310×310 PNG → 350×350 resize → left-knee flip → 300×300 center crop → two 128×128 branch windows, with an additional medial-branch flip. The raw-to-model transform already composes these operations; the heatmap mapping reverses them. No source PNGs or external repositories were changed.

To regenerate configuration, run `python -m regional_correlation.configure` followed by `python -m regional_correlation.recover_tiulpin`. These commands prepare inputs and verify PNG reconstruction without loading a model. The three-script launcher can now reach the Tiulpin diagnostic using the recovered manifest; inference itself remains unexecuted.

The template is now populated from the supplied repositories. All four models reference the authoritative `splits.json` through `split_manifest`, with its SHA256 and `evaluation_split: test`; IDs are not duplicated inside the template. This file defines the current comparison partitions, with historical checkpoint association explicitly unverified. `split_manifest` also supports a full dictionary of `train`, `val` (or `validation`), and `test` lists when available.

The 1,794 evaluation knees (902 patients) and their DICOM metadata/extraction bounds live separately in `correlation_config/evaluation_cases.json`. This file is hash-checked when loaded. Geometry is generated in memory from the original landmark groups using unions of actual patch footprints, with overlap integrated once. This is explicitly diagnostic geometry, including the original JSN group definitions.

Your command is configured for the full 1,794-knee diagnostic cohort on `cuda:1`:

```bash
python detailed_correlation_box_KL.py run --config correlation_config/template.json
```

It loads only KL-only. The KL+OARSI wrapper similarly loads only that model with this template. `diagnostic_scope: full_cohort` selects every manifest knee; the first six preserve the diagnostic ordering across sides and KL grades without inspecting correlations. Configuration preparation and metadata validation have run; real inference and the pilot have not.

The template uses `support_policy: selected_model_diagnostic`. These measurements use the selected model's support and cannot be used in paired model comparisons. The primary comparison continues to require `support_policy: common`, all three models, and verified Tiulpin crop transforms. Those transforms have been recovered and pixel-checked on the predeclared subset; full historical train/validation membership and real attribution overlay review remain unresolved. No full scientific validation review has been marked complete.

Configuration can be regenerated without inference using `python -m regional_correlation.configure`. The two MIL checkpoints were verified byte-identical to `best_model_kl_kappa.pth` in their respective user-identified training directories. Their saved historical evaluation lists differ from the current reference and are recorded separately in the configuration.

The three `detailed_correlation_box*.py` entry points now call `regional_correlation`. The original scripts, including the uncommitted changes present at the start of this task, are preserved byte-for-byte under `legacy_correlation/` as historical reference. They are not the corrected execution path. Unrelated correlation scripts were not modified by this implementation.

No real-model inference, pilot, full evaluation, or new scientific results were run for this change. Tests use synthetic inputs; an end-to-end runner test uses a test-only adapter and dummy checkpoint files. The geometry/provenance inventory only reads local artifacts.

All three adapters and the configuration template default to `cuda:1` (the second visible GPU). Set each model's `device` to `cpu` for CPU execution. GPU indices follow `CUDA_VISIBLE_DEVICES`; keep GPU 1 visible at logical index 1 when using this setting.

Run later from the repository root, in your model environment:

The scripts also accept no arguments: they prefer `correlation_config/local.json` and otherwise use `correlation_config/template.json`. The prepared template supports the diagnostic MIL pilot described above.

```bash
pip install -r requirements-correlation.txt
cp correlation_config/template.json correlation_config/local.json
# Populate local.json with verified normalization, cases, masks, transforms and split evidence.
python detailed_correlation_box.py validate --config correlation_config/local.json
python detailed_correlation_box.py run --config correlation_config/local.json --model all --limit 6
# After reviewing alignment and anatomy, remove --limit for the full diagnostic cohort.
python detailed_correlation_box.py run --config correlation_config/local.json --model all
python -m regional_correlation.cli compare --measurements correlation_runs/RUN/measurements.json --output comparison.json
```

The KL and Tiulpin wrappers default to exporting their named model. With `support_policy: common`, all three models must be available even for a single-model export: measurements use the intersection of their observable supports. Prefer `--model all` to do inference once. Each run has a unique directory. A second run reuses identity-keyed raw artifacts; historic outputs are never overwritten. Comparisons reject different configuration identities and duplicate model/knee/region rows. They can combine three model-specific exports made with the same configuration.

The template loads cases from its separate evaluation manifest and identifies the retained legacy groups as unreviewed diagnostic geometry. Its coverage threshold of 0.8 is an illustrative starting value, not a validated scientific choice. Freeze that value from geometry validation before evaluating outcomes. All relative paths are resolved against the working directory. Do not run the archived scripts as a corrected comparison.

Supply each case in this form (numbers below illustrate the schema, not valid anatomy):

```json
{
  "id": "9068305_L",
  "side": "L",
  "raw_shape": [3560, 4320],
  "spacing_mm": [0.2, 0.2],
  "geometry": "geometry/9068305_L.npz",
  "png": "/absolute/path/to/original_saved_png.png",
  "transforms": {
    "kl_only": {
      "source": "verified extraction notebook/version and crop check",
      "patch_ids": [9, 10],
      "patch_bounds": [[100, 200, 200, 300], [120, 200, 220, 300]]
    },
    "kl_oarsi": {
      "source": "verified extraction notebook/version and crop check",
      "patch_ids": [9, 10],
      "patch_bounds": [[100, 200, 200, 300], [120, 200, 220, 300]]
    },
    "tiulpin": {
      "source": "recovered actual PNG generation record",
      "dicom_crop_bounds": [100, 100, 1000, 1000],
      "png_shape": [310, 310]
    }
  }
}
```

Use every actual patch ID from the HDF5 group, in stored order. The example's two IDs are only a schema illustration. `prepare.training_patch_bounds` derives effective extraction bounds from raw landmarks, actual IDs and each image's dimensions, matching the audited notebook's `int` truncation and Python slicing. It handles negative indices as Python does, rather than silently inventing a different clipping rule. Independently compare these crops with stored patches before declaring alignment reviewed. The left MIL patch unflip is applied during reconstruction. A crop bound is `(x0,y0,x1,y1)` with exclusive upper edges; arrays use `(height,width)` and spacing uses `(row,column)`.

The NPZ needs a scalar string `id`, a boolean `domain` mask and six boolean masks named `OSFL`, `OSFM`, `OSTL`, `OSTM`, `JSN_L`, `JSN_M`, all in raw DICOM dimensions. `prepare.save_geometry` rasterizes explicitly supplied, reviewed raw-coordinate polygons; Pillow's polygon boundary pixels are included. Supply separate joint-space polygons, not reused osteophyte point ranges. The adapter does not guess anatomy. Record the frozen region version and its justification in `region_specification`. Keep these mask files immutable; their hashes are included in artifact identities.

The exact integer crop used to generate each Tiulpin PNG is mandatory. A crop estimated from today's landmarks is not established provenance. The adapter composes that crop with PNG resizing, the 350 resize, left flip, 300 center crop and the two 128 branch windows. It undoes the medial branch flip once. Unsupported pixels remain unobserved. The branch CAM uses bilinear reconstruction without cosmetic smoothing, tapering or display normalization. Pixel centers have integer coordinates, half-pixel resize conventions are explicit, and synthetic affine point round trips use tolerance 1e-10. Real image-map tolerance still needs to be established from overlays and interpolation.

Primary maps explain full-model expected KL using the model-specific CAM methods described above. MIL gradients retain patch identity and already pass through attention. No extra attention multiplication or per-patch min–max normalization is applied. Patch overlap is averaged, and each region is integrated once. Quantitative scaling is unit mean on the common observable predeclared domain. `region_mass` is the integral on observed region pixels in mm²; it does not impute the unobserved portion. Zero attribution and insufficient coverage produce explicit statuses. Softmax attention and source IDs are stored separately in raw artifacts and are not a Tiulpin-comparable CAM score.

For Tiulpin, the retained rule is `[checkpoint] * 3`, sum of the three logits, then softmax. The adapter strictly loads three unfused KneeNets and uses eval mode, preserving the trained BatchNorm computation and disabling dropout. This avoids the shared inference helper's `train(True)` and cosmetic map path. It does not change external DeepKnee files. Confirming equivalence with the trusted fused inference path on real checkpoint inputs remains a required review. If a checkpoint genuinely needs renamed keys, supply an explicit `key_rename` mapping; strict coverage and shape checks still apply. No checkpoint keys are silently discarded.

Only project `reading_project` is selected; there is no first-row or alternate-project fallback. SIDE remains 1=R, 2=L. Duplicate readings within the project fail rather than choosing an arbitrary version. Fractional, sentinel and nonfinite grades are invalid. Zero is retained as recorded truth with `excluded_zero_by_policy`; the primary endpoint remains severity association among knees with the finding, grades 1–3.

Split membership belongs in each model's `splits` object with explicit `train`, `validation`, `test` knee-ID lists. `split_evidence` must cite recovered historical evidence. For `--confirmatory`, it must be `{"path": "historical_manifest.json", "sha256": "FULL_SHA256"}` matching a real file. The code checks both patient-level exposure and split overlaps and exports patient/knee counts. Current training code, a current random seed, or the canonical test list alone does not establish an old checkpoint's held-out membership. Diagnostic outputs remain explicitly labeled when historical provenance is incomplete. A full cohort run requires documented `alignment_review` and `anatomy_review`; confirmatory runs additionally require `prediction_equivalence` and `controls_review`. These review fields should cite the actual evidence, not merely contain `true`.

`compare` performs paired patient-clustered bootstrap differences for KL+OARSI minus KL-only and KL+OARSI minus Tiulpin across six regions. It defaults to 50,000 resamples, recomputes ranks in each resample, preserves patient multiplicity, reports undefined replicates, side diagnostics, grade/side counts, ordinary intervals and Bonferroni intervals across the 12 contrasts. It withholds intervals if fewer than 50 expected valid samples reach an extreme tail and exports split-half quantiles as a Monte Carlo stability diagnostic. It produces no significance stars or bootstrap-sign-fraction p-values. Constant grades/scores and fewer than three patients are non-estimable. The readable table contains point estimates; use paired difference intervals in JSON for comparison, not separate correlation significance.

For the first `control_case_count` manifest cases (choose a balanced manifest order before outcomes), diagnostic controls use a fixed seed: uniform maps, within-knee permutation of MIL maps among the actual extraction bounds, and final-head randomization in separate model copies. Tiulpin has branch windows rather than a patch bag, so its spatial patch permutation is not applicable. Control artifacts and positive-grade descriptive correlations have separate output files. A negative control finding is not a reason to tune definitions against the test outcome. Model-support and region boundaries are rendered on diagnostic map canvases; these canvases do not replace anatomical review overlays on the source radiographs.

Outstanding evidence and deferred scientific work:

- Checkpoint-associated normalization is unresolved. Local `models/mean_std_oai.npy` is `(2,3)` with means ~0.525272 and stds ~0.275248; it is rejected for one-channel MIL. Both local patch-stat files are `(2,1)` with mean ~0.628833 and std ~0.182708, but numerical compatibility does not prove checkpoint association.
- The HDF5 contains actual `patch_source_point_indices`; the inspected group has 41 patches of 16×16×1. Source crop pixel equivalence and real-data coordinate overlays have not been validated.
- Full historical train/validation split membership has not been recovered. Tiulpin PNG crop rules have been recovered and verified on six saved inputs. The code cannot certify held-out provenance based on current manifests alone.
- BoneFinder compartment semantics, separate JSN boundaries and left/right homologues need domain review. No anatomy has been invented to bypass this.
- Prediction equivalence, real-model deterministic repeats, a balanced diagnostic pilot, real controls and full evaluation are intentionally unexecuted at the user's request.
- Attention is exported but anatomical attention grouping is not automatic until reviewed landmark groups exist. Optional additive logit decomposition, perturbation faithfulness, alternative anatomy definitions, severity adjustment and cross-region specificity studies remain separate work; they are not fabricated primary results.

Verification:

```bash
python -m pytest -q tests/test_regional_correlation.py
```

Tests cover strict normalization, identity/overlap checks, labels, affine alignment and deliberately wrong transforms, uniform overlaps, degenerate maps, patient pairing/multiplicity, identical-model differences, full-model toy attribution sensitivity, strict checkpoint failures, cleanup, cache equivalence, and unique output directories. CPU test dependencies were installed only under `/tmp/correlation-venv`; real checkpoints were not loaded.

## Authoritative cohort update

The active default cohort is the **1,794 test knees (902 patients)** from `/usagers3/sigha/Joint-KneeOA-Grading/splits.json`. The local `splits.json` links directly to this authority. Configuration preparation regenerates the `test_pid.json` compatibility export, case geometry and model split hashes, then the Tiulpin and DenseNet recovery commands restore their crop transforms. The two old 1,787-knee MIL lists are recorded as historical evidence rather than used as cohort selectors. Their relationship to the supplied checkpoints remains unverified. Saved historical run directories retain their original cohorts/results.

The regional runner rejects a prepared cohort that differs from the reference or has a stale split hash. Legacy regional/rectangle heatmap entry points and medial/lateral scripts also select the reference IDs instead of generating another random test split. Explicit diagnostic `--limit` remains supported. Regeneration performs metadata and image reconstruction checks only, with no model inference or new correlation statistics.
