# Plan: repair and validate the regional attribution comparison

## Purpose

Produce a reproducible comparison of KL-only, KL+OARSI, and Tiulpin prediction evidence against the six regional OARSI grades. Correctness and comparability are the objectives; larger correlations or statistical significance are not acceptance criteria.

With the available grades and BoneFinder landmarks, the defensible claim is **regional anatomical association with disease severity**. This experiment cannot establish lesion-level localization precision or clinical superiority on its own. No expert lesion masks or boxes are currently available.

This document is an implementation handoff. It does not authorize changing trained weights, retraining models, or replacing uncertain anatomical definitions with guesses.

## Explicit exclusions requested by the user

1. **Keep Tiulpin's repeated-checkpoint setup.** Do not change `[model_path] * 3`, the snapshot count, or the downstream three-network structure. Record this configuration accurately in run metadata, without making ensemble repair part of this work.
2. **Keep exclusion of zero ground-truth grades.** The primary correlation population remains valid grades **1, 2, and 3** for the region being evaluated. Do not introduce an all-grades primary analysis, presence/absence analysis, or silently change this filter. Describe the resulting endpoint as severity association among knees with the finding. Zero is a valid recorded grade excluded by analysis policy, not a missing value.

## Files and working constraints

Primary entry points:

- `detailed_correlation_box.py`
- `detailed_correlation_box_KL.py`
- `detailed_correlation_box_tiulpin.py`

Dependencies to inspect and, where necessary, adapt:

- `detailed_correlation_rectangle.py`
- `heatmap_OARSI_KL.py`
- `OARSI_folder/model.py`
- `OARSI_folder/dataset.py`
- `shape_patch_kl.ipynb` and `train.ipynb`, as provenance references
- Local DeepKnee preprocessing, inference, and training code under `/home/usagers/sigha/DeepKnee`

There are pre-existing uncommitted changes in the correlation scripts and other files. Inspect and preserve them. Do not reset the checkout or overwrite unrelated work. Prefer analysis-specific adapters within this repository to changing shared training or external DeepKnee behavior. Respect filesystem permissions if external changes prove necessary.

Implement shared analysis logic once and have the three entry points call it. Keep model loading and model-specific coordinate transforms in explicit adapters. Avoid a broad refactor of unrelated training or visualization code.

## Evidence from the read-only audit

These observations describe the files at review time; recheck them before implementation rather than treating them as permanent fixtures.

| Observation | Consequence |
| --- | --- |
| Both MIL CAM builders pass `patch_feature_extractor` to CAM and index its output with the predicted KL number | They explain one of 128 embedding coordinates, not the final KL prediction |
| The KL normalization parser only recognizes arrays with shape `(2,)` | Actual `(2, 3)` and `(2, 1)` statistics are misparsed; the first-choice file yields mean about 0.525272 and standard deviation 1 |
| Canvas construction reads attention weights but does not multiply by them | Current region measurements are not MIL attention measurements |
| Patch CAMs are summed onto a canvas and the combined canvas is sampled again per patch | Neighboring patches contaminate each other's scores and overlap geometry affects intensity |
| Tiulpin inference resizes to 350, flips left knees, then crops to 300 | Resizing its heatmap directly to 310 does not align it with the current landmarks |
| Tiulpin samples 12-pixel boxes and stamps them into roughly 3–4-pixel boxes | The sampled evidence is spatially compressed |
| `calculate_patch_sizes((310, 310))` returns a half-size about 3.95, not 1.87 | The hard-coded Tiulpin geometry and its comment disagree |
| The saved generic ours CSV has 1,790 knees; only 352 are in the canonical 1,787-knee list | Saved files do not establish a matched model comparison |
| The canonical list has 902 patients, including 885 bilateral pairs | Knee-level independence is inappropriate for uncertainty estimates |
| Current DeepKnee training code uses `test_ids_Victoria.txt`; only 533 of its 1,732 entries overlap the canonical list | Historical checkpoint split provenance must be established; this is a contamination risk, not proof of leakage |
| Both MIL scripts use the same output filenames | One model's results can overwrite another's |
| Saved Tiulpin mean-based, positive-grade JSNM correlations are approximately −0.564 left, +0.378 right, and −0.148 combined | This is a useful diagnostic of the existing outputs, not a target for corrected results |

The saved Tiulpin CSV reproduces all six supplied table values using region means and nonzero grades. The saved generic ours CSV does not reproduce either supplied ours column, so do not assign it a model identity without evidence.

## 1. Establish checkpoint, dataset, and split provenance first

### Explanation

Using the same evaluation list is insufficient if one model trained on some of those knees or their opposite knees. Reconstructing a new random split during inference also makes comparisons unstable.

### Work

- Inventory the exact three checkpoints, data sources, normalization files, library versions, and current preprocessing configurations. Record hashes for checkpoints and small configuration/manifest files; use a practical documented fingerprint for large datasets.
- Recover the actual train/validation/test membership used to produce each checkpoint. Search saved manifests, training arguments, logs, and source history where available. Current training code alone does not prove how an older checkpoint was trained.
- Compare both knee IDs and bare patient IDs across all splits and checkpoints.
- Stop recomputing random evaluation splits in the multitask analysis loader. Load an explicit immutable manifest instead.
- Require an explicit evaluation manifest for the Tiulpin comparison entry point, rather than silently analyzing every discovered PNG.
- Construct a comparison manifest containing the common, eligible cases whose held-out status can be established for all three models. Report counts lost for each reason.
- If provenance is incomplete, allow clearly labeled diagnostic runs but block a confirmatory superiority report. If contamination is confirmed, document the need for retraining or a genuinely independent cohort as a separate decision; do not quietly substitute a new test list or retrain.

### Acceptance checks

- The report states patient and knee counts for every source split and the final cohort.
- Known overlaps trigger a clear failure for confirmatory evaluation.
- All three result sets join by explicit IDs, with no positional matching or duplicate IDs.
- Any remaining uncertainty about historical training membership is visible in the report.

## 2. Make model loading, input normalization, and sample identity strict

### Explanation

A misread normalization file changes what the network sees. A filtered dataset can also shift numerical indices so a heatmap is attached to another knee's labels.

### Work

- Replace permissive normalization fallbacks with an explicit, checkpoint-associated mean/std configuration.
- Correctly parse supported `(2,)` and `(2, C)` formats. Validate channel count, finite values, and strictly positive standard deviations.
- Do not silently trim a three-channel normalization to one channel or assume whole-image statistics belong to a patch model. Verify checkpoint provenance before choosing the file.
- Preserve the checkpoint's training input scaling and preprocessing, including any PIL conversion/quantization. Changes intended to improve preprocessing belong to a separate model experiment.
- Load weights strictly. If a documented key rename is necessary, apply an explicit mapping and verify complete key and tensor-shape coverage; remove fallback loading that leaves parameters uninitialized without detection.
- Use the dataset's actual ID-to-index mapping after filtering. Check that the returned sample ID equals the requested knee ID before computing attribution.
- Validate nonempty bags and patch counts. Load actual `patch_source_point_indices` where available and verify correspondence to image crops; do not assume a fixed order when patches were omitted.
- Keep models in evaluation mode during attribution while enabling gradients. Audit DeepKnee's internal `train(True)` call: determine whether any stateful or stochastic layers remain after fusion/removal, and enforce deterministic analysis behavior through the adapter without altering the repeated-checkpoint setup.

### Acceptance checks

- Tests cover both actual normalization array shapes and reject invalid or incompatible statistics.
- A deliberately filtered dataset cannot silently mispair a knee and its labels.
- Missing checkpoint keys and invalid patch metadata fail explicitly.
- Predictions from each adapter match a trusted inference path using the same checkpoint and inputs, within a documented numerical tolerance. If no trusted reference exists, report that limitation rather than blessing the old buggy output.

## 3. Explain the complete prediction model

### Explanation

An embedding coordinate has no fixed KL meaning. Attribution must start at an actual final prediction and pass through the MIL aggregation and classifier.

### Work

- Define an attribution adapter for each complete model. For MIL models, one input sample is a knee containing a bag of patches; the patch dimension is not a batch of independent classification examples.
- Use a shared primary prediction target across all three models. Recommended default: **expected KL grade**, computed from the final five-class probability vector. This supplies a consistent severity target instead of switching the explained concept between predicted classes.
- Confirm and document probability aggregation for the existing Tiulpin three-network setup. Preserve its current predictive rule; do not change ensemble construction as part of this task.
- Retain predicted-class attribution only as a separately named diagnostic if needed. Never use the observed OARSI grade to select the attribution target.
- Use one common primary method, initially Grad-CAM, with equivalent documented layer-selection rules. Remove the five-method average from the primary comparison. Additional methods can remain explicitly secondary, with their versions and settings recorded.
- Compute patch CAMs from the final scalar target. For each patch, pool gradients over spatial dimensions while preserving patch identity. Do not average gradients across the 41 patches as if they were unrelated examples or zip a single bag output against 41 classification targets.
- Preserve raw CAM values before display normalization. For Grad-CAM, retain the signed map for diagnostics and use the positive map for the predefined primary spatial metric.
- Ensure hooks are released after use and model state is unchanged by attribution. Avoid accumulating hooks or gradients between knees.
- Make target-layer resolution robust: resolve full module names from the full model, or relative names from the extractor, without mixing the two.

### Acceptance checks

- A controlled toy MIL model with a known influential patch receives the expected attribution.
- Changing final classifier weights changes the attribution when it changes the target function; the current embedding-only implementation would fail this check.
- The selected target is traceable to the complete model's final output.
- All three adapters use the same target definition and return documented shapes, patch IDs, and raw maps.

### Separate attention diagnostic

- Export the original MIL softmax attention weights and verify their sum is approximately one per valid bag.
- Aggregate these weights directly over validated landmark groups for a separate attention-only analysis. Do not call this a Tiulpin-comparable CAM measurement.
- Do not min–max normalize attention for quantitative aggregation. Display normalization must operate on a copy.
- Do not multiply full-model Grad-CAM by attention automatically: the full-model gradient already passes through attention aggregation.
- Optionally derive signed per-patch logit contributions for the current linear heads, `attention_i * (class_weight · embedding_i)`. Verify that contributions plus bias reconstruct the selected logit. Label this an additive decomposition for the observed bag, not causal evidence or an exact decomposition of expected KL probability.

## 4. Reconstruct spatial coordinates exactly

### Explanation

The image, landmarks, heatmap, and anatomical regions must share the same coordinate frame. A horizontal flip or crop offset changes which compartment is measured.

### Work

- Choose an explicit common evaluation frame, preferably raw DICOM coordinates with physical pixel spacing available.
- Represent every crop, resize, and flip as recorded transform metadata. Implement forward and inverse mapping for points, maps, and support masks.
- Recover the actual Tiulpin PNG-generation procedure, including integer crop bounds, resizing, and any clipping. Do not assume the reconstructed floating-point bounding box exactly matches the saved PNG.
- Compose the full Tiulpin chain: DICOM crop → PNG → 350 resize → optional left flip → 300 center crop → branch windows and their internal orientation.
- Undo the medial-branch flip and combine branch maps exactly once. Track where the model actually receives image data; the two branch windows do not cover the whole 300-pixel image.
- Sample Tiulpin's reconstructed map directly in anatomical regions. Remove the artificial crop-into-41-boxes, shrink, stamp, and resample sequence.
- For the MIL models, reconstruct each patch using its actual extraction bounds and source landmark index. Derive bounds per image, matching training extraction; remove the first-DICOM patch-size shortcut and silent fallback dimensions.
- Keep the left-patch unflip required by the actual MIL extraction pipeline. Verify this independently of Tiulpin's full-image flip.
- Account for anisotropic spacing when converting physical regions. Assert actual image dimensions rather than assuming every input is 310 pixels.

### Acceptance checks

- Synthetic left/right images with distinguishable markers pass round-trip point and map alignment tests, including crop boundaries and internal branch flips.
- Use a tolerance based on interpolation and pixel-center conventions; record it explicitly.
- Review landmark/region overlays for a deterministic sample covering both sides, varied image dimensions, clipping, and available grade levels. Select cases without looking at correlation strength.
- Saved overlays show the actual input support, anatomical region boundaries, and correctly oriented heatmap.
- Do not proceed to a full scientific run while coordinate alignment is unresolved.

## 5. Validate region definitions and remove geometry-induced intensity inflation

### Explanation

BoneFinder points identify anatomy; they are not lesion annotations. Current region sets have unequal side coverage, and JSN regions reuse osteophyte groups. Summing overlapping maps and resampling them adds a separate geometry bias.

### Work

- Replace unexplained global display-label ranges with documented local landmark correspondences and anatomy-based region definitions.
- Inspect left/right homologues. Confirm femoral/tibial and medial/lateral labels using overlays and available BoneFinder documentation. Unequal counts are a warning requiring justification, not sufficient evidence to force equal counts.
- Define JSN evaluation regions around the relevant joint-space compartment separately from marginal osteophyte regions. If landmark semantics or anatomical boundaries cannot be justified from available material, prepare overlays and request domain review; do not optimize ranges against test correlations.
- Freeze the region specification before outcome evaluation. Record version, boundaries, area, laterality, and coverage.
- Reconstruct the MIL spatial map using an explicit overlap policy. Recommended primary policy: a coverage-weighted average of raw positive patch maps, with a separate coverage mask. Do not sum patches and then sample the summed map again for each patch.
- Integrate each anatomical region once. Define `region_mean` as mean map value over valid region pixels; define any reported `region_mass` as an actual pixel-area integral. Remove the upper-half-mean plus lower-half-mean construction from the primary metric.
- Do not normalize each patch independently. Preserve relative patch amplitudes and, if quantitative scaling is needed, apply it once at knee level using a documented common rule.
- Recommended quantitative scaling: unit mean positive attribution over the predeclared evaluation support, so region means represent concentration relative to that knee's evaluated anatomy. Treat zero total positive attribution as a separate degenerate case, not an invented uniform map. Keep unscaled maps for audit.
- Define support handling before comparing models. Report both anatomical coverage and the fraction observed by each model. For a matched spatial comparison, use a documented common observable domain and report its restrictions; never silently classify unobserved pixels as observed zero evidence.
- Freeze any minimum region-coverage threshold using geometry validation, not correlation outcomes. Record excluded regions as missing with reasons.

### Acceptance checks

- Uniform patch maps reconstruct to uniform values wherever covered, regardless of patch overlap count.
- Changing landmark spacing alone cannot change a uniform map's regional mean under otherwise identical valid support.
- Constant, zero, clipped, and partially observed maps have documented behavior.
- Region membership, area, coverage, and side are exported, so every scalar measurement can be traced back to its pixels.
- Sum/mean labels match the implemented mathematics, including pixel spacing if physical area is used.

## 6. Separate quantitative maps from display effects

### Work

- Remove Tiulpin's cosmetic Gaussian blur and display renormalization from quantitative map generation through the analysis adapter. Keep optional smoothing only in a separate rendering path.
- Audit additional edge tapering/interpolation in branch reconstruction. Document what is necessary for spatial reconstruction and what is merely cosmetic; choose quantitative behavior before examining results.
- Never feed color overlays, alpha blending, per-panel contrast stretching, or image-saving transformations back into metrics.
- Render only the target knee's attribution on that knee. An opposite-knee panel requires its own inference and clear labeling.
- Use consistent display conventions across methods, while preserving the distinction between visual scale and quantitative values.

### Acceptance checks

- Toggling visualization smoothing or color settings leaves all quantitative outputs unchanged.
- Saved figures cannot imply that a single knee's model output describes both knees.
- Repeated attribution on the same inputs is stable within the declared tolerance.

## 7. Preserve and validate ground truth and the positive-grade endpoint

### Work

- Load the OARSI table once and build an ID/side index. Check headers, SIDE mapping, duplicate readings, and valid grade domains.
- Preserve the explicit SIDE convention `1 = R`, `2 = L` and verify sample joins.
- Define a deterministic reading-project/version policy. Prefer the specified project; resolve duplicates explicitly. If fallback is allowed, record the chosen source and missingness instead of silently selecting the first row.
- Do not truncate arbitrary fractional values into integer grades. Treat blanks and invalid/sentinel values explicitly.
- Keep zero grades in exported ground truth with a distinct `excluded_zero_by_policy` status for correlation eligibility.
- For each region, retain only grades 1–3 and finite valid attribution measurements, as requested. Use `isfinite`, not only NaN checks.
- Construct a common eligible set across all three models for each primary regional comparison. Report processing failures and model-specific losses before the intersection, so matching does not conceal selection bias.
- Export full-precision scores; round only presentation tables.

### Acceptance checks

- Ground-truth joins are identical across model outputs for every shared knee.
- Existing zero-grade exclusion is preserved exactly for valid ordinal data.
- Duplicate/ambiguous readings and unsupported grades cannot be silently accepted.
- Each region reports counts by grade, side, patient, missing-label status, coverage failure, and processing failure.

## 8. Use paired, patient-clustered statistical comparisons

### Explanation

A significant correlation for one model and a nonsignificant correlation for another do not show that the models differ. The same knees must be compared, and bilateral knees must remain together when estimating uncertainty.

### Work

- Compute the primary Spearman correlation between corrected region means and grades 1–3 on each region's common eligible cohort.
- Report effect sizes and patient-clustered bootstrap confidence intervals. Sample patient IDs with replacement and include all eligible knees for each sampled patient, preserving multiplicity when a patient is sampled more than once.
- Recompute ranks and correlations in every resample. Handle constant-grade or constant-score replicates explicitly and report their frequency; do not replace undefined correlations with zero.
- Compute paired correlation differences in the same resamples, with the same sampled patients for all models.
- Predeclare two primary model contrasts across six regions: KL+OARSI minus KL-only, and KL+OARSI minus Tiulpin, for 12 primary comparisons. Treat KL-only versus Tiulpin as secondary if reported.
- Report ordinary 95% intervals for estimation and familywise-adjusted intervals for the 12 primary contrasts. A straightforward initial option is Bonferroni-adjusted bootstrap quantiles; use enough resamples to resolve the tail probabilities and report Monte Carlo stability. Use at least 10,000 for ordinary intervals and increase for the adjusted tails as needed.
- Do not reuse the old `spearmanr` p-values or significance stars as confirmatory evidence. If p-values/stars are required, specify and validate a patient-cluster-aware testing procedure and apply the declared multiplicity correction before reporting them. Bootstrap sign fractions are not automatically valid p-values.
- Report left/right-stratified correlations as alignment/confounding diagnostics. Pooling is not a substitute for investigating unexplained side discrepancies.
- Specify sensitivity analyses in advance: alternative justified region definitions, appropriate overall-severity adjustment/stratification, and cross-region association specificity. Keep them distinct from primary results; do not choose the best-performing version afterward.
- Note the positive-grade restriction, tied ordinal grades, and outcome-dependent missingness in the report.

### Acceptance checks

- A test with bilateral patients proves that resampling preserves patient clusters and paired model measurements.
- Identical model scores produce a zero paired difference in every valid resample.
- Constant outcomes, small eligible samples, and nonfinite values yield explicit non-estimable results.
- Model-comparison conclusions come from paired difference intervals/tests, not from comparing separate significance labels.

## 9. Add controls that distinguish learned evidence from artifacts

### Required controls

- **Uniform maps:** expose region-area, support, or landmark-overlap effects without learned image evidence.
- **Within-knee shuffled patch locations or scores:** assess whether anatomical placement matters. Preserve relevant support and patch-size constraints; specify the shuffle mechanism in advance.
- **Final-head/model randomization on a diagnostic subset:** check that attribution depends on the trained prediction function. Do not modify saved checkpoints; operate on separate in-memory copies.
- **Correct versus deliberately incorrect geometric transforms in synthetic tests:** prove that the alignment checks detect flips and crop offsets.

### Optional secondary faithfulness study

- Compare prediction changes from perturbing highly attributed evidence against matched random/control regions, accounting for region size and model input support.
- Use complete-model inference for every perturbation. Avoid claiming that out-of-distribution masking proves clinical causality.
- Do not make this optional study a prerequisite for delivering the corrected correlation pipeline, and do not use it to replace an unfavorable primary result.

### Acceptance checks

- Controls are reproducible with recorded seeds and do not overwrite model results.
- The report shows whether learned attribution adds information beyond geometry and support controls, even if the answer is negative.

## 10. Make outputs auditable and prevent overwrites

### Work

- Write each run into a unique directory, with separate model subdirectories or model-qualified filenames. Preserve historical CSV/JSON files.
- Save a manifest containing code revision/diff identity, checkpoint hashes, split provenance status, normalization, dataset fingerprint, region version, transforms, prediction target, attribution method/layer, support policy, retained repeated-checkpoint configuration, zero-grade exclusion, seed, and library versions.
- Save per-knee/per-region measurements with IDs, labels, predictions, coverage, processing status, and full-precision values. Include enough transform and patch metadata to reproduce measurements.
- Save a structured failure ledger with stage and reason. Fail fast on systematic configuration errors rather than silently skipping the entire cohort.
- Cache reusable raw maps or intermediate attribution artifacts using keys that include model, input, preprocessing, target, and method identity. Permit statistics to be rerun without repeating inference.
- Produce machine-readable per-model summaries and paired contrasts, plus a readable report and a small deterministic set of validation overlays.
- Keep imports free of unnecessary model loading, external-repository discovery, or expensive work. Provide actionable dependency errors when a model adapter is actually requested.

### Acceptance checks

- Running KL-only after KL+OARSI cannot overwrite the first run's output.
- A cached run and an uncached run produce equivalent measurements.
- Every displayed table entry can be reconstructed from saved measurements and manifest settings.
- Missing dependencies or failed provenance checks are reported honestly; no mock results are presented as model evidence.

## Implementation sequence and checkpoints

1. **Inventory and provenance:** inspect existing modifications; establish artifacts, training membership, normalization, and current environment. Report any unresolved historical information immediately.
2. **Strict adapters and identity:** fix normalization, weight loading, dataset IDs, and patch metadata. Validate ordinary predictions before attribution.
3. **Attribution and geometry:** implement complete-model attribution and exact transforms. Pass synthetic and real-overlay checks before a full cohort run.
4. **Regions and aggregation:** validate anatomy, freeze definitions/support policy, and pass uniform-map controls. Request domain input only for unresolved anatomical decisions.
5. **Statistics and outputs:** implement the unchanged positive-grade endpoint, matched cohorts, clustered comparisons, manifests, and failure reporting.
6. **Small end-to-end pilot:** run a deterministic balanced diagnostic sample across sides and grades. Check predictions, identities, maps, coverage, finite scores, reproducibility, and resource use. Do not select settings for high correlation.
7. **Full evaluation:** only after the applicable gates pass, run the common verified cohort, controls, and predeclared analyses. If held-out provenance is unresolved, label outputs diagnostic and withhold confirmatory superiority claims.
8. **Final review:** document code changes, checks run, remaining limitations, and how corrected results differ from historical outputs. Explain negative or inconclusive findings as clearly as favorable ones.

## Definition of done

- All three scripts use the shared validated analysis pipeline and produce distinguishable, reproducible outputs.
- Attribution explains the complete model's declared prediction target.
- Image/landmark/map alignment is verified for both sides and relevant input geometries.
- Region measurements have documented anatomy, support, overlap, and normalization semantics.
- Checkpoint and sample identity are enforced; confirmatory evaluation requires established held-out provenance.
- Zero OARSI grades remain excluded from the primary correlations, and Tiulpin's repeated-checkpoint setup remains unchanged.
- Comparisons are paired and uncertainty accounts for bilateral patient clustering and multiple primary contrasts.
- The final report supports only the claims justified by available annotations and results. No minimum correlation, p-value, or advantage over Tiulpin is required.

## Technical references

- Grad-CAM's prediction-target formulation: https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf
- CAM library implementation and normalization: https://github.com/jacobgil/pytorch-grad-cam
- Spearman inference limitations: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
- Attribution sanity checks: https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html

Verify implementation details against the versions installed in the execution environment; upstream source may differ from the version used for historical results.
