"""Matched positive-grade Spearman inference with paired patient resampling."""
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from .core import MODELS, SUPPORTED_MODELS, REGIONS, knee_identity


def rho(grades, values):
    if len(grades) < 3 or not np.isfinite(grades).all() or not np.isfinite(values).all():
        return None
    a, b = rankdata(grades), rankdata(values)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize_models(measurements):
    """Descriptive within-model correlations; no paired comparison or significance claims."""
    seen = set()
    for row in measurements:
        key = (row['model'], row['id'], row['region'])
        if key in seen:
            raise ValueError(f'Duplicate model/knee/region: {key}')
        seen.add(key)
    result = {'kind': 'descriptive within-model Spearman correlations',
              'endpoint': 'severity association among knees with the finding (grades 1–3)',
              'uncertainty': 'not estimated in this descriptive summary; paired clustered inference is a separate analysis',
              'models': {}}
    for model in SUPPORTED_MODELS:
        model_rows = [r for r in measurements if r['model'] == model]
        if not model_rows:
            continue
        result['models'][model] = {}
        for region in REGIONS:
            rows = [r for r in model_rows if r['region'] == region]
            valid = [r for r in rows if r['status'] == 'ok' and r['grade'] in (1, 2, 3)
                     and r.get('region_mean') is not None and np.isfinite(r['region_mean'])]
            grades = [r['grade'] for r in valid]
            scores = [r['region_mean'] for r in valid]
            value = rho(grades, scores)
            reason = None
            if len(valid) < 3:
                reason = 'fewer_than_three_eligible_knees'
            elif len(set(grades)) == 1:
                reason = 'constant_grades'
            elif len(set(scores)) == 1:
                reason = 'constant_scores'
            result['models'][model][region] = {
                'rho': value, 'status': 'ok' if value is not None else 'non_estimable',
                'reason': reason, 'knees': len(valid),
                'patients': len({knee_identity(r['id'])[0] for r in valid}),
                'grade_counts': dict(Counter(str(g) for g in grades)),
                'side_counts': dict(Counter(knee_identity(r['id'])[1] for r in valid)),
                'measurement_status_counts': dict(Counter(r.get('measurement_status', r['status']) for r in rows)),
                'status_counts': dict(Counter(r['status'] for r in rows)),
                'side_correlations': {side: rho([r['grade'] for r in valid if r['side'] == side],
                                               [r['region_mean'] for r in valid if r['side'] == side])
                                      for side in ('L', 'R')}}
    return result


def sample_clusters(patients, rng):
    unique = np.unique(patients)
    draws = rng.choice(unique, size=len(unique), replace=True)
    return np.concatenate([np.flatnonzero(patients == p) for p in draws])


def intervals(values, adjusted=False):
    a = np.array([x for x in values if x is not None])
    alpha = .05 / 12 if adjusted else .05
    # Require >= 50 expected samples in each extreme tail for a reported interval.
    if len(a) * alpha / 2 < 50:
        return {'interval': None, 'status': 'insufficient_valid_tail_resamples', 'valid': len(a)}
    tails = np.quantile(a, [alpha / 2, 1 - alpha / 2]).tolist()
    halves = [np.quantile(x, [alpha / 2, 1-alpha/2]).tolist() for x in np.array_split(a, 2)]
    return {'interval': tails, 'status': 'ok', 'valid': len(a), 'split_half_intervals': halves,
            'expected_tail_count': len(a) * alpha / 2}


def paired_bootstrap(ids, grades, scores, resamples, seed):
    if resamples < 10000:
        raise ValueError('At least 10,000 bootstrap resamples are required')
    patients = np.array([knee_identity(x)[0] for x in ids])
    grades, scores = np.asarray(grades), np.asarray(scores)
    estimates = [rho(grades, scores[:, j]) for j in range(3)]
    out = {'knees': len(ids), 'patients': len(set(patients)),
           'grade_counts': dict(Counter(map(str, grades))),
           'side_counts': dict(Counter(knee_identity(x)[1] for x in ids)),
           'correlations': dict(zip(MODELS, estimates)), 'resamples': resamples, 'seed': seed}
    if len(set(patients)) < 3 or any(v is None for v in estimates):
        return dict(out, status='non_estimable')
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(resamples):
        ix = sample_clusters(patients, rng)
        boot.append([rho(grades[ix], scores[ix, j]) for j in range(3)])
    out['status'] = 'ok'
    out['correlation_intervals'] = {m: intervals([x[j] for x in boot]) for j, m in enumerate(MODELS)}
    out['undefined_replicates'] = {m: sum(x[j] is None for x in boot) for j, m in enumerate(MODELS)}
    out['contrasts'] = {}
    for a, b in ((1, 0), (1, 2)):
        differences = [None if x[a] is None or x[b] is None else x[a] - x[b] for x in boot]
        out['contrasts'][MODELS[a] + '_minus_' + MODELS[b]] = {
            'difference': estimates[a] - estimates[b], 'ci95': intervals(differences),
            'familywise_ci95': intervals(differences, adjusted=True),
            'undefined_replicates': differences.count(None)}
    out['side_diagnostics'] = {}
    for side in ('L', 'R'):
        ix = [i for i, x in enumerate(ids) if knee_identity(x)[1] == side]
        out['side_diagnostics'][side] = {m: rho(grades[ix], scores[ix, j]) for j, m in enumerate(MODELS)}
    return out


def compare(measurements, resamples=50000, seed=42):
    if any(r.get('support_policy') == 'selected_model_diagnostic' for r in measurements):
        raise ValueError('Standalone diagnostic scores have model-specific support; rerun with common support before comparing models')
    identities = {r.get('analysis_id') for r in measurements}
    if len(identities) > 1:
        raise ValueError('Measurement configurations differ; common support and analysis settings must match')
    indexed = {m: {} for m in MODELS}
    losses = {m: Counter() for m in MODELS}
    for row in measurements:
        model = row['model']
        if model not in MODELS:
            raise ValueError('Paired comparisons currently support kl_only, kl_oarsi and tiulpin; use the DenseNet descriptive reports separately')
        key = (row['id'], row['region'])
        if key in indexed[model]:
            raise ValueError(f'Duplicate model/knee/region: {model} {key}')
        indexed[model][key] = row
        losses[model][row['status']] += 1
    result = {'mode': 'confirmatory' if measurements and all(r.get('evaluation_mode') == 'confirmatory' for r in measurements) else 'diagnostic', 'endpoint': 'severity association among knees with the finding (grades 1–3)',
              'losses_before_matching': {m: dict(c) for m, c in losses.items()}, 'regions': {}}
    for region in REGIONS:
        candidates = sorted({key[0] for rows in indexed.values() for key in rows if key[1] == region})
        ids, labels, values = [], [], []
        exclusions = Counter()
        for knee in candidates:
            rows = [indexed[m].get((knee, region)) for m in MODELS]
            observed_labels = {r['grade'] for r in rows if r is not None}
            if len(observed_labels) > 1:
                raise ValueError(f'Ground-truth mismatch for {knee}/{region}')
            if any(r is None or r['status'] != 'ok' for r in rows):
                exclusions['missing_or_failed_model'] += 1
                continue
            label = rows[0]['grade']
            scores = [r['region_mean'] for r in rows]
            if label not in (1, 2, 3) or not np.isfinite(scores).all():
                exclusions['ineligible_grade_or_score'] += 1
                continue
            ids.append(knee)
            labels.append(label)
            values.append(scores)
        if ids:
            summary = paired_bootstrap(ids, labels, values, resamples, seed)
        else:
            summary = {'status': 'non_estimable', 'knees': 0, 'patients': 0}
        summary.update(eligible_ids=ids, exclusions=dict(exclusions))
        result['regions'][region] = summary
    return result
