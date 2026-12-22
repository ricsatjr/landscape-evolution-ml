#!/usr/bin/env python
"""
03d_evaluate_transfer_noise.py
------------------------------
Cross-condition transfer evaluation across observational settings
(elev_err = 10 m vs 1 m), as a 2x2 of model source against test set, with
bootstrapped confidence intervals.

Evaluation cells
----------------
    n10 -> n10   n10 model on the n10 held-out set   (within-condition)
    n01 -> n01   n01 model on the n01 held-out set   (within-condition)
    n10 -> n01   n10 model on the n01 held-out set   (cross-condition)
    n01 -> n10   n01 model on the n10 held-out set   (cross-condition)

Paired design
-------------
The two ensembles are the same landscapes under different elevation error.
When the two training runs recorded the same ``test_ids`` --- which
``check_meta_alignment.py`` gates and this script re-asserts --- all four
cells are evaluated on the same landscapes, and the labels, being LE
parameter ratios, are identical across conditions.  Two consequences are
used here:

1. One set of bootstrap resample indices is drawn and reused for every cell,
   algorithm and target.  Differences between cells are then paired, so a
   confidence interval on a difference is meaningful; comparing two marginal
   intervals for overlap is not.
2. Because the resampled rows and ``y_true`` are shared, the R^2 denominator
   is identical across cells within a replicate.  A difference in R^2 is a
   difference in residual sum of squares alone, with no contribution from a
   shifted reference variance.

What transfer means here
------------------------
``final_model['regressor']`` is a fitted ``Pipeline([StandardScaler,
regressor])``, so a model applied across conditions standardises with its
own training-set statistics.  The cross cells therefore measure the model
as fitted, with no recalibration to the target condition.  Pearson r and
Spearman rho are reported alongside R^2 to separate loss of information
from loss of calibration: a cell with high rho and low R^2 has preserved
the ordering while mislocating the values.

Metrics
-------
r2, rmse, mae, pearson, spearman --- each per target, per cell, as a point
estimate on the held-out set plus a percentile interval over the bootstrap
replicates.  The point estimate is the quantity to report; the bootstrap
mean is given beside it only as a bias indicator.

Output
------
    transfer-noise-{git_hash}.pkl     full results, including the
                                      per-replicate metric arrays, so that
                                      further contrasts can be formed
                                      without re-running
    transfer-noise-cells-{git_hash}.csv    one row per alg/cell/target/metric
    transfer-noise-deltas-{git_hash}.csv   one row per alg/contrast/target/metric
    transfer-noise-r2-{target}-{git_hash}.png/.svg   quick-look panel

``git_hash`` is read from ``_meta`` of the n10 bundle, which the gate check
has already confirmed equal to the n01 bundle's.  It is the handle
``03e_plot_training_transfer.py`` resolves its inputs by.

Usage
-----
Run from the repository root, since ``_meta['retained_csv']`` is recorded
as a repository-relative path::

    python pipeline/03d_evaluate_transfer_noise.py \\
        --models-n10 data/models/n10/ratio/nested-cv-results-full-u_ks-kh_ks-ss-42faa50.pkl \\
        --models-n01 data/models/n01/ratio/nested-cv-results-full-u_ks-kh_ks-ss-42faa50.pkl \\
        --output-dir data/models/transfer-noise \\
        --n-bootstrap 10000 --seed 42

Notes
-----
The steady-state manifest and the feature set are taken from ``_meta`` and
not from the command line, so the frame this script loads is the one the
models were trained on.  ``--features-hash-n10`` / ``--features-hash-n01``
exist only for the case where more than one hashed version of a feature
file is present in a directory; with a single version the scan in
``load_features`` resolves it.

scikit-learn is not imported: the metrics are computed in NumPy so that
they can be vectorised over the resample matrix.  It is still required at
run time, to unpickle the fitted pipelines.
"""

import argparse
import os
import pickle

import matplotlib
matplotlib.use('Agg')  # non-interactive backend, as elsewhere in the pipeline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from display_labels import TARGET_DISPLAY as _TARGET_DISPLAY
from pipeline_utils import load_features, select_by_ids, split_features_labels


# =============================================================================
# Constants
# =============================================================================

# (source condition, test-set condition) for each cell of the 2x2.
CELLS = [
    ('n10', 'n10'),
    ('n01', 'n01'),
    ('n10', 'n01'),
    ('n01', 'n10'),
]

METRICS = ['r2', 'rmse', 'mae', 'pearson', 'spearman']

# Keys of _meta that must agree between the two bundles for the paired
# design to hold.  Mirrors check_meta_alignment.py; re-asserted here so the
# script cannot be run on a mismatched pair by omitting the gate check.
KEYS_EXACT = ['random_state', 'n_outer_splits', 'n_inner_splits', 'n_iter',
              'test_fraction', 'retained_csv', 'id_keys', 'git_hash']
KEYS_LIST = ['label_names', 'feature_names']
KEYS_IDS = ['train_ids', 'test_ids']


def _target_label(col: str) -> str:
    """Return the LaTeX display label for target column *col*."""
    return _TARGET_DISPLAY.get(col, {}).get('label', col)


# =============================================================================
# I/O
# =============================================================================

def load_bundle(path: str) -> dict:
    """Load a nested-CV results pkl and check that it carries ``_meta``."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model bundle not found: {path}")
    with open(path, 'rb') as fh:
        obj = pickle.load(fh)
    if '_meta' not in obj:
        raise ValueError(f"No '_meta' in {path}; not a nested-CV results pkl.")
    return obj


def algorithms_of(bundle: dict) -> list:
    """Return the algorithm shortnames of a bundle, sorted."""
    return sorted(k for k in bundle if k != '_meta')


# =============================================================================
# Gate
# =============================================================================

def assert_aligned(meta10: dict, meta01: dict) -> None:
    """Raise unless the two bundles support a paired cross-condition test.

    Re-asserts the conditions that ``check_meta_alignment.py`` reports: equal
    split parameters, equal feature and label sets, identical recorded
    identities, and no landscape held out in one condition while trained on
    in the other.  ``features_hash`` is deliberately not compared --- feature
    files are extracted once per noise condition.

    Raises
    ------
    ValueError
        With every failing condition listed, rather than the first.
    """
    problems = []

    for k in KEYS_EXACT:
        if meta10.get(k) != meta01.get(k):
            problems.append(
                f"{k}: n10={meta10.get(k)!r}  n01={meta01.get(k)!r}"
            )

    for k in KEYS_LIST:
        a, b = meta10.get(k), meta01.get(k)
        if a is None or b is None:
            problems.append(f"{k}: missing in one or both bundles")
        elif list(a) != list(b):
            problems.append(
                f"{k}: n10 has {len(a)}, n01 has {len(b)}, not identical"
            )

    for k in KEYS_IDS:
        a, b = meta10.get(k), meta01.get(k)
        if a is None or b is None:
            problems.append(
                f"{k}: missing in one or both bundles; a pkl predating "
                f"identity-based split records cannot be used — retrain"
            )
        elif [tuple(i) for i in a] != [tuple(i) for i in b]:
            sa = {tuple(i) for i in a}
            sb = {tuple(i) for i in b}
            problems.append(
                f"{k}: n10={len(a)} n01={len(b)}, shared={len(sa & sb)}; the "
                f"four cells would not sit on the same landscapes"
            )

    if not problems:
        tr10 = {tuple(i) for i in meta10['train_ids']}
        te10 = {tuple(i) for i in meta10['test_ids']}
        tr01 = {tuple(i) for i in meta01['train_ids']}
        te01 = {tuple(i) for i in meta01['test_ids']}
        for label, leak in (('n01 test in n10 train', te01 & tr10),
                            ('n10 test in n01 train', te10 & tr01)):
            if leak:
                problems.append(
                    f"{label}: {len(leak):,} landscape(s); the cross cells "
                    f"would be evaluated on landscapes the model has seen"
                )

    if problems:
        raise ValueError(
            "The two bundles do not support a paired cross-condition test:\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\n  Run check_meta_alignment.py for the full comparison."
        )


# =============================================================================
# Test-set assembly
# =============================================================================

def test_arrays(features_dir: str, meta: dict, features_hash: str = None):
    """Load a condition's features and return its held-out test arrays.

    The steady-state manifest and the split are taken from ``meta``, so the
    frame reproduces the one the models were trained on.  Columns are
    selected by ``feature_names`` rather than by position, so the matrix
    matches the pipeline's fitted scaler whatever order the frame carries.

    Returns
    -------
    X : pd.DataFrame of shape (n_test, n_features)
    y : ndarray of shape (n_test, n_targets), log10-transformed
    """
    df = load_features(
        features_dir,
        features_hash=features_hash,
        retained_csv=meta['retained_csv'],
    )
    df_test = select_by_ids(df, meta['test_ids'], meta['id_keys'])
    X_all, y_all = split_features_labels(df_test, meta['label_names'])

    missing = [c for c in meta['feature_names'] if c not in X_all.columns]
    if missing:
        raise ValueError(
            f"{features_dir}: the loaded features lack {len(missing)} of the "
            f"columns the models were trained on, e.g. {missing[:5]}. Check "
            f"that the feature files correspond to the recorded run."
        )
    return X_all[meta['feature_names']], y_all.to_numpy()


# =============================================================================
# Bootstrap
# =============================================================================

def draw_indices(n_test: int, n_bootstrap: int, seed: int) -> np.ndarray:
    """Return one ``(n_bootstrap, n_test)`` matrix of resample positions.

    Drawn once and reused for every cell, algorithm and target, which is what
    makes the between-cell differences paired.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_test, size=(n_bootstrap, n_test), dtype=np.int64)


def _sum_sq(a: np.ndarray) -> np.ndarray:
    """Sum of squares along the sample axis of a ``(b, n, t)`` array."""
    return np.einsum('bnt,bnt->bt', a, a)


def _pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r along the sample axis of two ``(b, n, t)`` arrays."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = np.einsum('bnt,bnt->bt', a, b)
    den = np.sqrt(_sum_sq(a) * _sum_sq(b))
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den


def metrics_on_rows(y_true: np.ndarray, y_pred: np.ndarray,
                    idx: np.ndarray, sst: np.ndarray = None) -> dict:
    """Compute every metric for one block of resamples.

    Parameters
    ----------
    y_true, y_pred : ndarray of shape (n_test, n_targets)
    idx : ndarray of shape (b, n_test)
        Row positions of this block of replicates.
    sst : ndarray of shape (b, n_targets), optional
        Total sum of squares for this block, which depends only on
        ``y_true`` and ``idx`` and is therefore shared by all four cells.
        Computed here when not supplied.

    Returns
    -------
    dict of metric name -> ndarray of shape (b, n_targets)
    """
    yt = y_true[idx]
    yp = y_pred[idx]
    err = yt - yp
    n = yt.shape[1]

    sse = _sum_sq(err)
    if sst is None:
        sst = total_sum_sq(y_true, idx)

    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = 1.0 - sse / sst

    return {
        'r2':       r2,
        'rmse':     np.sqrt(sse / n),
        'mae':      np.abs(err).mean(axis=1),
        'pearson':  _pearson(yt, yp),
        'spearman': _pearson(rankdata(yt, axis=1), rankdata(yp, axis=1)),
    }


def total_sum_sq(y_true: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Total sum of squares of ``y_true`` under the resamples in ``idx``."""
    yt = y_true[idx]
    return _sum_sq(yt - yt.mean(axis=1, keepdims=True))


def bootstrap_cell(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray,
                   chunk: int = 500) -> dict:
    """Bootstrap every metric for one cell, in blocks of replicates.

    Blocking keeps the peak working set to ``chunk x n_test x n_targets``
    rather than materialising the full resampled cube, which at ten thousand
    replicates would otherwise run to hundreds of megabytes per array.

    Returns
    -------
    dict of metric name -> ndarray of shape (n_bootstrap, n_targets)
    """
    out = {m: [] for m in METRICS}
    for start in range(0, len(idx), chunk):
        block = idx[start:start + chunk]
        got = metrics_on_rows(y_true, y_pred, block)
        for m in METRICS:
            out[m].append(got[m])
    return {m: np.concatenate(v, axis=0) for m, v in out.items()}


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics on the held-out set itself, with no resampling."""
    idx = np.arange(len(y_true))[None, :]
    got = metrics_on_rows(y_true, y_pred, idx)
    return {m: v[0] for m, v in got.items()}


def summarise(values: np.ndarray, ci: float) -> tuple:
    """Return ``(mean, lower, upper, n_finite)`` along the replicate axis.

    Non-finite replicates --- possible in principle for R^2 if a resample
    leaves no variance in a target --- are excluded and counted, rather than
    propagating a NaN into the interval.
    """
    alpha = (100.0 - ci) / 2.0
    finite = np.isfinite(values)
    n_finite = finite.sum(axis=0)
    masked = np.where(finite, values, np.nan)
    return (
        np.nanmean(masked, axis=0),
        np.nanpercentile(masked, alpha, axis=0),
        np.nanpercentile(masked, 100.0 - alpha, axis=0),
        n_finite,
    )


# =============================================================================
# Contrasts
# =============================================================================

def contrast_type(cell_a: tuple, cell_b: tuple) -> str:
    """Classify the difference between two cells.

    ``model_source`` holds the test set fixed and varies which condition the
    model was trained on --- the contrast that answers whether transfer
    costs anything.  ``test_set`` holds the model fixed and varies the
    condition it is applied to.  ``both`` differs in each.
    """
    same_source = cell_a[0] == cell_b[0]
    same_test = cell_a[1] == cell_b[1]
    if same_test and not same_source:
        return 'model_source'
    if same_source and not same_test:
        return 'test_set'
    return 'both'


def cell_name(cell: tuple) -> str:
    """Render a cell as ``source->test``."""
    return f"{cell[0]}->{cell[1]}"


# =============================================================================
# Tabulation
# =============================================================================

def cells_table(results: dict, label_names: list, ci: float,
                n_bootstrap: int, n_test: int) -> pd.DataFrame:
    """Flatten the per-cell results into one tidy row per value."""
    rows = []
    for alg, by_cell in results.items():
        for cell, res in by_cell.items():
            for metric in METRICS:
                mean, lo, hi, n_fin = summarise(res['boot'][metric], ci)
                for t, target in enumerate(label_names):
                    rows.append({
                        'alg':        alg,
                        'source':     cell[0],
                        'test_set':   cell[1],
                        'cell':       cell_name(cell),
                        'within':     cell[0] == cell[1],
                        'target':     target,
                        'metric':     metric,
                        'point':      res['point'][metric][t],
                        'boot_mean':  mean[t],
                        'ci_lo':      lo[t],
                        'ci_hi':      hi[t],
                        'n_finite':   int(n_fin[t]),
                        'n_bootstrap': n_bootstrap,
                        'n_test':     n_test,
                        'ci':         ci,
                    })
    return pd.DataFrame(rows)


def deltas_table(results: dict, label_names: list, ci: float,
                 n_bootstrap: int, n_test: int) -> pd.DataFrame:
    """Every pairwise between-cell difference, on the shared resamples.

    All six pairs are emitted rather than a chosen few: the resamples and
    ``y_true`` are common to every cell, so each difference is paired and
    valid, and which contrast carries the argument is a question for the
    text rather than for this script.  The sign convention is
    ``cell_a - cell_b`` with the pair ordered as in ``CELLS``.
    """
    rows = []
    for alg, by_cell in results.items():
        cells = [c for c in CELLS if c in by_cell]
        for i, cell_a in enumerate(cells):
            for cell_b in cells[i + 1:]:
                for metric in METRICS:
                    diff = (by_cell[cell_a]['boot'][metric]
                            - by_cell[cell_b]['boot'][metric])
                    mean, lo, hi, n_fin = summarise(diff, ci)
                    point = (by_cell[cell_a]['point'][metric]
                             - by_cell[cell_b]['point'][metric])
                    for t, target in enumerate(label_names):
                        rows.append({
                            'alg':      alg,
                            'contrast': f"{cell_name(cell_a)} - "
                                        f"{cell_name(cell_b)}",
                            'contrast_type': contrast_type(cell_a, cell_b),
                            'target':   target,
                            'metric':   metric,
                            'point':    point[t],
                            'boot_mean': mean[t],
                            'ci_lo':    lo[t],
                            'ci_hi':    hi[t],
                            'excludes_zero': bool(lo[t] > 0 or hi[t] < 0),
                            'n_finite': int(n_fin[t]),
                            'n_bootstrap': n_bootstrap,
                            'n_test':   n_test,
                            'ci':       ci,
                        })
    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================

def plot_cells(cells_df: pd.DataFrame, target: str, output_dir: str,
               git_hash: str, figure_width_cm: float = 14.0) -> None:
    """Quick-look panel: R^2 point estimate and interval for the four cells.

    A diagnostic rendering in the style of the other pipeline figures, not a
    manuscript figure.
    """
    sub = cells_df[(cells_df['target'] == target)
                   & (cells_df['metric'] == 'r2')]
    if sub.empty:
        return

    algs = sorted(sub['alg'].unique())
    fw = figure_width_cm / 2.54
    fig, ax = plt.subplots(figsize=(fw, fw * 0.45))

    offsets = np.linspace(-0.27, 0.27, len(CELLS))
    markers = {True: 'o', False: 's'}

    # The interval is drawn as a segment and the point estimate as a marker,
    # rather than as an errorbar: a percentile interval is not required to
    # bracket the point estimate, and errorbar rejects a negative offset.
    for cell, dx in zip(CELLS, offsets):
        name = cell_name(cell)
        rows = sub[sub['cell'] == name].set_index('alg').reindex(algs)
        x = np.arange(len(algs), dtype=float) + dx
        colour = f'C{CELLS.index(cell)}'
        ax.vlines(x, rows['ci_lo'].to_numpy(), rows['ci_hi'].to_numpy(),
                  colors=colour, lw=0.9)
        ax.plot(x, rows['point'].to_numpy(), lw=0, ms=4, color=colour,
                marker=markers[cell[0] == cell[1]], label=name)

    ax.set_xticks(np.arange(len(algs)))
    ax.set_xticklabels(algs, fontsize=7)
    ax.set_xlim(-0.5, len(algs) - 0.5)
    ax.tick_params(axis='y', labelsize=7)
    ax.set_ylabel(f'$R^2$, log {_target_label(target)}', fontsize=8)
    ax.axhline(0, ls=':', c='k', lw=0.5)
    ax.legend(fontsize=6, ncol=len(CELLS), frameon=False,
              loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()

    stem = os.path.join(output_dir, f'transfer-noise-r2-{target}-{git_hash}')
    fig.savefig(stem + '.png', dpi=300)
    fig.savefig(stem + '.svg')
    plt.close(fig)


# =============================================================================
# Reporting
# =============================================================================

def print_cells(cells_df: pd.DataFrame, label_names: list) -> None:
    """Print the 2x2 of R^2 point estimates and intervals, per target."""
    for target in label_names:
        print(f"\n{'=' * 68}")
        print(f"  R^2 on log {target}   (point [lo, hi])")
        print(f"{'=' * 68}")
        sub = cells_df[(cells_df['target'] == target)
                       & (cells_df['metric'] == 'r2')]
        header = '  alg   ' + ''.join(
            f"{cell_name(c):>21s}" for c in CELLS
        )
        print(header)
        for alg in sorted(sub['alg'].unique()):
            line = f"  {alg:<6s}"
            for cell in CELLS:
                r = sub[(sub['alg'] == alg)
                        & (sub['cell'] == cell_name(cell))]
                if r.empty:
                    line += f"{'--':>21s}"
                else:
                    r = r.iloc[0]
                    line += (f"{r['point']:>8.3f} "
                             f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]")
            print(line)


def print_deltas(deltas_df: pd.DataFrame, label_names: list) -> None:
    """Print the model-source contrasts, which hold the test set fixed."""
    sub = deltas_df[(deltas_df['metric'] == 'r2')
                    & (deltas_df['contrast_type'] == 'model_source')]
    if sub.empty:
        return
    print(f"\n{'=' * 68}")
    print("  Cost of transfer: delta R^2 at fixed test set")
    print("  (interval excluding zero marked *)")
    print(f"{'=' * 68}")
    for target in label_names:
        print(f"\n  log {target}")
        for contrast in sorted(sub['contrast'].unique()):
            print(f"    {contrast}")
            rows = sub[(sub['target'] == target)
                       & (sub['contrast'] == contrast)]
            for _, r in rows.sort_values('alg').iterrows():
                star = ' *' if r['excludes_zero'] else ''
                print(f"      {r['alg']:<6s}{r['point']:>8.3f}  "
                      f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]{star}")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Cross-condition transfer evaluation (n10 vs n01) as a '
                    '2x2, with bootstrapped confidence intervals.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--models-n10', required=True,
                   help='Nested-CV results pkl for the elev_err=10 m run.')
    p.add_argument('--models-n01', required=True,
                   help='Nested-CV results pkl for the elev_err=1 m run.')
    p.add_argument('--features-n10', default='data/features/n10',
                   help='Directory of features-*.pkl for the n10 condition.')
    p.add_argument('--features-n01', default='data/features/n01',
                   help='Directory of features-*.pkl for the n01 condition.')
    p.add_argument('--features-hash-n10', default=None,
                   help='Git hash suffix of the n10 feature files. Needed '
                        'only if the directory holds more than one version.')
    p.add_argument('--features-hash-n01', default=None,
                   help='Git hash suffix of the n01 feature files. Needed '
                        'only if the directory holds more than one version.')
    p.add_argument('--algorithms', nargs='+', default=None,
                   help='Restrict to these algorithm shortnames. Default: '
                        'all present in both bundles.')
    p.add_argument('--n-bootstrap', type=int, default=10000,
                   help='Number of bootstrap resamples.')
    p.add_argument('--ci', type=float, default=95.0,
                   help='Percentile interval level, in percent.')
    p.add_argument('--seed', type=int, default=42,
                   help='Seed for the shared resample matrix.')
    p.add_argument('--chunk', type=int, default=500,
                   help='Replicates per block when computing metrics.')
    p.add_argument('--output-dir', default='data/models/transfer-noise',
                   help='Directory for the pkl, CSVs and figures.')
    p.add_argument('--no-replicates', action='store_true',
                   help='Omit the per-replicate metric arrays from the pkl.')
    p.add_argument('--figures', action='store_true',
                   help='Also write the quick-look per-target figures. Off '
                        'by default: the manuscript figures come from '
                        '03e_plot_training_transfer.py.')
    return p.parse_args()


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load and gate
    # ------------------------------------------------------------------
    print('Loading model bundles...')
    bundles = {
        'n10': load_bundle(args.models_n10),
        'n01': load_bundle(args.models_n01),
    }
    metas = {k: v['_meta'] for k, v in bundles.items()}

    print('Asserting paired-design conditions...')
    assert_aligned(metas['n10'], metas['n01'])

    meta = metas['n10']  # single source of truth once validated
    label_names = list(meta['label_names'])
    git_hash = meta['git_hash']
    print(f"  features    : {len(meta['feature_names'])}")
    print(f"  labels      : {label_names}")
    print(f"  test set    : {len(meta['test_ids']):,} landscapes, shared")
    print(f"  retained_csv: {meta['retained_csv']}")
    print(f"  git_hash    : {git_hash}")

    # Algorithms present in both bundles
    common = sorted(set(algorithms_of(bundles['n10']))
                    & set(algorithms_of(bundles['n01'])))
    for cond in ('n10', 'n01'):
        only = sorted(set(algorithms_of(bundles[cond])) - set(common))
        if only:
            print(f"  NOTE: algorithms only in {cond}: {only}")
    if args.algorithms:
        unknown = sorted(set(args.algorithms) - set(common))
        if unknown:
            raise ValueError(
                f"--algorithms names {unknown}, absent from one or both "
                f"bundles. Available: {common}"
            )
        algorithms = sorted(args.algorithms)
    else:
        algorithms = common
    print(f"  algorithms  : {algorithms}")

    missing_final = [
        f"{cond}/{alg}" for cond in ('n10', 'n01') for alg in algorithms
        if 'final_model' not in bundles[cond].get(alg, {})
    ]
    if missing_final:
        raise ValueError(
            f"No 'final_model' for {missing_final}. The bundle holds "
            f"nested-CV results but no fitted final pipeline; re-run "
            f"03_train_models.py without --skip-cv."
        )

    # ------------------------------------------------------------------
    # Assemble the two held-out sets
    # ------------------------------------------------------------------
    print('\nLoading held-out features...')
    X, y = {}, {}
    for cond, fdir, fhash in (
        ('n10', args.features_n10, args.features_hash_n10),
        ('n01', args.features_n01, args.features_hash_n01),
    ):
        print(f"  {cond}: {fdir}")
        X[cond], y[cond] = test_arrays(fdir, meta, features_hash=fhash)

    # The labels are LE parameter ratios and carry no elevation error, so
    # the two conditions must agree on them exactly. If they do not, the two
    # feature files do not describe the same landscapes and the pairing that
    # the shared resamples rely on is void.
    if not np.array_equal(y['n10'], y['n01']):
        diff = np.nanmax(np.abs(y['n10'] - y['n01']))
        raise ValueError(
            f"The two conditions disagree on the held-out labels "
            f"(max |difference| = {diff:.3e}). Labels are LE parameter "
            f"ratios and should be identical across noise conditions; the "
            f"feature files appear not to describe the same landscapes."
        )
    y_true = y['n10']
    n_test, n_targets = y_true.shape
    print(f"  labels agree across conditions: {n_test:,} x {n_targets}")

    # ------------------------------------------------------------------
    # Shared resamples
    # ------------------------------------------------------------------
    print(f"\nDrawing {args.n_bootstrap:,} shared resamples "
          f"(seed={args.seed})...")
    idx = draw_indices(n_test, args.n_bootstrap, args.seed)

    # ------------------------------------------------------------------
    # Evaluate the 2x2
    # ------------------------------------------------------------------
    print(f"Evaluating {len(CELLS)} cells x {len(algorithms)} algorithms "
          f"(CI={args.ci}%)...")
    results = {}
    for alg in algorithms:
        print(f"  {alg}...", end=' ', flush=True)
        results[alg] = {}
        for cell in CELLS:
            source, test_set = cell
            model = bundles[source][alg]['final_model']['regressor']
            y_pred = np.asarray(model.predict(X[test_set]), dtype=float)
            if y_pred.ndim == 1:
                y_pred = y_pred[:, None]
            results[alg][cell] = {
                'point': point_metrics(y_true, y_pred),
                'boot':  bootstrap_cell(y_true, y_pred, idx,
                                        chunk=args.chunk),
                'pred':  y_pred,
            }
        print('done')

    # ------------------------------------------------------------------
    # Tabulate
    # ------------------------------------------------------------------
    cells_df = cells_table(results, label_names, args.ci,
                           args.n_bootstrap, n_test)
    deltas_df = deltas_table(results, label_names, args.ci,
                             args.n_bootstrap, n_test)

    print_cells(cells_df, label_names)
    print_deltas(deltas_df, label_names)

    n_nonfinite = int((cells_df['n_finite'] < args.n_bootstrap).sum())
    if n_nonfinite:
        print(f"\n  NOTE: {n_nonfinite} alg/cell/target/metric combination(s) "
              f"had non-finite replicates, excluded from their interval; "
              f"see the n_finite column.")

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    cells_path = os.path.join(
        args.output_dir, f'transfer-noise-cells-{git_hash}.csv')
    deltas_path = os.path.join(
        args.output_dir, f'transfer-noise-deltas-{git_hash}.csv')
    cells_df.to_csv(cells_path, index=False)
    deltas_df.to_csv(deltas_path, index=False)

    output = {
        'cells':  {alg: {cell_name(c): r['point']
                         for c, r in by_cell.items()}
                   for alg, by_cell in results.items()},
        'summary_cells':  cells_df,
        'summary_deltas': deltas_df,
        # The held-out predictions themselves, so the figure stage can draw
        # predicted against true without reloading models and features.
        # 32 arrays of (n_test, n_targets): a few hundred kB.
        'y_true': y_true,
        'predictions': {alg: {cell_name(c): r['pred']
                              for c, r in by_cell.items()}
                        for alg, by_cell in results.items()},
        '_meta': {
            'algorithms':    algorithms,
            'cells':         [cell_name(c) for c in CELLS],
            'metrics':       METRICS,
            'n_bootstrap':   args.n_bootstrap,
            'ci':            args.ci,
            'seed':          args.seed,
            'n_test':        n_test,
            'git_hash':      git_hash,
            'feature_names': meta['feature_names'],
            'label_names':   label_names,
            'test_ids':      meta['test_ids'],
            'id_keys':       meta['id_keys'],
            'retained_csv':  meta['retained_csv'],
            'models_n10':    args.models_n10,
            'models_n01':    args.models_n01,
            'features_n10':  args.features_n10,
            'features_n01':  args.features_n01,
            'paired':        True,
        },
    }
    if not args.no_replicates:
        output['replicates'] = {
            alg: {cell_name(c): r['boot'] for c, r in by_cell.items()}
            for alg, by_cell in results.items()
        }

    pkl_path = os.path.join(
        args.output_dir, f'transfer-noise-{git_hash}.pkl')
    with open(pkl_path, 'wb') as fh:
        pickle.dump(output, fh, protocol=pickle.HIGHEST_PROTOCOL)

    if args.figures:
        for target in label_names:
            plot_cells(cells_df, target, args.output_dir, git_hash)

    print(f"\nResults  → {pkl_path}")
    print(f"Cells    → {cells_path}")
    print(f"Deltas   → {deltas_path}")
    if args.figures:
        print(f"Figures  → {os.path.join(args.output_dir, f'transfer-noise-r2-*-{git_hash}.png')}")


if __name__ == '__main__':
    main()
