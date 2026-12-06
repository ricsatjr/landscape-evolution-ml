"""
03c_learning_curves.py
----------------------
Empirical learning curves for the landscape-evolution ML framework.  Measures
how validated performance varies with the number of training landscapes, by
subsampling the training split recorded by ``03_train_models.py``.

The curve answers a question the nested-CV results cannot: whether the
ensemble is large enough.  A curve that has flattened at the full training
size is direct evidence that further landscapes would not have improved the
estimates materially; one still climbing at the largest size is evidence that
they would.  Because the sweep draws only on landscapes already generated, it
is computable after the ensemble is closed, and so supports a retrospective
sample-size justification (Figueroa et al. 2012; Viering & Loog 2023).

Workflow
--------
1. Load the feature DataFrames from ``--data-dir`` and reapply the train /
   test split recorded in ``--models-pkl`` ``_meta['train_ids']`` /
   ``_meta['test_ids']``, by landscape identity.
2. Build a geometric grid of training-set sizes between ``--min-size`` and
   the full training set.
3. For each algorithm and each size, draw ``--n-repeats`` random subsets of
   the training split, fit, and score.  Scoring is either on the fixed
   held-out test set (``--eval holdout``, the default) or on ShuffleSplit
   folds internal to each subset (``--eval cv``).
4. Fit an inverse power law to the mean curve and report the asymptote and
   the performance still available beyond the full training size, both per
   target and for the mean across targets.
5. Write a results pickle, a long-format CSV of the plotted points, and a
   figure carrying one panel per target.

Usage
-----
    python pipeline/03c_learning_curves.py \\
        --data-dir data/features/n10 \\
        --models-pkl outputs/nested-cv-results-full-u_ks-kh_ks-abc1234.pkl \\
        --output-dir outputs \\
        --labels u_ks kh_ks

    # Restrict the sweep to the three algorithms reported in the paper
    python pipeline/03c_learning_curves.py --models rfo gbs mlp \\
        --models-pkl outputs/nested-cv-results-full-u_ks-kh_ks-abc1234.pkl

    # Score within each subsample instead of on the held-out test set
    python pipeline/03c_learning_curves.py --eval cv \\
        --models-pkl outputs/nested-cv-results-full-u_ks-kh_ks-abc1234.pkl

Notes
-----
Hyperparameters are held fixed at the values ``03_train_models.py`` selected
for the full training set, so the curve isolates the effect of training-set
size.  This is the intended reading, but it flatters the small-n end: those
hyperparameters were chosen with the whole training set in view, which no
model trained on a subset would have had.  ``--tuning retune`` re-runs
``RandomizedSearchCV`` inside every subsample instead, which removes that
advantage at a cost of ``n_iter * n_inner`` extra fits per point; the
difference between the two curves is itself informative, since a gap at small
n is the tuning advantage made visible.

With ``--eval holdout`` the evaluation set is identical at every size, so
points on the curve differ only in what the model was trained on and are
directly comparable; the cost is that its size, and hence the noise floor,
is fixed by ``--test-fraction`` of the original run.  With ``--eval cv`` each
subsample is scored on ShuffleSplit folds drawn from itself, which uses every
landscape but makes the validation-set size grow along the curve.  The two
answer slightly different questions and are both reported in the pickle when
the script is run twice; neither is a substitute for external validation.

``--source-hash-tag`` appends ``-src{source_git_hash}`` immediately before the
trailing ``{git_hash}`` of every output filename, where ``source_git_hash`` is
the commit recorded in the ``--models-pkl`` ``_meta`` — the run whose models
and split this curve characterises.  The two hashes then read as source then
run, as in ``04_feature_importance.py``.  The source hash is written to
``_meta`` whether or not the flag is set, so a curve always names the model
generation it subsampled even when the filename does not.

The sweep costs ``n_models * n_sizes * n_repeats`` fits (times the search
budget under ``--tuning retune``).  ``--models`` and ``--n-repeats`` are the
two levers on that total.  Convergence warnings from ``mlp`` are suppressed
during the sweep: the small-n end of the curve provokes them by construction,
and the resulting scores are the quantity of interest rather than a fault.

References
----------
Figueroa, R. L., Zeng-Treitler, Q., Kandula, S., & Ngo, L. H. (2012).
    Predicting sample size required for classification performance. BMC
    Medical Informatics and Decision Making, 12, 8.
    https://doi.org/10.1186/1472-6947-12-8

Viering, T., & Loog, M. (2023). The shape of learning curves: a review. IEEE
    Transactions on Pattern Analysis and Machine Intelligence, 45(6),
    7799-7819. https://doi.org/10.1109/TPAMI.2022.3220744
"""

import argparse
import os
import pickle
import warnings

import matplotlib
matplotlib.use('Agg')  # non-interactive backend — prevents tkinter threading
                       # crashes when parallel CV workers are active.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from scipy.optimize import curve_fit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score
from sklearn.model_selection import RandomizedSearchCV, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from display_labels import TARGET_DISPLAY as _TARGET_DISPLAY
from ml_core import (MultiOutputRegressionToolkit, get_random_search_params,
                     select_final_hyperparameters)
from pipeline_utils import (_git_hash, load_features, select_by_ids,
                            split_features_labels)


# =============================================================================
# Display helper
# =============================================================================

def _target_label(col: str) -> str:
    """Return the LaTeX display label for target column *col*."""
    return _TARGET_DISPLAY.get(col, {}).get('label', col)


# =============================================================================
# Pipeline construction
# =============================================================================

def build_pipeline(
    reg_name: str,
    hyperparams: dict,
    random_state: int = 42,
) -> Pipeline:
    """Return an unfitted pipeline for *reg_name* with *hyperparams* applied.

    Mirrors the pipeline assembled by ``ml_core.train_final_model`` — the
    same ``StandardScaler`` + ``'piped'`` step and the same prefixed
    parameter keys — so that a point on the learning curve differs from the
    final model of ``03_train_models.py`` only in how many landscapes it was
    fitted on.

    Parameters
    ----------
    reg_name : str
        Algorithm shortname (e.g. ``'rfo'``).
    hyperparams : dict
        Prefixed parameter keys as stored in the nested-CV results, e.g.
        ``{'piped__n_estimators': 300}``.  Keys that the estimator rejects
        are warned about and skipped, as in ``train_final_model``.
    random_state : int

    Returns
    -------
    Pipeline
    """
    toolkit = MultiOutputRegressionToolkit(
        get_random_search_params(random_state=random_state)
    )
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('piped',  toolkit.get_regressor(reg_name, clone_regressor=True)),
    ])
    for param, value in hyperparams.items():
        try:
            pipe.set_params(**{param: value})
        except ValueError as exc:
            warnings.warn(f"Could not set {param}={value!r} for {reg_name}: {exc}")
    return pipe


def model_hyperparameters(reg_results: dict) -> dict:
    """Return the full-training-set hyperparameters for one algorithm.

    Prefers the values recorded by ``train_final_model`` under
    ``'final_model'``; falls back to re-deriving them from the outer-fold
    best-params lists, so that a pickle written by a ``--skip-cv`` run that
    never reached the final-model stage is still usable.

    Parameters
    ----------
    reg_results : dict
        Single-algorithm entry from the nested-CV results dict.

    Returns
    -------
    dict
    """
    final = reg_results.get('final_model')
    if final and 'hyperparams' in final:
        return final['hyperparams']
    params, _ = select_final_hyperparameters(reg_results)
    return params


# =============================================================================
# Learning-curve sweep
# =============================================================================

def training_sizes(
    n_train: int,
    n_sizes: int = 8,
    min_size: int = 50,
) -> np.ndarray:
    """Return a geometric grid of training-set sizes up to *n_train*.

    A geometric rather than linear grid is the standard progressive-sampling
    schedule: it places most points where the curve is steep and keeps the
    number of fits logarithmic in the ensemble size.

    Parameters
    ----------
    n_train : int
        Size of the full training split; always the last grid point.
    n_sizes : int
    min_size : int
        Smallest subsample.  Must leave enough rows for the internal
        validation split of ``mlp`` (``early_stopping=True``) and for
        ``--eval cv`` folds.

    Returns
    -------
    np.ndarray of int
        Ascending, duplicate-free.
    """
    if min_size >= n_train:
        raise ValueError(
            f"--min-size ({min_size}) must be smaller than the training "
            f"split ({n_train})."
        )
    grid = np.geomspace(min_size, n_train, num=n_sizes)
    return np.unique(grid.astype(int))


def _score(y_true: pd.DataFrame, y_pred: np.ndarray) -> np.ndarray:
    """Return per-target R² with the uniform average appended.

    Matches the metric convention of ``ml_core``: ``raw_values`` per target,
    then ``uniform_average`` as the final element, so that the last column of
    every stored array is the mean across targets.
    """
    per_target = r2_score(y_true, y_pred, multioutput='raw_values')
    overall    = r2_score(y_true, y_pred, multioutput='uniform_average')
    return np.append(per_target, overall)


def _fit_estimator(
    reg_name: str,
    hyperparams: dict,
    X_fit: pd.DataFrame,
    y_fit: pd.DataFrame,
    tuning: str,
    n_inner: int,
    n_iter: int,
    random_state: int,
) -> Pipeline:
    """Fit one estimator on *X_fit*, reusing or re-searching hyperparameters.

    Under ``tuning='retune'`` the search sees only ``X_fit``, so the returned
    estimator carries no information from landscapes outside the subsample.

    Returns
    -------
    Pipeline
        Fitted.
    """
    if tuning != 'retune':
        return build_pipeline(reg_name, hyperparams, random_state).fit(
            X_fit, y_fit)

    toolkit = MultiOutputRegressionToolkit(
        get_random_search_params(random_state=random_state)
    )
    param_dist = toolkit.get_param_dict(reg_name)
    base = build_pipeline(reg_name, {}, random_state)
    if not param_dist:
        return base.fit(X_fit, y_fit)

    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=n_iter,
        cv=ShuffleSplit(n_splits=n_inner, test_size=0.2,
                        random_state=random_state),
        scoring='r2', n_jobs=-1, random_state=random_state,
    )
    search.fit(X_fit, y_fit)
    return search.best_estimator_


def sweep_algorithm(
    reg_name: str,
    hyperparams: dict,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    sizes: np.ndarray,
    n_repeats: int = 10,
    eval_mode: str = 'holdout',
    tuning: str = 'fixed',
    n_inner: int = 5,
    n_iter: int = 20,
    random_state: int = 42,
) -> dict:
    """Score one algorithm across training-set sizes.

    Parameters
    ----------
    reg_name : str
        Algorithm shortname.
    hyperparams : dict
        Full-training-set hyperparameters, used when ``tuning='fixed'``.
    X_train, y_train : training split (the pool that is subsampled)
    X_test, y_test : held-out test split, used when ``eval_mode='holdout'``
    sizes : np.ndarray of int
    n_repeats : int
        Random subsets drawn per size.  Also the number of ShuffleSplit folds
        under ``eval_mode='cv'``.
    eval_mode : {'holdout', 'cv'}
        ``'holdout'`` scores every subset on the fixed test split;
        ``'cv'`` scores each subset on ShuffleSplit folds drawn from itself.
    tuning : {'fixed', 'retune'}
        ``'retune'`` runs ``RandomizedSearchCV`` within each subsample.
    n_inner, n_iter : int
        Inner-loop folds and search candidates, used when ``tuning='retune'``.
    random_state : int

    Returns
    -------
    dict with keys:
        ``sizes``       — (n_sizes,) subsample sizes drawn from the pool
        ``fit_sizes``   — (n_sizes,) rows actually fitted at each point.
            Equal to ``sizes`` under ``eval_mode='holdout'``; 80% of it under
            ``'cv'``, where a fifth of each subsample is held back to score
            on.  This, not ``sizes``, is the abscissa of the curve.
        ``mean_r2``     — (n_sizes, n_targets + 1) mean over repeats
        ``std_r2``      — (n_sizes, n_targets + 1) sd over repeats
        ``scores``      — (n_sizes, n_repeats, n_targets + 1) raw scores
        ``hyperparams`` — the dict used, or ``'retuned_per_subsample'``
    """
    rng = np.random.default_rng(random_state)
    n_cols    = y_train.shape[1] + 1
    scores    = np.full((len(sizes), n_repeats, n_cols), np.nan)
    fit_sizes = np.zeros(len(sizes), dtype=int)

    for s_idx, m in enumerate(sizes):
        print(f"  n={m:>6,}", end='', flush=True)

        for rep in range(n_repeats):
            rows  = rng.choice(len(X_train), size=int(m), replace=False)
            X_sub = X_train.iloc[rows]
            y_sub = y_train.iloc[rows]

            if eval_mode == 'holdout':
                X_fit, y_fit = X_sub, y_sub
                X_val, y_val = X_test, y_test
            else:
                # One ShuffleSplit fold per repeat, drawn from the subsample.
                tr, te = next(ShuffleSplit(
                    n_splits=1, test_size=0.2,
                    random_state=int(rng.integers(1 << 31)),
                ).split(X_sub))
                X_fit, y_fit = X_sub.iloc[tr], y_sub.iloc[tr]
                X_val, y_val = X_sub.iloc[te], y_sub.iloc[te]

            # Constant across repeats at a given size — m under 'holdout',
            # the ShuffleSplit train size under 'cv' — so record it once
            # rather than rewriting it every repeat.
            if rep == 0:
                fit_sizes[s_idx] = len(X_fit)

            # Convergence warnings are expected at the small-n end; see the
            # module Notes.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                est = _fit_estimator(reg_name, hyperparams, X_fit, y_fit,
                                     tuning, n_inner, n_iter, random_state)
                scores[s_idx, rep] = _score(y_val, est.predict(X_val))

        mean_overall = np.nanmean(scores[s_idx, :, -1])
        std_overall  = np.nanstd(scores[s_idx, :, -1])
        print(f"  (fit {fit_sizes[s_idx]:>6,})   "
              f"mean R² = {mean_overall:.3f} ± {std_overall:.3f}")

    return {
        'sizes':       np.asarray(sizes),
        'fit_sizes':   fit_sizes,
        'mean_r2':     np.nanmean(scores, axis=1),
        'std_r2':      np.nanstd(scores, axis=1),
        'scores':      scores,
        'hyperparams': ('retuned_per_subsample' if tuning == 'retune'
                        else hyperparams),
    }


# =============================================================================
# Plateau diagnostics
# =============================================================================

def _inverse_power_law(n, a, b, c):
    """R²(n) = a - b n^(-c); approaches the asymptote *a* from below."""
    return a - b * np.power(n, -c)


def plateau_diagnostics(
    sizes: np.ndarray,
    mean_r2: np.ndarray,
    horizon_factor: float = 2.0,
) -> dict:
    """Fit an inverse power law and quantify how flat the curve has become.

    The fitted asymptote is an extrapolation and should be read as an upper
    bound on what the present feature set and algorithm could reach, not as a
    prediction: the functional form is imposed, not derived, and the fit is
    anchored on sizes no larger than the ensemble.  The reported marginal
    gains are the defensible quantities, being interpolations near the
    largest observed size.  An asymptote returned above 1 is not an error but
    a diagnosis: the curve is still steep enough at its right-hand end that
    the three-parameter form cannot locate a ceiling within range.

    Parameters
    ----------
    sizes : np.ndarray of int
    mean_r2 : np.ndarray
        Mean R² at each size — one column of ``sweep_algorithm`` output,
        typically the last (the mean across targets).
    horizon_factor : float
        Multiple of the largest observed size at which to report the gain
        still available.

    Returns
    -------
    dict
        ``asymptote``, ``asymptote_identified``, ``r2_at_n_max``,
        ``gain_to_horizon``,
        ``gain_per_100``, ``params``; or ``{'fit': 'failed', 'reason': ...}``
        if there are too few points or the least-squares fit does not
        converge.
    """
    finite = np.isfinite(mean_r2)
    if finite.sum() < 4:
        return {'fit': 'failed',
                'reason': f'{int(finite.sum())} finite points; the '
                          f'three-parameter form needs at least 4. Raise '
                          f'--n-sizes, or widen the span by lowering '
                          f'--min-size: a narrow span collapses to fewer '
                          f'distinct integer sizes than --n-sizes asks for'}

    try:
        popt, _ = curve_fit(
            _inverse_power_law, sizes[finite], mean_r2[finite],
            p0=[np.nanmax(mean_r2) + 0.05, 1.0, 0.5], maxfev=20000,
        )
    except RuntimeError:
        return {'fit': 'failed', 'reason': 'least squares did not converge'}

    n_max = int(sizes[finite][-1])
    at_n  = _inverse_power_law(n_max, *popt)

    return {
        'asymptote':       float(popt[0]),
        # R² cannot exceed 1, so a fitted ceiling above it is not a ceiling:
        # the curve is still steep at its right-hand end and the fit has run
        # away. The raw value is kept for provenance and flagged here rather
        # than clipped, so that nothing downstream reports it as a reachable
        # performance.
        'asymptote_identified': bool(popt[0] <= 1.0),
        'r2_at_n_max':     float(at_n),
        'gain_to_horizon': float(
            _inverse_power_law(n_max * horizon_factor, *popt) - at_n),
        'gain_per_100':    float(
            _inverse_power_law(n_max + 100, *popt) - at_n),
        'params':          {'a': float(popt[0]), 'b': float(popt[1]),
                            'c': float(popt[2])},
    }


# =============================================================================
# Plotting
# =============================================================================

def _tick_sizes(sizes: np.ndarray, max_ticks: int = 4,
                min_ratio: float = 1.6) -> np.ndarray:
    """Return at most *max_ticks* of *sizes*, always including both ends.

    A tick closer to the last than a factor of *min_ratio* is dropped: on a
    log axis a few centimetres wide its label would abut the final one.
    """
    sizes = np.asarray(sizes)
    if len(sizes) <= max_ticks:
        ticks = sizes
    else:
        step  = int(np.ceil(len(sizes) / max_ticks))
        ticks = np.unique(np.append(sizes[::step], sizes[-1]))
    keep = (ticks == ticks[-1]) | (ticks[-1] / ticks >= min_ratio)
    return ticks[keep]


def write_curve_table(
    curves: dict,
    y: pd.DataFrame,
    model_order: list,
    path: str,
) -> pd.DataFrame:
    """Write the plotted points to a long-format CSV and return the frame.

    The pickle already carries every number — ``fit_sizes``, ``mean_r2``,
    ``std_r2`` and the raw per-repeat ``scores`` — but replotting from it
    means unpickling and knowing the column convention.  This writes the
    aggregated points in a form any plotting tool reads directly.

    One row per (model, training size, target), with ``target='mean'``
    carrying the across-target average that the summary table reports and
    the figure omits.

    Parameters
    ----------
    curves : dict
        ``{reg_name: sweep_algorithm output}``.
    y : pd.DataFrame
        Training targets; supplies the target column names.
    model_order : list of str
        Row order for the model column.
    path : str
        Destination ``.csv``.

    Returns
    -------
    pd.DataFrame
        Columns: ``model``, ``n_fit``, ``n_subsample``, ``target``,
        ``mean_r2``, ``std_r2``, ``n_repeats``.
    """
    targets = list(y.columns) + ['mean']
    rows = []
    for reg_name in model_order:
        c = curves[reg_name]
        n_repeats = c['scores'].shape[1]
        for i, n_fit in enumerate(c['fit_sizes']):
            for t, col in enumerate(targets):
                j = -1 if col == 'mean' else t
                rows.append({
                    'model':       reg_name,
                    'n_fit':       int(n_fit),
                    'n_subsample': int(c['sizes'][i]),
                    'target':      col,
                    'mean_r2':     c['mean_r2'][i, j],
                    'std_r2':      c['std_r2'][i, j],
                    'n_repeats':   n_repeats,
                })
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def plot_learning_curves(
    curves: dict,
    y: pd.DataFrame,
    output_dir: str,
    git_hash: str,
    label_tag: str,
    eval_mode: str,
    model_order: list = None,
    figure_width_cm: float = 14.0,
    show_fit: bool = True,
):
    """Plot validated R² against training-set size, one panel per target.

    One panel per target, sharing a y axis.  The mean across targets is
    computed, stored and reported in the summary table, but is not plotted:
    it is a diagnostic aggregate rather than a quantity with a physical
    reading, and the two ratios are what the paper discusses.

    Parameters
    ----------
    curves : dict
        ``{reg_name: sweep_algorithm output}``, each carrying a
        ``'diagnostics_by_target'`` entry.
    y : pd.DataFrame
        Training targets; column names supply the panel annotations.
    output_dir : str
    git_hash : str
    label_tag : str  — filename tag; see ``03_train_models.py``
    eval_mode : str  — annotated on the figure so that holdout and cv
        versions of the same run are distinguishable at a glance
    model_order : list of str, optional
        Algorithms in legend order.  Defaults to the order of ``curves``,
        which ``main`` supplies as the order given on the command line, so
        that the legend reads the way the run was specified rather than by
        a performance ranking the reader has not asked for.
    figure_width_cm : float
    show_fit : bool
        Overlay the fitted inverse power law for that target, dotted.
    """
    fw     = figure_width_cm / 2.54
    fs_ax  = 7
    models = model_order or list(curves)
    panels = list(range(y.shape[1]))

    fig, axes = plt.subplots(
        ncols=len(panels), sharey=True, figsize=(fw, fw * 0.42)
    )
    axes = np.atleast_1d(axes)

    for i, panel in enumerate(panels):
        ax  = axes[i]
        col = panel

        for reg_name in models:
            cv_   = curves[reg_name]
            sizes = cv_['fit_sizes']   # rows fitted, not subsample size
            mu    = cv_['mean_r2'][:, col]
            sd    = cv_['std_r2'][:, col]

            line, = ax.plot(sizes, mu, marker='o', ms=2.5, lw=0.8,
                            label=reg_name)
            ax.fill_between(sizes, mu - sd, mu + sd, alpha=0.15, lw=0,
                            color=line.get_color())

            if show_fit:
                diag = cv_.get('diagnostics_by_target', {}).get(
                    y.columns[col], {})
                if 'params' in diag:
                    grid = np.geomspace(sizes[0], sizes[-1] * 2, 100)
                    ax.plot(grid, _inverse_power_law(grid, **diag['params']),
                            ls=':', lw=0.6, color=line.get_color())

        ax.set_xscale('log')
        ax.set_xlabel('training landscapes', fontsize=fs_ax)
        ax.tick_params(axis='both', labelsize=fs_ax)
        ax.grid(alpha=0.3, lw=0.4)

        # Label the sizes actually evaluated, at most four of them, as plain
        # integers. The default log locator would decorate these panels with
        # minor ticks at 2x10^1, 3x10^1 and so on, whose labels overlap at
        # this width and name sizes that were never run.
        ticks = _tick_sizes(next(iter(curves.values()))['fit_sizes'])
        ax.set_xticks(ticks)
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.ticklabel_format(axis='x', style='plain')

        ax.text(0.95, 0.05, f'log {_target_label(y.columns[panel])}',
                va='bottom', ha='right', transform=ax.transAxes, fontsize=10)

    axes[0].set_ylabel(r'$R^2$', rotation=90, ha='center', fontsize=8)

    # One shared legend in its own block to the right of the last panel, in
    # the order the algorithms were given on the command line. An in-axes
    # legend collides with the curves it describes at this width.
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, fontsize=7, frameon=False,
               loc='center left', bbox_to_anchor=(0.875, 0.5),
               handlelength=1.6, borderaxespad=0.0)
    fig.text(0.005, 0.01, f'eval: {eval_mode}', fontsize=5, color='0.5')

    fig.tight_layout(rect=(0, 0, 0.865, 1))
    stem = os.path.join(
        output_dir, f'learning-curves-{eval_mode}-{label_tag}-{git_hash}'
    )
    fig.savefig(stem + '.png', dpi=300)
    fig.savefig(stem + '.svg')
    plt.close(fig)
    return stem


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Empirical learning curves by subsampling the training '
                    'split of an existing nested-CV run.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--data-dir',      default='data/features',
                   help='Directory containing features-{job_id}.pkl files. '
                        'Globbed non-recursively, so where the features are '
                        'split by noise condition this must name the leaf '
                        'directory (e.g. data/features/n10), not its parent.')
    p.add_argument('--models-pkl',    required=True,
                   help='Results pickle from 03_train_models.py. Supplies '
                        'the train / test split identities and the '
                        'full-training-set hyperparameters.')
    p.add_argument('--output-dir',    default='outputs',
                   help='Directory for the results pickle and figures.')
    p.add_argument('--job-ids',       nargs='+', default=None,
                   help='Restrict to specific job IDs.')
    p.add_argument('--labels',        nargs='+', default=['u_ks', 'kh_ks'],
                   help='Target columns. Must match the --models-pkl run.')
    p.add_argument('--features-hash', default=None,
                   help='Git hash suffix of feature pkl files to load.')
    p.add_argument('--retained-csv',  default=None,
                   help='Steady-state manifest, as passed to '
                        '03_train_models.py. The split is reapplied by '
                        'landscape identity, so this only has to make the '
                        'recorded landscapes loadable.')
    p.add_argument('--models',        nargs='+', default=None,
                   help='Algorithm shortnames to sweep. Default: every '
                        'algorithm in --models-pkl. The sweep costs '
                        'n_models x n_sizes x n_repeats fits.')
    p.add_argument('--n-sizes',       type=int, default=8,
                   help='Points on the geometric size grid. At least 4 are '
                        'needed for the power-law fit.')
    p.add_argument('--min-size',      type=int, default=50,
                   help='Smallest training subsample.')
    p.add_argument('--n-repeats',     type=int, default=10,
                   help='Random subsamples drawn per size.')
    p.add_argument('--eval',          choices=['holdout', 'cv'],
                   default='holdout', dest='eval_mode',
                   help="'holdout' scores on the fixed test split; 'cv' "
                        "scores within each subsample.")
    p.add_argument('--tuning',        choices=['fixed', 'retune'],
                   default='fixed',
                   help="'fixed' reuses the full-training-set "
                        "hyperparameters; 'retune' searches within each "
                        "subsample.")
    p.add_argument('--n-inner',       type=int, default=5,
                   help='Inner folds, used with --tuning retune.')
    p.add_argument('--n-iter',        type=int, default=20,
                   help='Search candidates, used with --tuning retune.')
    p.add_argument('--source-hash-tag', action='store_true',
                   help='Append -src{source_git_hash} before the trailing git '
                        'hash of every output filename, where '
                        '{source_git_hash} is the commit recorded in the '
                        '--models-pkl _meta. Set it when this run is made at '
                        'a different commit from the run it subsamples, so '
                        'that both commits are readable from the filename. '
                        'The source hash is recorded in _meta regardless of '
                        'this flag.')
    p.add_argument('--random-state',  type=int, default=42)
    return p.parse_args()


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    git_hash = _git_hash()

    # 1. Load the nested-CV results and recover the split
    with open(args.models_pkl, 'rb') as fh:
        results = pickle.load(fh)
    meta = results.get('_meta', {})

    pkl_labels = meta.get('label_names', [])
    if pkl_labels and pkl_labels != args.labels:
        raise ValueError(
            f"Label mismatch between --models-pkl and --labels.\n"
            f"  pkl  : {pkl_labels}\n"
            f"  CLI  : {args.labels}\n"
            f"  The curve is only comparable to the run it subsamples."
        )
    if not meta.get('train_ids') or not meta.get('test_ids'):
        raise ValueError(
            f"--models-pkl has no train_ids / test_ids in _meta: "
            f"{args.models_pkl}\n"
            f"  It predates identity-based split records. Re-run "
            f"03_train_models.py to produce a pickle that records them."
        )

    df = load_features(args.data_dir, job_ids=args.job_ids,
                       features_hash=args.features_hash,
                       retained_csv=args.retained_csv)

    # Reapply the split to the loaded frame, then split features from labels:
    # X carries no identifier columns, so the order matters (see
    # pipeline_utils.split_features_labels).
    id_keys = meta.get('id_keys')
    X_train, y_train = split_features_labels(
        select_by_ids(df, meta['train_ids'], id_keys), args.labels)
    X_test,  y_test  = split_features_labels(
        select_by_ids(df, meta['test_ids'], id_keys), args.labels)

    print(f"\nFeatures : {X_train.shape[1]} columns")
    print(f"Targets  : {list(y_train.columns)}")
    print(f"Train    : {len(X_train):,}   Test : {len(X_test):,}")

    # 2. Size grid
    sizes = training_sizes(len(X_train), n_sizes=args.n_sizes,
                           min_size=args.min_size)
    print(f"Sizes    : {sizes.tolist()}")

    # 3. Sweep
    model_names = args.models or [k for k in results if k != '_meta']
    unknown = [m for m in model_names if m not in results]
    if unknown:
        raise ValueError(
            f"--models names algorithms absent from --models-pkl: {unknown}\n"
            f"  Available: {sorted(k for k in results if k != '_meta')}"
        )

    curves = {}
    for reg_name in model_names:
        print(f"\n{'='*60}\n  Algorithm: {reg_name}\n{'='*60}")
        curves[reg_name] = sweep_algorithm(
            reg_name,
            model_hyperparameters(results[reg_name]),
            X_train, y_train, X_test, y_test,
            sizes,
            n_repeats=args.n_repeats,
            eval_mode=args.eval_mode,
            tuning=args.tuning,
            n_inner=args.n_inner,
            n_iter=args.n_iter,
            random_state=args.random_state,
        )
        c = curves[reg_name]
        # Mean across targets drives the summary table; the per-target fits
        # are what the figure overlays, one per panel.
        c['diagnostics'] = plateau_diagnostics(c['fit_sizes'],
                                               c['mean_r2'][:, -1])
        c['diagnostics_by_target'] = {
            col: plateau_diagnostics(c['fit_sizes'], c['mean_r2'][:, t])
            for t, col in enumerate(y_train.columns)
        }

    # 4. Save
    label_tag = '-'.join(args.labels)
    # The -ss tag belongs to the run being subsampled, not to how this script
    # was invoked. Because the split is reapplied by landscape identity, a
    # steady-state run's identities resolve against the unfiltered frame and
    # --retained-csv need not be repeated here; keying the tag off the
    # argument alone would then write untagged outputs for a filtered run and
    # let them collide with an unfiltered one of the same git hash.
    if args.retained_csv or meta.get('retained_csv'):
        label_tag += '-ss'
    # The two tuning modes answer different questions and are meant to be
    # compared, so they must not collide. --eval is already in the stem;
    # --tuning is tagged here on the same principle as -ss, with the default
    # left untagged so that existing filenames are unchanged.
    if args.tuning != 'fixed':
        label_tag += f'-{args.tuning}'
    # The commit of the run that produced --models-pkl, as against git_hash
    # above, which is the commit of this run. It is the immediate parent, one
    # hop back, and is recorded whether or not it is tagged into the filename.
    # The tag sits last so that the pair reads as source then run.
    source_hash = meta.get('git_hash')
    if args.source_hash_tag and source_hash:
        label_tag += f'-src{source_hash}'

    curves['_meta'] = {
        'feature_names': list(X_train.columns),
        'label_names':   list(y_train.columns),
        # Recorded as given, not resolved: an absolute path names this
        # machine's layout and is meaningless wherever the outputs are read.
        'models_pkl':    args.models_pkl,
        'source_git_hash': source_hash,
        # job_id column values, not file identifiers. Do not pass these to
        # --job-ids or to load_features(); see pipeline_utils.load_features.
        'job_ids':       sorted(df['job_id'].unique().tolist()),
        'retained_csv':  args.retained_csv,
        'id_keys':       id_keys,
        'train_ids':     meta['train_ids'],
        'test_ids':      meta['test_ids'],
        'sizes':         sizes.tolist(),
        'n_repeats':     args.n_repeats,
        'eval_mode':     args.eval_mode,
        'tuning':        args.tuning,
        'n_inner':       args.n_inner,
        'n_iter':        args.n_iter,
        'random_state':  args.random_state,
        'git_hash':      git_hash,
        'features_hash': args.features_hash,
    }
    pkl_path = os.path.join(
        args.output_dir,
        f'learning-curves-{args.eval_mode}-{label_tag}-{git_hash}.pkl'
    )
    with open(pkl_path, 'wb') as fh:
        pickle.dump(curves, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nLearning curves saved → {pkl_path}")

    # 5. Plotted points as a table, for replotting without unpickling
    csv_path = pkl_path[:-len('.pkl')] + '.csv'
    write_curve_table(
        {k: v for k, v in curves.items() if k != '_meta'},
        y_train, model_names, csv_path,
    )
    print(f"Curve points saved → {csv_path}")

    # 6. Plot
    plt.close('all')
    stem = plot_learning_curves(
        {k: v for k, v in curves.items() if k != '_meta'},
        y_train, args.output_dir, git_hash, label_tag, args.eval_mode,
        model_order=model_names,
    )
    print(f"Figure saved → {stem}.png / .svg")

    # Summary table
    print("\n── Learning-curve diagnostics (mean across targets) ──")
    print(f"  {'model':<6s}{'R² at n_max':>13s}{'asymptote':>12s}"
          f"{'per +100':>11s}{'to 2x n':>10s}")
    for reg_name in model_names:
        d = curves[reg_name].get('diagnostics', {})
        if 'asymptote' not in d:
            print(f"  {reg_name:<6s}  no power-law fit: "
                  f"{d.get('reason', 'unknown')}")
            continue
        # With no ceiling located, the fit has run away at its right-hand end:
        # the near-interpolated +100 gain still carries, but the gain out to
        # 2x n_max is an extrapolation from that same fit and is withheld
        # rather than printed as a number someone could quote.
        asym = (f"{d['asymptote']:.3f}" if d['asymptote_identified']
                else 'unbounded')
        horizon = (f"{d['gain_to_horizon']:+.4f}"
                   if d['asymptote_identified'] else '-')
        print(f"  {reg_name:<6s}{d['r2_at_n_max']:>13.3f}{asym:>12s}"
              f"{d['gain_per_100']:>+11.4f}{horizon:>10s}")


if __name__ == '__main__':
    main()
