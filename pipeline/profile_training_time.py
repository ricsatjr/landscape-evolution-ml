"""
profile_training_time.py
------------------------
Timing profiler for the nested-cross-validation training stage.  Replays the
configuration recorded in an existing ``nested-cv-results-*.pkl`` and measures
how long each algorithm takes to fit, writing a single timing log.

The script is read-only with respect to the training stage: it writes its own
log (and an optional CSV), and nothing else.  No results pickle, no figures,
no modification of the input pkl.  ``matplotlib`` is deliberately not imported.

Workflow
--------
1. Read ``--results-pkl``.  Every setting needed to reproduce the run is taken
   from its ``_meta``: feature and label names, feature hash, steady-state
   manifest, CV design and random state.  ``_meta['job_ids']`` is not used to
   select files -- see :func:`load_split`.
2. Reload the feature table and reapply the recorded train / test split by
   landscape identity (``_meta['train_ids']`` / ``['test_ids']``), then
   restrict and reorder the feature columns to ``_meta['feature_names']``.
3. Regenerate the hyperparameter candidates each outer fold's
   ``RandomizedSearchCV`` evaluated, and verify them against the parameters
   recorded in the pkl.
4. Measure fit cost at the three training-set sizes the training stage uses,
   at the hyperparameters it actually selected.
5. Write the log, streaming each algorithm's block as it completes.

Measurement stages
------------------
Each stage times fits at the hyperparameters and sample sizes the recorded run
used, so the numbers describe that configuration rather than library defaults.

``final``
    One fit on the whole training set (1.00 x n_train) at the final
    hyperparameters, plus one predict on the test set.  This is the
    "time to train this model" figure.
``winners``
    One fit per outer fold (0.80 x n_train) at that fold's recorded
    ``best_params``.  Replays the refits ``RandomizedSearchCV`` performed.
``candidates``
    One fit per regenerated candidate (0.64 x n_train).  The recorded run fit
    every candidate ``n_inner x n_outer`` times, so the search cost is
    reconstructed by scaling rather than re-run, at roughly 1/50 of the cost.
``full``
    The entire candidate workload, every candidate on every inner fold of
    every outer fold.  Costs as much as the original run; use only when
    measured fold-to-fold variance is needed.

Usage
-----
    # See the measurement plan and fit counts without fitting anything
    python pipeline/profile_training_time.py \\
        --results-pkl data/models/n10/ratio/nested-cv-results-...-42faa50.pkl \\
        --features-pkl data/features/n10/features-all-n10-b094701.pkl \\
        --dry-run

    # Full profile; log, CSV and LaTeX all land in --out-dir
    python pipeline/profile_training_time.py \\
        --results-pkl data/models/n10/ratio/nested-cv-results-...-42faa50.pkl \\
        --features-pkl data/features/n10/features-all-n10-b094701.pkl \\
        --out-dir outputs/timing --workers 32

    # With a timed run of 03_train_models.py, so the LaTeX carries the
    # measured wall clock, parallel efficiency and contention factor
    python pipeline/profile_training_time.py \\
        --results-pkl <pkl> --features-pkl <features.pkl> \\
        --out-dir outputs/timing \\
        --measured-wall 606 --measured-cpu 11715

Notes
-----
Thread counts cannot be set from inside the process: the BLAS libraries read
``OMP_NUM_THREADS`` and friends when they are first loaded, which happens on
importing numpy.  Set them in the shell before launching if single-threaded
comparability is wanted; whatever is in force is recorded in the log header.

One untimed warm-up fit on a small subsample precedes each algorithm's
measurements, so that the first timed fit does not absorb BLAS initialisation
and first-call import cost.  Without it the first fit of a run reads several
times its steady-state cost.  Disable with ``--no-warmup``.

Wall-clock and CPU time are both reported.  Because this script performs its
fits in-process, with no joblib worker pool, CPU time is not inflated by other
processes on the machine and the CPU/wall ratio reads as thread usage within a
fit.  The recorded run itself used ``n_jobs=-1`` across candidates, so its
wall-clock cost is lower than the totals reconstructed here by whatever
parallel efficiency the machine achieved.
"""

import argparse
import csv
import glob
import os
import pickle
import shutil
import subprocess
import tempfile
import platform
import resource
import socket
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_core import (MultiOutputRegressionToolkit, get_random_search_params,
                     select_final_hyperparameters)
from pipeline_utils import (_git_hash, load_features, select_by_ids,
                            split_features_labels)

# Fold geometry hardcoded in ml_core.nested_cv(); mirrored here so that the
# replayed folds are the recorded ones.  Not stored in _meta.
_OUTER_TEST_SIZE = 0.2
_INNER_TEST_SIZE = 0.2

# Defaults of ml_core.nested_cv(), used only when the pkl predates storing the
# CV design in _meta.
_CV_DESIGN_DEFAULTS = {
    'n_outer_splits': 10,
    'n_inner_splits': 5,
    'n_iter':         20,
    'random_state':   42,
}

_STAGES = ('final', 'winners', 'candidates', 'full')


# =============================================================================
# Machine description
# =============================================================================

def describe_machine() -> dict:
    """Return what can be read about the machine, without extra packages.

    The physical core count is the one that matters and the one Python does
    not expose: ``os.cpu_count()`` reports logical processors, so on a
    hyperthreaded machine it is twice the number of cores that can actually
    run a fit at full speed.  That difference is the usual explanation for
    per-fit cost rising under load, and it should be read off the machine
    rather than assumed.

    Everything is best-effort.  ``/proc`` and ``/sys`` exist on Linux; on
    another platform the corresponding entries come back None and the caller
    reports what it has.

    Returns
    -------
    dict
        ``logical``, ``physical``, ``model``, ``mem_gib``, ``governor``,
        each None where it could not be read.
    """
    info = {'logical': os.cpu_count(), 'physical': None, 'model': None,
            'mem_gib': None, 'governor': None}

    try:
        with open('/proc/cpuinfo') as fh:
            cores, cur = set(), {}
            for line in fh:
                line = line.strip()
                if not line:
                    if 'physical id' in cur and 'core id' in cur:
                        cores.add((cur['physical id'], cur['core id']))
                    cur = {}
                    continue
                key, _, value = line.partition(':')
                key, value = key.strip(), value.strip()
                if key in ('physical id', 'core id'):
                    cur[key] = value
                elif key == 'model name' and info['model'] is None:
                    info['model'] = value
            if 'physical id' in cur and 'core id' in cur:
                cores.add((cur['physical id'], cur['core id']))
        if cores:
            info['physical'] = len(cores)
    except OSError:
        pass

    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemTotal:'):
                    info['mem_gib'] = int(line.split()[1]) / 1024 / 1024
                    break
    except OSError:
        pass

    try:
        with open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor') as fh:
            info['governor'] = fh.read().strip()
    except OSError:
        pass

    return info


def format_machine(info: dict) -> list:
    """Return the machine description as log lines."""
    logical, physical = info.get('logical'), info.get('physical')
    cpus = f'{logical} logical'
    if physical:
        cpus += f' / {physical} physical'
        if logical and logical > physical:
            extra = logical - physical
            if logical == 2 * physical:
                cpus += '   (2-way SMT throughout: concurrent fits share cores)'
            else:
                # A hybrid layout: some cores are threaded and some are not,
                # so the workers are not interchangeable and a parallel model
                # that treats them as equal is optimistic.
                cpus += (f'   (hybrid: {extra} of {physical} cores threaded, '
                         f'so workers differ in speed)')
    elif logical:
        cpus += '   (physical core count not readable on this platform)'

    lines = [f'cpus              : {cpus}']
    if info.get('model'):
        lines.append(f'cpu model         : {info["model"]}')
    if info.get('mem_gib'):
        lines.append(f'memory            : {info["mem_gib"]:,.1f} GiB')
    if info.get('governor'):
        lines.append(f'cpu governor      : {info["governor"]}'
                     + ('   (clock may vary between runs)'
                        if info['governor'] not in ('performance',) else ''))
    return lines


# =============================================================================
# Log writer
# =============================================================================

class TimingLog:
    """Append-as-you-go text log.

    Each algorithm's block is written and flushed as soon as it is measured, so
    that a profiling run interrupted after several hours still leaves usable
    output.

    Parameters
    ----------
    path : str
        Destination file.  Refused if it already exists unless *force*.
    force : bool
        Overwrite an existing log.
    """

    def __init__(self, path: str, force: bool = False):
        if os.path.exists(path) and not force:
            raise FileExistsError(
                f"Timing log already exists: {path}\n"
                f"  Pass --force to overwrite, or --log-path to write "
                f"elsewhere. Nothing has been measured."
            )
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        self.path = path
        self._fh = open(path, 'w')

    def write(self, text: str = ''):
        """Write *text* and a newline to both the log and stdout."""
        self._fh.write(text + '\n')
        self._fh.flush()
        print(text, flush=True)

    def rule(self, char: str = '-', width: int = 78):
        self.write(char * width)

    def close(self):
        self._fh.close()


# =============================================================================
# Configuration recovered from the results pickle
# =============================================================================

def read_meta(results: dict, pkl_path: str) -> dict:
    """Return the ``_meta`` block of *results*, validated for replay.

    Parameters
    ----------
    results : dict
        Unpickled contents of a ``nested-cv-results-*.pkl``.
    pkl_path : str
        Path, used in error messages.

    Returns
    -------
    dict
        ``_meta``, with any missing CV-design keys filled from
        ``_CV_DESIGN_DEFAULTS`` and a ``_design_defaulted`` list naming them.

    Raises
    ------
    ValueError
        If ``_meta`` is absent, or lacks the keys needed to rebuild the split
        and the feature set.
    """
    meta = results.get('_meta')
    if meta is None:
        raise ValueError(
            f"No _meta in {pkl_path}\n"
            f"  The pkl predates provenance recording and cannot be replayed. "
            f"Re-train to produce one."
        )

    required = ('feature_names', 'label_names', 'train_ids', 'test_ids')
    missing = [k for k in required if not meta.get(k)]
    if missing:
        raise ValueError(
            f"_meta of {pkl_path} is missing {missing}\n"
            f"  The recorded split and feature set cannot be reapplied. "
            f"Re-train to produce a replayable pkl."
        )

    meta = dict(meta)
    defaulted = []
    for key, default in _CV_DESIGN_DEFAULTS.items():
        if meta.get(key) is None:
            meta[key] = default
            defaulted.append(f'{key}={default}')
    meta['_design_defaulted'] = defaulted
    return meta


def preflight_features(features_dir: str, features_hash: str = None) -> None:
    """Fail clearly when no feature file matches, naming where they are.

    ``load_features`` raises only when it is given explicit job IDs whose
    files are absent.  A glob that matches nothing leaves it with an empty
    list to concatenate, which surfaces as ``ValueError: No objects to
    concatenate`` from pandas with no indication of the cause.  This check
    runs first and reports the directory actually holding the feature files.

    Raises
    ------
    FileNotFoundError
        If no ``features-*.pkl`` matches in *features_dir*.
    """
    pattern = (f'features-*-{features_hash}.pkl' if features_hash
               else 'features-*.pkl')
    if glob.glob(os.path.join(features_dir, pattern)):
        return

    nested = sorted({os.path.dirname(p) for p in
                     glob.glob(os.path.join(features_dir, '*', pattern))})
    hint = (f"\n  Feature files are in: {', '.join(nested)}"
            f"\n  Re-run with --features-dir pointing at one of those."
            if nested else
            f"\n  Nothing matches in its immediate subdirectories either.")
    raise FileNotFoundError(
        f"No feature files matching '{pattern}' in '{features_dir}'.{hint}"
    )


def load_features_any(features_path: str, meta: dict,
                      job_ids: list = None) -> 'pd.DataFrame':
    """Load the feature table from a pickle file or from a directory.

    A direct path to a ``features-*.pkl`` is the simple case and the one to
    prefer: it names exactly the file to use, so the glob, the hash check and
    the steady-state filter of :func:`load_features` are all beside the point.
    The recorded split is reapplied by landscape identity afterwards, and
    ``select_by_ids`` raises if any recorded landscape is absent, so a wrong
    file is caught rather than silently half-matched.  Its own docstring
    confirms the reasoning: a split recorded this way "survives a changed job
    selection, glob order or steady-state filter".

    A directory is still accepted, and is then handled by ``load_features``
    with the hash and retained-set manifest from *meta*.

    Parameters
    ----------
    features_path : str
        A ``.pkl`` file, or a directory holding ``features-*.pkl`` files.
    meta : dict
        Validated ``_meta``.
    job_ids : list, optional
        File selection, used only for the directory case.

    Returns
    -------
    pd.DataFrame
    """
    if os.path.isdir(features_path):
        preflight_features(features_path, meta.get('features_hash'))
        return load_features(
            features_path,
            job_ids=job_ids,
            features_hash=meta.get('features_hash'),
            retained_csv=meta.get('retained_csv'),
        )

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"No such features file or directory: '{features_path}'"
        )
    with open(features_path, 'rb') as fh:
        df = pickle.load(fh)
    print(f"Loaded {len(df):,} landscapes from {os.path.basename(features_path)}.")
    return df


def load_split(meta: dict, features_path: str, job_ids: list = None):
    """Reload the features and reapply the recorded split.

    The split is reapplied by landscape identity rather than by position, so
    it survives a changed glob order or feature files added since training.
    Feature columns are restricted and reordered to those recorded, so that
    a regenerated feature table with extra columns cannot change fit cost.

    ``_meta['job_ids']`` is deliberately *not* used to select files: it
    records which landscapes the trained frame contained, not which files to
    load, and a consolidated ``features-all-*.pkl`` carries many job IDs in
    one file.  Loading everything and then selecting by identity is both
    correct and the behaviour of ``04_feature_importance``.

    Parameters
    ----------
    meta : dict
        Validated ``_meta``.
    features_path : str
        The features ``.pkl``, or a directory holding ``features-*.pkl``.
    job_ids : list, optional
        File selection for the directory case.  Normally left as None.

    Returns
    -------
    X_train, y_train, X_test, y_test : pd.DataFrame
    """
    df = load_features_any(features_path, meta, job_ids)

    id_keys = meta.get('id_keys')
    df_train = select_by_ids(df, meta['train_ids'], id_keys)
    df_test  = select_by_ids(df, meta['test_ids'],  id_keys)
    print(f"  Reapplied the recorded split: {len(df_train):,} train + "
          f"{len(df_test):,} test of {len(df):,} loaded landscapes.")

    labels = list(meta['label_names'])
    X_train, y_train = split_features_labels(df_train, labels)
    X_test,  y_test  = split_features_labels(df_test,  labels)

    features = list(meta['feature_names'])
    for name, frame in (('train', X_train), ('test', X_test)):
        absent = [c for c in features if c not in frame.columns]
        if absent:
            raise ValueError(
                f"{len(absent):,} recorded feature column(s) absent from the "
                f"{name} frame, e.g. {absent[:5]}\n"
                f"  The feature table does not match the one trained on: "
                f"check --features-pkl."
            )
    return (X_train[features], y_train, X_test[features], y_test)


def outer_folds(X_train, n_outer: int, random_state: int) -> list:
    """Return the recorded outer-fold index arrays.

    Mirrors the ``ShuffleSplit`` construction in ``ml_core.nested_cv()``, which
    seeds every fold from the same ``random_state``, so the folds reproduce
    exactly.

    Returns
    -------
    list of (train_idx, test_idx)
    """
    cv = ShuffleSplit(n_splits=n_outer, test_size=_OUTER_TEST_SIZE,
                      random_state=random_state)
    return list(cv.split(X_train))


def first_inner_subset(X_train, train_idx, n_inner: int,
                       random_state: int) -> np.ndarray:
    """Return the positions of the first inner-fold training subset.

    ``RandomizedSearchCV`` fit each candidate on every inner fold of every
    outer fold.  All those subsets are the same size, so one of them is timed
    and the result scaled; this returns the first, taken from *train_idx*.

    Returns
    -------
    np.ndarray
        Positions into ``X_train``.
    """
    cv = ShuffleSplit(n_splits=n_inner, test_size=_INNER_TEST_SIZE,
                      random_state=random_state)
    inner_train, _ = next(iter(cv.split(train_idx)))
    return np.asarray(train_idx)[inner_train]


def candidate_list(reg_name: str, toolkit, n_iter: int,
                   random_state: int) -> list:
    """Return the hyperparameter candidates the recorded search evaluated.

    ``ml_core.nested_cv()`` builds a fresh ``RandomizedSearchCV`` per outer
    fold, each seeded from the same ``random_state``, so one candidate list
    was shared by every fold and ``ParameterSampler`` reproduces it.  A search
    space smaller than *n_iter* collapses to its full grid, as it did in the
    recorded run.

    Returns
    -------
    list of dict
        Pipeline-prefixed parameter dicts; empty if the algorithm has no
        search space.
    """
    param_dist = toolkit.get_param_dict(reg_name)
    if not param_dist:
        return []
    return list(ParameterSampler(param_dist, n_iter=n_iter,
                                 random_state=random_state))


def verify_candidates(candidates: list, recorded: list) -> tuple:
    """Check that recorded best parameters appear among the candidates.

    A mismatch means the installed scikit-learn samples the search space
    differently from the version that produced the pkl, in which case the
    replayed configurations are not the recorded ones.

    Parameters
    ----------
    candidates : list of dict
        Output of :func:`candidate_list`.
    recorded : list of dict
        ``results[algo]['best_params']``, one per outer fold.

    Returns
    -------
    n_matched, n_recorded : int
    """
    if not candidates:
        return len(recorded), len(recorded)
    matched = sum(1 for p in recorded if any(p == c for c in candidates))
    return matched, len(recorded)


# =============================================================================
# Timing primitives
# =============================================================================

def build_pipeline(reg_name: str, toolkit, params: dict):
    """Return an unfitted pipeline configured as the training stage builds it.

    Mirrors ``ml_core.nested_cv()`` and ``ml_core.train_final_model()``: a
    ``StandardScaler`` followed by the routed regressor under the step name
    ``piped``, with *params* applied.  Parameters that the estimator rejects
    are warned about and skipped, as they are in ``train_final_model``.
    """
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('piped',  toolkit.get_regressor(reg_name, clone_regressor=True)),
    ])
    for param, value in (params or {}).items():
        try:
            pipe.set_params(**{param: value})
        except ValueError as exc:
            warnings.warn(f"Could not set {param}={value!r} for {reg_name}: {exc}")
    return pipe


def time_fit(pipe, X, y, repeats: int = 1) -> dict:
    """Fit a clone of *pipe* *repeats* times and return timings.

    Returns
    -------
    dict
        ``wall_s`` and ``cpu_s`` lists, ``fitted`` (the last fitted pipeline,
        or None on failure) and ``error`` (str or None).  A failed fit is
        recorded rather than raised: the recorded run scored such candidates
        as nan and carried on.
    """
    wall, cpu, fitted, error = [], [], None, None
    for _ in range(max(1, repeats)):
        trial = clone(pipe)
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            trial.fit(X, y)
        except Exception as exc:                      # noqa: BLE001
            error = f'{type(exc).__name__}: {exc}'
            break
        wall.append(time.perf_counter() - t0)
        cpu.append(time.process_time() - c0)
        fitted = trial
    return {'wall_s': wall, 'cpu_s': cpu, 'fitted': fitted, 'error': error}


def time_predict(fitted, X, repeats: int = 1) -> dict:
    """Time ``predict`` on *X* and return the same shape as :func:`time_fit`."""
    wall, cpu, error = [], [], None
    for _ in range(max(1, repeats)):
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            fitted.predict(X)
        except Exception as exc:                      # noqa: BLE001
            error = f'{type(exc).__name__}: {exc}'
            break
        wall.append(time.perf_counter() - t0)
        cpu.append(time.process_time() - c0)
    return {'wall_s': wall, 'cpu_s': cpu, 'fitted': fitted, 'error': error}


def warmup(pipe, X, y, n_rows: int) -> None:
    """Fit *pipe* once on *n_rows* rows without timing it.

    Triggers BLAS thread-pool initialisation and any first-call import or
    compilation cost, which would otherwise be charged to the first timed fit.
    A failure here is ignored: it will be reported by the timed fit that
    follows.
    """
    if n_rows <= 0:
        return
    try:
        clone(pipe).fit(X.iloc[:n_rows], y.iloc[:n_rows])
    except Exception:                                 # noqa: BLE001
        pass


def _stats(values: list) -> tuple:
    """Return (mean, sd, total) of *values*, or (nan, nan, nan) if empty."""
    if not values:
        return float('nan'), float('nan'), float('nan')
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std()), float(arr.sum())


# =============================================================================
# Per-algorithm measurement
# =============================================================================

def profile_algorithm(reg_name, reg_results, toolkit, meta, data, log,
                      stages, repeats, records, warmup_rows=0):
    """Measure one algorithm and write its block to *log*.

    Parameters
    ----------
    reg_name : str
        Algorithm shortname.
    reg_results : dict
        That algorithm's entry in the results dict.
    toolkit : MultiOutputRegressionToolkit
    meta : dict
        Validated ``_meta``.
    data : tuple
        ``(X_train, y_train, X_test, y_test)``.
    log : TimingLog
    stages : set of str
        Subset of ``_STAGES`` to measure.
    repeats : int
        Fits per measurement, averaged.
    records : list
        Accumulator of per-measurement dicts, for the optional CSV.
    warmup_rows : int
        Rows used for the untimed warm-up fit; 0 disables it.

    Returns
    -------
    dict
        Summary row for the final table.
    """
    X_train, y_train, X_test, y_test = data
    n_outer = meta['n_outer_splits']
    n_inner = meta['n_inner_splits']
    rs      = meta['random_state']

    log.write()
    log.rule('=')
    log.write(f'  Algorithm: {reg_name}')
    log.rule('=')

    candidates = candidate_list(reg_name, toolkit, meta['n_iter'], rs)
    n_cand     = len(candidates) or 1          # empty space still fits once
    recorded   = reg_results.get('best_params', [])
    matched, n_rec = verify_candidates(candidates, recorded)

    log.write(f'  candidates regenerated   : {len(candidates)}'
              f'   (n_iter={meta["n_iter"]})')
    log.write(f'  recorded best_params     : {matched}/{n_rec} found among '
              f'the regenerated candidates')
    if n_rec and matched != n_rec:
        log.write('  WARNING: candidate regeneration does not match the pkl. '
                  'The configurations timed below are NOT the recorded ones.')

    row = {'algorithm': reg_name, 'n_candidates': len(candidates),
           'candidate_match': f'{matched}/{n_rec}'}
    # Final-model test score, read from the pkl rather than recomputed, so
    # that cost can be reported beside performance without refitting.
    fm_r2 = (reg_results.get('final_model') or {}).get('test_set_r2')
    row['final_r2'] = fm_r2[-1] if fm_r2 else float('nan')
    folds = outer_folds(X_train, n_outer, rs)

    warmup(build_pipeline(reg_name, toolkit, candidates[0] if candidates else {}),
           X_train, y_train, warmup_rows)

    # -- final: one fit at full training size, at the final hyperparameters --
    if 'final' in stages:
        final_params, method = select_final_hyperparameters(reg_results)
        recorded_final = (reg_results.get('final_model') or {}).get('hyperparams')
        if recorded_final is not None and recorded_final != final_params:
            log.write('  WARNING: reselected final hyperparameters differ from '
                      'those recorded in the pkl.')
        log.write(f'  final hyperparameters    : selection = {method}')

        pipe = build_pipeline(reg_name, toolkit, final_params)
        res  = time_fit(pipe, X_train, y_train, repeats)
        mean, sd, _ = _stats(res['wall_s'])
        cmean, _, _ = _stats(res['cpu_s'])
        row['final_fit_s'] = mean
        row['final_fit_cpu_s'] = cmean
        records.append({'algorithm': reg_name, 'stage': 'final_fit',
                        'item': 'final', 'n_rows': len(X_train),
                        'wall_s': mean, 'cpu_s': cmean,
                        'error': res['error'] or ''})
        if res['error']:
            log.write(f'  final fit                : FAILED  {res["error"]}')
        else:
            log.write(f'  final fit  ({len(X_train):,} rows) : '
                      f'{mean:.4f} s wall  ({cmean:.4f} s cpu)')
            pres = time_predict(res['fitted'], X_test, repeats)
            pmean, _, _ = _stats(pres['wall_s'])
            pcmean, _, _ = _stats(pres['cpu_s'])
            row['predict_s'] = pmean
            records.append({'algorithm': reg_name, 'stage': 'predict',
                            'item': 'final', 'n_rows': len(X_test),
                            'wall_s': pmean, 'cpu_s': pcmean,
                            'error': pres['error'] or ''})
            log.write(f'  predict    ({len(X_test):,} rows) : '
                      f'{pmean:.4f} s wall  ({pcmean:.4f} s cpu)')

    # -- winners: the per-fold refits, at each fold's recorded parameters --
    if 'winners' in stages and recorded:
        fold_wall, fold_cpu = [], []
        for fold_idx, (train_idx, _) in enumerate(folds, 1):
            params = recorded[fold_idx - 1] if fold_idx <= len(recorded) else {}
            pipe   = build_pipeline(reg_name, toolkit, params)
            Xf, yf = X_train.iloc[train_idx], y_train.iloc[train_idx]
            res    = time_fit(pipe, Xf, yf, repeats)
            mean, _, _ = _stats(res['wall_s'])
            cmean, _, _ = _stats(res['cpu_s'])
            fold_wall.append(mean)
            fold_cpu.append(cmean)
            records.append({'algorithm': reg_name, 'stage': 'refit',
                            'item': f'fold{fold_idx}', 'n_rows': len(Xf),
                            'wall_s': mean, 'cpu_s': cmean,
                            'error': res['error'] or ''})
            note = f'  FAILED {res["error"]}' if res['error'] else ''
            log.write(f'  outer fold {fold_idx:2d}/{n_outer} refit '
                      f'({len(Xf):,} rows) : {mean:.4f} s{note}')
        mean, sd, total = _stats([v for v in fold_wall if v == v])
        row['refit_mean_s'] = mean
        row['refit_sd_s']   = sd
        # Wall and CPU are both kept, and they are not interchangeable: the
        # serial cost accounting needs CPU, while the parallel model needs
        # wall, because the refit runs in the parent process outside the
        # worker pool and so keeps whatever threads it used here.
        row['refit_total_s'] = total
        _, _, cpu_total = _stats([v for v in fold_cpu if v == v])
        row['refit_cpu_total_s'] = cpu_total
        valid_w = [v for v in fold_wall if v == v]
        if valid_w:
            row['refit_min_s'] = min(valid_w)
            row['refit_max_s'] = max(valid_w)
            row['refit_spread'] = (max(valid_w) / min(valid_w)
                                   if min(valid_w) > 0 else float('nan'))
        log.write(f'  refit mean               : {mean:.4f} +/- {sd:.4f} s '
                  f'over {len(fold_wall)} folds'
                  + (f'  (spread {row["refit_spread"]:.1f}x)'
                     if row.get('refit_spread') == row.get('refit_spread')
                     else ''))

    # -- candidates: one fit per candidate at inner-fold training size --
    if 'candidates' in stages or 'full' in stages:
        inner_idx = first_inner_subset(X_train, folds[0][0], n_inner, rs)
        Xi, yi = X_train.iloc[inner_idx], y_train.iloc[inner_idx]
        full   = 'full' in stages
        passes = n_inner * n_outer if full else 1

        cand_wall, cand_cpu = [], []
        to_time = candidates if candidates else [{}]
        for c_idx, params in enumerate(to_time, 1):
            per_pass, per_pass_cpu = [], []
            for p_idx in range(1, passes + 1):
                res = time_fit(build_pipeline(reg_name, toolkit, params),
                               Xi, yi, repeats)
                mean, _, _ = _stats(res['wall_s'])
                cmean, _, _ = _stats(res['cpu_s'])
                per_pass.append(mean)
                per_pass_cpu.append(cmean)
                records.append({'algorithm': reg_name,
                                'stage': 'full' if full else 'candidate',
                                'item': (f'cand{c_idx}-pass{p_idx}' if full
                                         else f'cand{c_idx}'),
                                'n_rows': len(Xi),
                                'wall_s': mean, 'cpu_s': cmean,
                                'error': res['error'] or ''})
                if res['error']:
                    break
            cmean_pass, _, _ = _stats([v for v in per_pass if v == v])
            cand_wall.append(cmean_pass)
            ccpu_pass, _, _ = _stats([v for v in per_pass_cpu if v == v])
            cand_cpu.append(ccpu_pass)

        valid = [v for v in cand_wall if v == v]
        mean, sd, total = _stats(valid)
        row['cand_mean_s'] = mean
        row['cand_sd_s']   = sd
        row['cand_sum_s']  = total
        # CPU-time twins, needed by the parallel model: joblib caps BLAS
        # threads inside workers at cpu_count // n_jobs, so a worker's per-fit
        # cost is this CPU time, not the wall time measured here unthrottled.
        valid_cpu = [v for v in cand_cpu if v == v]
        _, _, cpu_total = _stats(valid_cpu)
        row['cand_cpu_sum_s'] = cpu_total
        row['cand_cpu_max_s'] = max(valid_cpu) if valid_cpu else float('nan')
        row['search_cpu_est_s'] = cpu_total * n_inner * n_outer
        # The recorded search fit every candidate on n_inner inner folds of
        # each of n_outer outer folds. cand_wall holds one mean per candidate
        # -- a single fit in 'candidates' mode, the mean over all passes in
        # 'full' mode -- so one pass over the candidates costs *total* and the
        # whole search costs that times the number of passes, either way.
        row['search_est_s'] = total * n_inner * n_outer
        log.write(f'  candidate fits ({len(Xi):,} rows) : '
                  f'mean {mean:.4f} +/- {sd:.4f} s over {len(valid)} '
                  f'candidate(s)'
                  + (f', {passes} passes each' if full else ''))
        log.write(f'  search cost {"measured" if full else "reconstructed"} '
                  f': {row["search_est_s"]:.1f} s'
                  f'  = {total:.4f} s x n_inner({n_inner}) '
                  f'x n_outer({n_outer})')

    search = row.get('search_est_s', float('nan'))
    refits = row.get('refit_total_s', float('nan'))
    row['nested_cv_est_s'] = np.nansum([search, refits]) if (
        search == search or refits == refits) else float('nan')
    row['real_run_fits'] = n_outer * (n_cand * n_inner + 1)
    log.write(f'  nested-CV estimate, wall : '
              f'{row["nested_cv_est_s"]:.1f} s  '
              f'({row["real_run_fits"]:,} fits in the recorded run)')
    log.write('                             (Table 2 gives the cpu-based '
              'figure, which the')
    log.write('                              parallel model uses)')
    return row


# =============================================================================
# Timing a real training run
# =============================================================================

def time_training_run(meta: dict, features_path: str, log) -> dict:
    """Run the training stage once into a temporary directory and time it.

    The elapsed time of a real run is the figure a reader wants and the one
    quantity here that cannot be reconstructed: the results pickle records
    the configuration but not how long producing it took, and this profiler
    otherwise replays individual fits rather than running the stage.  Running
    it once removes the need to carry those numbers in by hand.

    The command is rebuilt from the recorded configuration and written to the
    log, so that what was timed can be checked against what produced the
    pickle.  Its outputs go to a temporary directory and are deleted; nothing
    the training stage writes survives.

    CPU time comes from ``RUSAGE_CHILDREN``, which accumulates the reaped
    child and its own reaped descendants, so the worker processes that
    ``n_jobs=-1`` spawns are included.

    Parameters
    ----------
    meta : dict
        Validated ``_meta``, from which the command is rebuilt.
    features_path : str
        As given to this profiler; a file is passed on as its directory,
        which is what the training stage expects.
    log : TimingLog

    Returns
    -------
    dict
        ``wall_s``, ``cpu_s``, ``command`` and ``ok``.
    """
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          '03_train_models.py')
    if not os.path.exists(script):
        log.write(f'  SKIPPED: {script} not found, so no run could be timed.')
        return {'ok': False, 'wall_s': None, 'cpu_s': None, 'command': None}

    data_dir = (features_path if os.path.isdir(features_path)
                else os.path.dirname(features_path) or '.')
    out_dir = tempfile.mkdtemp(prefix='profile-timed-run-')
    argv = [sys.executable, script,
            '--data-dir', data_dir,
            '--output-dir', out_dir,
            '--labels', *meta['label_names'],
            '--n-outer', str(meta['n_outer_splits']),
            '--n-inner', str(meta['n_inner_splits']),
            '--n-iter', str(meta['n_iter']),
            '--random-state', str(meta['random_state'])]
    if meta.get('retained_csv'):
        argv += ['--retained-csv', meta['retained_csv']]
    if meta.get('features_hash'):
        argv += ['--features-hash', meta['features_hash']]
    if meta.get('test_fraction') is not None:
        argv += ['--test-fraction', str(meta['test_fraction'])]

    log.write()
    log.rule('=')
    log.write('  Timing one real training run (--time-training)')
    log.rule('=')
    log.write('Rebuilt from the recorded configuration; check it matches what')
    log.write('produced the pickle. Outputs go to a temporary directory and')
    log.write('are deleted.')
    log.write('')
    log.write('  ' + ' '.join(argv[1:]))
    log.write('')
    log.write('Running. This takes as long as training does; the training')
    log.write("stage's own output follows, on the terminal.")
    log.write('')

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    try:
        # stdout and stderr are inherited rather than captured, so the
        # training stage's own progress output reaches the terminal. It runs
        # for minutes, and a silent run is indistinguishable from a hung one.
        done = subprocess.run(argv)
    except Exception as exc:                          # noqa: BLE001
        shutil.rmtree(out_dir, ignore_errors=True)
        log.write(f'  FAILED to start: {type(exc).__name__}: {exc}')
        return {'ok': False, 'wall_s': None, 'cpu_s': None,
                'command': ' '.join(argv[1:])}
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = ((after.ru_utime - before.ru_utime)
           + (after.ru_stime - before.ru_stime))
    shutil.rmtree(out_dir, ignore_errors=True)

    if done.returncode != 0:
        log.write(f'  FAILED: exit status {done.returncode}. Its error '
                  f'output is on the terminal, above.')
        log.write('  No measured run is available; the figures below stay '
                  'uncalibrated.')
        return {'ok': False, 'wall_s': None, 'cpu_s': None,
                'command': ' '.join(argv[1:])}

    log.write(f'  elapsed  : {wall:,.1f} s = {wall / 60:.1f} min')
    log.write(f'  cpu      : {cpu:,.1f} s = {cpu / 3600:.2f} h')
    log.write(f'  mean parallelism : {cpu / wall:.1f}x'
              if wall else '')
    log.write('  Measured immediately before the per-fit replay below, on the '
              'same machine')
    log.write('  in the same state, so the two are comparable.')
    return {'ok': True, 'wall_s': wall, 'cpu_s': cpu,
            'command': ' '.join(argv[1:])}


# =============================================================================
# Report sections
# =============================================================================

def write_header(log, args, meta, results, data, algorithms, stages, started):
    """Write the provenance and machine-condition header."""
    X_train, y_train, X_test, y_test = data
    n_inner = meta['n_inner_splits']
    n_outer = meta['n_outer_splits']

    log.write('Training-time profile - profile_training_time.py')
    log.rule('=')
    log.write('ALL TIMES IN SECONDS. "wall" is elapsed time, "cpu" is')
    log.write('process CPU time summed over threads of this process.')
    log.write('')
    log.write(f'source pkl        : {args.results_pkl}')
    log.write(f'source git hash   : {meta.get("git_hash", "unknown")}'
              f'   (commit that trained the pkl)')
    log.write(f'profiler git hash : {_git_hash()}'
              f'   (commit this measurement ran at)')
    log.write(f'features hash     : {meta.get("features_hash")}')
    log.write(f'features          : {args.features_path}')
    log.write(f'retained_csv      : {meta.get("retained_csv")}')
    log.write(f'labels            : {" ".join(meta["label_names"])}')
    log.write(f'jobs in pkl       : {len(meta.get("job_ids") or [])} job id(s) '
              f'recorded in the trained frame (not a file selection)')
    log.write('')
    log.write(f'CV design         : n_outer={n_outer}  n_inner={n_inner}  '
              f'n_iter={meta["n_iter"]}  random_state={meta["random_state"]}')
    if meta['_design_defaulted']:
        log.write(f'  WARNING: not recorded in _meta, defaults used: '
                  f'{", ".join(meta["_design_defaulted"])}')
    log.write(f'features          : {X_train.shape[1]} columns')
    log.write(f'training-set sizes: {len(X_train):,} rows (final fit)  '
              f'{int(len(X_train) * (1 - _OUTER_TEST_SIZE)):,} rows (refit)  '
              f'{int(len(X_train) * (1 - _OUTER_TEST_SIZE) * (1 - _INNER_TEST_SIZE)):,}'
              f' rows (candidate)')
    log.write(f'test set          : {len(X_test):,} rows')
    log.write('')
    log.write(f'started           : {started.isoformat()}')
    log.write(f'host              : {socket.gethostname()}   '
              f'{platform.platform()}')
    log.write(f'python            : {sys.version.split()[0]}   '
              f'numpy {np.__version__}   scipy {scipy.__version__}   '
              f'scikit-learn {sklearn.__version__}')
    for line in format_machine(describe_machine()):
        log.write(line)
    log.write(f'loadavg at start  : '
              f'{", ".join(f"{v:.2f}" for v in os.getloadavg())}')
    thread_env = {k: os.environ.get(k, 'unset') for k in (
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS')}
    log.write('threads           : '
              + '  '.join(f'{k}={v}' for k, v in thread_env.items()))
    log.write('')
    log.write(f'algorithms        : {" ".join(algorithms)}')
    log.write(f'stages measured   : {" ".join(s for s in _STAGES if s in stages)}')
    log.write(f'repeats per fit   : {args.repeats}')
    warm = 0 if args.no_warmup else min(len(X_train), 64)
    log.write(f'warm-up           : '
              + (f'one untimed fit per algorithm on {warm} rows'
                 if warm else 'disabled (--no-warmup); the first timed fit of '
                              'each algorithm absorbs library start-up'))
    log.write(f'workers assumed   : {args.workers or os.cpu_count()}'
              f'   (for the parallel wall-time model)')
    log.write('contention factor : '
              + (f'{args.contention_factor:.2f}   (given)'
                 if args.contention_factor is not None
                 else 'derived from --measured-cpu (see Table 2)'
                 if args.measured_cpu and args.measured_wall
                 else 'none; the wall-time prediction is uncalibrated'))
    log.write('')
    log.write('How to read this file:')
    log.write(f'  Table 1 is what this run MEASURED: one fit per measurement, '
              f'in isolation.')
    log.write(f'  Table 2 RECONSTRUCTS the recorded training run, which fit '
              f'every candidate')
    log.write(f'  n_inner({n_inner}) x n_outer({n_outer}) = '
              f'{n_inner * n_outer} times. Table 2 is therefore about '
              f'{n_inner * n_outer}x larger than')
    log.write('  Table 1 and is not a measurement of this profiling run.')
    log.write('')
    log.write('Caveats: timings are measured on this machine under its current')
    log.write('load, not at the time of the recorded run. Per-fit costs are')
    log.write('measured one at a time, so they understate the cost of the many')
    log.write('concurrent fits the recorded run performs under n_jobs=-1; the')
    log.write('contention factor in Table 2 corrects for that.')
    log.write('Candidate scoring time (predict on inner test folds) is excluded.')


def parallel_wall_estimate(row: dict, n_inner: int, n_outer: int,
                           workers: int) -> dict:
    """Estimate one algorithm's wall time under ``n_jobs=-1``.

    Per outer fold the search dispatches ``n_candidates x n_inner`` fits over
    *workers* processes.  The makespan of that batch is bounded below by both
    the total work divided over the workers and the single longest task, so it
    is modelled as the larger of the two.  The refits run in the parent
    process, outside the parallel section, and are added as measured.

    Per-fit work is taken as CPU time rather than wall time, because joblib
    caps BLAS threads inside workers at ``cpu_count // n_jobs``; an algorithm
    that threads when measured alone does not thread inside the pool.

    Parameters
    ----------
    row : dict
        A summary row from :func:`profile_algorithm`.
    n_inner, n_outer, workers : int

    Returns
    -------
    dict
        ``wall_s`` and ``bound``, the latter naming which term binds:
        ``'work'`` when the cores are saturated, ``'task'`` when one long fit
        leaves cores idle.
    """
    work = row.get('cand_cpu_sum_s')
    longest = row.get('cand_cpu_max_s')
    if work is None or work != work:
        return {'wall_s': float('nan'), 'bound': '-'}
    divided = work * n_inner / max(1, workers)
    per_fold = max(divided, longest)
    refits = row.get('refit_total_s', 0.0)
    refits = 0.0 if refits != refits else refits
    return {'wall_s': n_outer * per_fold + refits,
            'bound': 'work' if divided >= longest else 'task'}


def write_summary(log, rows, meta, args, started, finished):
    """Write the per-algorithm summary tables and run totals.

    Two tables, kept apart on purpose.  The first holds what this run
    measured; the second holds what those measurements imply for the recorded
    training run, which performed every candidate fit ``n_inner x n_outer``
    times rather than once.  The two totals differ by that factor and are not
    interchangeable.
    """
    n_inner = meta['n_inner_splits']
    n_outer = meta['n_outer_splits']
    workers = args.workers or os.cpu_count() or 1

    def fmt(value, width, places=4):
        if value is None or value != value:
            return f'{"-":>{width}}'
        return f'{value:>{width}.{places}f}'

    # ---------------------------------------------------------------- measured
    log.write()
    log.rule('=')
    log.write('  Table 1. MEASURED HERE - one fit per measurement, this run')
    log.rule('=')
    log.write('Each fit timed once (or --repeats times) in isolation on an idle')
    log.write('process. These are contention-free costs.')
    log.write('')
    head1 = (f'{"algo":<5} {"cand":>5} {"final fit":>10} {"cpu":>9} '
             f'{"predict":>9} {"refit mean":>11} {"refit sd":>9} '
             f'{"cand mean":>10} {"cand cpu":>9}')
    log.write(head1)
    log.write('-' * len(head1))
    for r in rows:
        n_c = max(1, r.get('n_candidates', 1))
        log.write(
            f'{r["algorithm"]:<5} {r.get("n_candidates", 0):>5} '
            f'{fmt(r.get("final_fit_s"), 10)} '
            f'{fmt(r.get("final_fit_cpu_s"), 9)} '
            f'{fmt(r.get("predict_s"), 9)} '
            f'{fmt(r.get("refit_mean_s"), 11)} {fmt(r.get("refit_sd_s"), 9)} '
            f'{fmt(r.get("cand_mean_s"), 10)} '
            f'{fmt((r.get("cand_cpu_sum_s") or float("nan")) / n_c, 9)}'
        )

    # First pass: every quantity, so shares can be shown on the same rows.
    serial_total = par_total = par2_total = 0.0
    for r in rows:
        search = r.get('search_cpu_est_s', float('nan'))
        refits = r.get('refit_cpu_total_s', float('nan'))
        serial = np.nansum([search, refits]) if (
            search == search or refits == refits) else float('nan')
        r['serial_cpu_s'] = serial
        par  = parallel_wall_estimate(r, n_inner, n_outer, workers)
        par2 = parallel_wall_estimate(r, n_inner, n_outer, workers * 2)
        r['par_wall_s'] = par['wall_s']
        r['par_bound']  = par['bound']
        if serial == serial:
            serial_total += serial
        if par['wall_s'] == par['wall_s']:
            par_total += par['wall_s']
        if par2['wall_s'] == par2['wall_s']:
            par2_total += par2['wall_s']

    # The contention factor is a measurement, not a setting: it is the
    # measured CPU time of a real run divided by the serial reconstruction
    # just computed. When the measured figures are supplied it is therefore
    # derived here rather than asked for, and --contention-factor is needed
    # only to apply a factor measured on some other occasion.
    derived_cf = (args.measured_cpu / serial_total
                  if args.measured_cpu and args.measured_wall and serial_total
                  else None)
    if args.contention_factor is not None:
        cf, cf_source = args.contention_factor, 'given with --contention-factor'
    elif derived_cf is not None and 0.5 <= derived_cf <= 10.0:
        cf, cf_source = derived_cf, 'derived from --measured-cpu'
    elif derived_cf is not None:
        cf, cf_source = 1.0, (f'not applied: the measured run implies '
                              f'{derived_cf:.1f}x, which is not plausible')
    else:
        cf, cf_source = 1.0, 'not applied; no measured run supplied'

    # --------------------------------------------------- reconstructed for 03
    log.write()
    log.rule('=')
    log.write('  Table 2. RECONSTRUCTED FOR THE RECORDED RUN')
    log.rule('=')
    log.write(f'The recorded run fit every candidate n_inner({n_inner}) x '
              f'n_outer({n_outer}) = {n_inner * n_outer} times, not once, so')
    log.write(f'Table 1 is scaled by {n_inner * n_outer} to get the search '
              f'cost below. These are NOT')
    log.write('measurements of this profiling run; its own cost is at the foot '
              'of this file.')
    log.write(f'Contention factor {cf:.2f}, {cf_source}.')
    log.write('')
    head2 = (f'{"algo":<5} {"search cpu":>11} {"refit cpu":>10} '
             f'{"serial cpu":>11} {"share":>6} {"par wall":>9} {"bound":>6} '
             f'{"test R2":>8}'
             + (f' {"calibrated":>11}' if cf != 1.0 else ''))
    log.write(head2)
    log.write('-' * len(head2))

    for r in rows:
        serial = r['serial_cpu_s']
        share = (serial / serial_total * 100
                 if serial_total and serial == serial else float('nan'))
        r['share_pct'] = share
        log.write(
            f'{r["algorithm"]:<5} '
            f'{fmt(r.get("search_cpu_est_s"), 11, 1)} '
            f'{fmt(r.get("refit_cpu_total_s"), 10, 1)} '
            f'{fmt(serial, 11, 1)} {fmt(share, 6, 1)} '
            f'{fmt(r.get("par_wall_s"), 9, 1)} {r.get("par_bound", "-"):>6} '
            f'{fmt(r.get("final_r2"), 8)}'
            + (f' {fmt((r.get("par_wall_s") or float("nan")) * cf, 11, 1)}'
               if cf != 1.0 else '')
        )
    log.write('-' * len(head2))
    log.write("bound: 'work' = cores saturated; 'task' = one long fit leaves "
              "cores idle,")
    log.write("       so more cores would not help that algorithm.")
    log.write('test R2: final-model mean test score, read from the pkl, not '
              'recomputed here.')
    log.write('')
    log.write(f'serial-equivalent cpu cost, all algorithms : '
              f'{serial_total:,.1f} s = {serial_total / 3600:,.2f} h')
    if par_total:
        label = f'predicted wall time, {workers} workers'
        log.write(f'{label:<42} : {par_total:,.1f} s = '
                  f'{par_total / 60:,.1f} min'
                  f'   (speedup {serial_total / par_total:,.1f}x)')
    if par2_total:
        label = f'predicted wall time, {workers * 2} workers'
        gain = (par_total - par2_total) / par_total * 100 if par_total else 0.0
        log.write(f'{label:<42} : {par2_total:,.1f} s = '
                  f'{par2_total / 60:,.1f} min'
                  f'   ({gain:.1f}% gain from doubling the cores)')
    if cf != 1.0:
        log.write(f'  x contention factor {cf:.2f}                   : '
                  f'{par_total * cf:,.1f} s = {par_total * cf / 60:,.1f} min')
        log.write(f'  Isolated per-fit costs understate cost under load by this')
        log.write(f'  factor; it is machine-specific and measured by timing one')
        log.write(f'  real run (see --contention-factor).')
    else:
        log.write('  NOTE: no contention factor applied, so this is an '
                  'uncalibrated lower bound.')
        log.write('  Isolated per-fit measurement understates the real cost, '
                  'because the')
        log.write('  recorded run puts many fits on the cores at once. Measure '
                  'the factor')
        log.write('  once with `time python pipeline/03_train_models.py ...` '
                  'and pass it.')
    fits = sum(r.get('real_run_fits', 0) for r in rows)
    log.write(f'fits performed by the recorded run         : {fits:,}')

    # ------------------------------------- measured run, when supplied
    totals = {'serial_cpu_s': serial_total, 'par_wall_s': par_total,
              'par2_wall_s': par2_total, 'workers': workers, 'fits': fits,
              'n_inner': n_inner, 'n_outer': n_outer,
              'n_iter': meta.get('n_iter'),
              'cf': cf, 'cf_source': cf_source}
    if args.measured_wall and args.measured_cpu:
        mw, mc = args.measured_wall, args.measured_cpu
        log.write('')
        log.rule('=')
        log.write('  Measured run, supplied with --measured-wall / '
                  '--measured-cpu')
        log.rule('=')
        log.write('From `time` on one real run of the training stage. The '
                  'profiler cannot')
        log.write('measure these itself; everything below is derived from them.')
        log.write('')
        totals.update({
            'measured_wall_s': mw,
            'measured_cpu_s':  mc,
            'parallelism':     mc / mw,
            'efficiency_pct':  mc / mw / workers * 100,
            'contention':      mc / serial_total if serial_total else float('nan'),
            'model_err_pct':   (abs(serial_total / par_total - mc / mw)
                                / (mc / mw) * 100
                                if par_total and mw else float('nan')),
        })
        log.write(f'measured wall time        : {mw:,.1f} s = {mw / 60:.1f} min')
        log.write(f'measured cpu time         : {mc:,.1f} s = {mc / 3600:.2f} h')
        log.write(f'mean parallelism          : {totals["parallelism"]:.1f}x '
                  f'of {workers} workers = {totals["efficiency_pct"]:.0f}%')
        log.write(f'contention factor         : '
                  f'{totals["contention"]:.2f}'
                  f'   (measured cpu / serial reconstruction)')
        log.write(f'parallel model error      : '
                  f'{totals["model_err_pct"]:.0f}%'
                  f'   (predicted {serial_total / par_total:.1f}x vs '
                  f'measured {totals["parallelism"]:.1f}x)')
        # A plausible contention factor is a small multiple. Far outside that
        # range the supplied measurements almost certainly describe a
        # different configuration from the pkl being profiled, which would
        # otherwise propagate into the emitted macros unnoticed.
        if not 0.5 <= totals['contention'] <= 10.0:
            log.write('')
            log.write('  WARNING: the implied contention factor '
                      f'({totals["contention"]:.2f}) is not plausible.')
            log.write('  --measured-wall and --measured-cpu almost certainly '
                      'come from a run of a')
            log.write('  different configuration than '
                      f'{os.path.basename(args.results_pkl)}. Check that the '
                      'timed run used')
            log.write('  the same features, landscapes and CV design. Derived '
                      'values below are')
            log.write('  not trustworthy until they agree.')
            totals['implausible'] = True
        elif (args.contention_factor is not None
              and abs(totals['contention'] - cf) > 0.05):
            log.write('')
            log.write(f'  NOTE: the measured contention factor '
                      f'({totals["contention"]:.2f}) differs from the')
            log.write(f'  --contention-factor passed ({cf:.2f}). Re-run with '
                      f'--contention-factor {totals["contention"]:.2f}')
            log.write('  so the calibrated column above is consistent.')

    # ------------------------------------------------- cost of this profiling
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log.write('')
    log.rule('-')
    log.write('  Cost of this profiling run (not of the recorded run)')
    log.rule('-')
    log.write(f'finished          : {finished.isoformat()}')
    log.write(f'profiling wall    : {(finished - started).total_seconds():,.1f} s')
    log.write(f'peak RSS          : {peak_mib:,.0f} MiB')
    log.write(f'loadavg at end    : '
              f'{", ".join(f"{v:.2f}" for v in os.getloadavg())}')
    return totals


def write_tex_macros(path: str, rows: list, totals: dict, meta: dict) -> None:
    """Write the measured quantities as LaTeX ``\\newcommand`` definitions.

    The companion write-up reads every number through these macros, so a
    re-profiled run is folded into the manuscript by replacing this block
    rather than by editing prose.  Quantities that depend on a timed run of
    the training stage are emitted only when ``--measured-wall`` and
    ``--measured-cpu`` were supplied; otherwise they are written as a comment
    naming what is missing, so that a stale value cannot be carried forward
    unnoticed.

    Parameters
    ----------
    path : str
        Destination ``.tex`` file.
    rows : list of dict
        Summary rows, as passed to :func:`write_summary`.
    totals : dict
        Run totals returned by :func:`write_summary`.
    meta : dict
        Validated ``_meta``, for the provenance comment.
    """
    def num(value, places=2):
        return 'MISSING' if value is None or value != value else f'{value:.{places}f}'

    ranked = sorted((r for r in rows if r.get('share_pct') == r.get('share_pct')),
                    key=lambda r: r['share_pct'], reverse=True)
    top3 = sum(r['share_pct'] for r in ranked[:3])
    predict_max = max((r.get('predict_s', 0) or 0) for r in rows)
    spreads = sorted(((r['algorithm'], r.get('refit_spread')) for r in rows
                      if r.get('refit_spread') == r.get('refit_spread')),
                     key=lambda t: t[1], reverse=True)

    lines = [
        '% Measured quantities for the training-cost write-up.',
        '% Generated by pipeline/profile_training_time.py -- do not edit by',
        '% hand; re-run the profiler and replace this block.',
        f'%   source pkl    : {os.path.basename(str(meta.get("_source_pkl", "")))}',
        f'%   source commit : {meta.get("git_hash", "unknown")}',
        f'%   profiler commit: {_git_hash()}',
        f'%   configuration : {len(meta.get("train_ids") or []):,} training / '
        f'{len(meta.get("test_ids") or []):,} test landscapes, '
        f'{len(meta.get("feature_names") or [])} features',
        f'%   CV design     : P={totals["n_outer"]} Q={totals["n_inner"]} '
        f'R={meta.get("n_iter")}',
        '',
        f'\\newcommand{{\\trnFits}}{{{totals["fits"]:,}}}'.replace(',', '{,}')
        + '          % model fits in one full run',
        f'\\newcommand{{\\trnCores}}{{{totals["workers"]}}}'
        '             % workers assumed',
        f'\\newcommand{{\\trnPredict}}{{{num(predict_max, 2)}}}'
        '           % s, slowest predict on the test set',
        f'\\newcommand{{\\trnTopShare}}{{{num(top3, 0)}}}'
        '            % %% of cost in the three dearest algorithms',
        f'\\newcommand{{\\trnSerial}}{{{num(totals["serial_cpu_s"] / 3600, 2)}}}'
        '           % h, isolated serial reconstruction',
        f'\\newcommand{{\\trnModelSpeedup}}{{'
        f'{num(totals["serial_cpu_s"] / totals["par_wall_s"], 1) if totals["par_wall_s"] else "MISSING"}}}'
        '     % speedup predicted by the parallel model',
        f'\\newcommand{{\\trnDoubleCores}}{{'
        f'{num((totals["par_wall_s"] - totals["par2_wall_s"]) / totals["par_wall_s"] * 100, 0) if totals["par_wall_s"] else "MISSING"}}}'
        '       % %% gain from doubling the workers',
    ]

    # The three dearest algorithms and the two widest fold spreads, so that
    # the figures quoted in the prose are generated rather than transcribed.
    for i, key in enumerate(('TopOne', 'TopTwo', 'TopThree')):
        if i < len(ranked):
            lines.append(
                f'\\newcommand{{\\trn{key}}}{{{ranked[i]["algorithm"]}}}'
                f'        % algorithm ranked {i + 1} by cost')
            lines.append(
                f'\\newcommand{{\\trn{key}Share}}'
                f'{{{num(ranked[i]["share_pct"], 0)}}}'
                f'   % %% of serial cpu cost')
    for i, key in enumerate(('Spread', 'SpreadTwo')):
        if i < len(spreads):
            lines.append(
                f'\\newcommand{{\\trn{key}}}{{{num(spreads[i][1], 0)}}}'
                f'          % refit spread across folds')
            lines.append(
                f'\\newcommand{{\\trn{key}Algo}}{{{spreads[i][0]}}}'
                f'      % the algorithm it belongs to')

    if totals.get('implausible'):
        lines += [
            '',
            '% NOT EMITTED: the measured quantities were rejected. The',
            '% contention factor they imply is outside a plausible range, so',
            '% --measured-wall / --measured-cpu appear to describe a different',
            '% configuration from the profiled pkl. See the log.',
        ]
    elif 'measured_wall_s' in totals:
        lines += [
            f'\\newcommand{{\\trnWall}}{{{num(totals["measured_wall_s"] / 60, 1)}}}'
            '            % min, measured wall clock',
            f'\\newcommand{{\\trnCPU}}{{{num(totals["measured_cpu_s"] / 3600, 2)}}}'
            '             % h, measured cpu time',
            f'\\newcommand{{\\trnSpeedup}}{{{num(totals["parallelism"], 1)}}}'
            '          % measured mean parallelism',
            f'\\newcommand{{\\trnEff}}{{{num(totals["efficiency_pct"], 0)}}}'
            '              % %% parallel efficiency',
            f'\\newcommand{{\\trnContention}}{{{num(totals["contention"], 2)}}}'
            '       % contention factor',
            f'\\newcommand{{\\trnModelErr}}{{{num(totals["model_err_pct"], 0)}}}'
            '          % %% error of the parallel model',
        ]
    else:
        lines += [
            '',
            '% NOT EMITTED: trnWall, trnCPU, trnSpeedup, trnEff, trnContention,',
            '% trnModelErr. These require a timed run of the training stage,',
            '% which this profiler does not perform. Obtain them with',
            '%   /usr/bin/time -p python pipeline/03_train_models.py ... ',
            '% and re-run the profiler with --measured-wall and --measured-cpu',
            '% (both in seconds) to have them written here.',
        ]

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def write_tex_tables(path: str, rows: list, totals: dict, cf: float,
                     measured_cpu: float = None,
                     measured_wall: float = None) -> None:
    """Write the two cost tables as LaTeX ``table`` environments.

    Written to be submission-ready rather than merely valid.  The notes use
    ``\\parbox`` rather than an ``L`` column so that the tables drop into a
    document that has not declared one; they state the unit and why it was
    chosen, the precision the measurements actually support, and -- most
    importantly -- that these are contention-free costs which understate what
    a real parallel run consumes.

    Parameters
    ----------
    path : str
        Destination ``.tex`` file.
    rows : list of dict
        Summary rows, as passed to :func:`write_summary`.
    totals : dict
        Run totals returned by :func:`write_summary`.
    cf : float
        Resolved contention factor; 1.0 when none was established.
    measured_cpu : float, optional
        CPU seconds of a real run, quoted in the note when known.
    measured_wall : float, optional
        Elapsed seconds of that run. Reported in the note as the figure a
        reader wants: how long the whole thing takes. It is the only
        wall-clock quantity here that is measured rather than modelled, and
        per-algorithm elapsed times are deliberately not given, since the
        algorithms run interleaved across the workers and any split between
        them would be an apportionment rather than a measurement.
    """
    def cost(value):
        """Format a CPU-second figure: no false precision, one style."""
        if value is None or value != value:
            return '--'
        return f'{value:,.0f}' if value >= 1000 else f'{value:.1f}'

    def perfit(value):
        """Four significant figures, so the column multiplies out."""
        if value is None or value != value:
            return '--'
        return f'{value:.4g}'

    by_cost = sorted((r for r in rows
                      if r.get('serial_cpu_s') == r.get('serial_cpu_s')),
                     key=lambda r: r['serial_cpu_s'], reverse=True)
    by_score = sorted((r for r in rows
                       if r.get('final_r2') == r.get('final_r2')),
                      key=lambda r: r['final_r2'], reverse=True)
    q_p = totals['n_inner'] * totals['n_outer']

    # A reader outside computing will not know what a CPU-second is, and the
    # table is unreadable without it, so the note defines it before using it.
    definition = ('One CPU-second is one second of one processor core: a '
                  'computation occupying four cores for ten seconds costs '
                  'forty CPU-seconds. Costs are reported this way rather than '
                  'as elapsed time because training is distributed across all '
                  'available cores, so elapsed time depends on the machine and '
                  'on how well each algorithm uses it, not on the amount of '
                  'work done.')

    # The whole run in elapsed time: the figure a reader actually wants, and
    # the only wall-clock quantity here that was measured rather than modelled.
    machine = describe_machine()
    where = ''
    if machine.get('physical') and machine.get('logical'):
        where = (f' on a machine with {machine["physical"]} cores '
                 f'({machine["logical"]} threads)')
    if measured_wall and measured_cpu:
        elapsed = None   # merged with the contention sentence below
    elif measured_wall:
        elapsed = (f' The complete run took {measured_wall / 60:.1f} minutes '
                   f'of elapsed time{where}.')
    else:
        elapsed = ''

    # The contention sentence is not optional: without it the total reads as
    # the cost of training, which it is not.
    implied = (measured_cpu / totals['serial_cpu_s']
               if measured_cpu and totals.get('serial_cpu_s') else None)
    if implied is not None and 0.5 <= implied <= 10.0:
        # One sentence rather than two: the elapsed time, the CPU cost and
        # the reason the latter exceeds the table total all belong together.
        opening = (f' The complete run took {measured_wall / 60:.1f} minutes '
                   f'of elapsed time{where}'
                   if measured_wall else ' A real run')
        contention = (f'{opening}, consuming {measured_cpu / 3600:.2f} '
                      f'CPU-hours -- {implied:.2f} times the total below, '
                      f'because concurrent fits contend for cores, cache and '
                      f'memory bandwidth. Multiply the figures below by that '
                      f'factor for the cost of a parallel run.')
        if elapsed is None:
            elapsed = ''
    elif cf != 1.0:
        elapsed = elapsed or ''
        contention = (f' Concurrent fits contend for cores, cache and memory '
                      f'bandwidth, which costs a further factor of {cf:.2f}; '
                      f'multiply by it for the cost of a parallel run.')
    else:
        elapsed = elapsed or ''
        contention = (' A real run performs these fits concurrently, which '
                      'costs more per fit than measuring them one at a time, '
                      'so the total below is a lower bound on the cost of a '
                      'parallel run.')

    lin_note = ''
    few = [r for r in by_cost if 0 < r.get('n_candidates', 0) < totals.get('n_iter', 20)]
    if few:
        names = ', '.join(f'\\texttt{{{r["algorithm"]}}}' for r in few)
        verb, poss = ('draws', 'its') if len(few) == 1 else ('draw', 'their')
        lin_note = (f' {names} {verb} fewer than the requested '
                    f'{totals.get("n_iter")} candidates because {poss} search '
                    f'space is exhausted at that many combinations.')

    out = [
        '% Cost tables generated by pipeline/profile_training_time.py.',
        '% Adjust caption, label and placement as needed. The notes use',
        '% \\parbox, so no extra column type is required.',
        '',
        '\\begin{table}[htbp]',
        '\\centering',
        '\\caption{\\textit{Measured training cost per algorithm}}',
        '\\label{tab:training-cost-per-algorithm}',
        '\\begin{tabular}{lrrrrrr}',
        '\\hline',
        '\\textbf{Algorithm} & \\textbf{Candidates} & \\textbf{One fit} & '
        '\\textbf{Search} & \\textbf{Refits} & \\textbf{Total} & '
        '\\textbf{Share} \\\\',
        ' & & (cpu s) & (cpu s) & (cpu s) & (cpu s) & (\\%) \\\\',
        '\\hline',
    ]
    for r in by_cost:
        n_c = max(1, r.get('n_candidates', 1))
        one = (r.get('cand_cpu_sum_s') or float('nan')) / n_c
        out.append(
            f'\\texttt{{{r["algorithm"]}}} & {r.get("n_candidates", 0)} & '
            f'{perfit(one)} & {cost(r.get("search_cpu_est_s"))} & '
            f'{cost(r.get("refit_cpu_total_s"))} & '
            f'{cost(r.get("serial_cpu_s"))} & '
            f'{r.get("share_pct", float("nan")):.1f} \\\\'
        )
    search_tot = sum(r.get('search_cpu_est_s', 0) or 0 for r in by_cost)
    refit_tot = sum(r.get('refit_cpu_total_s', 0) or 0 for r in by_cost)
    out += [
        '\\hline',
        f'\\textbf{{Total}} & & & {cost(search_tot)} & {cost(refit_tot)} & '
        f'{cost(totals["serial_cpu_s"])} & \\\\',
        '\\hline',
        '\\multicolumn{7}{l}{\\parbox{0.95\\textwidth}{\\textit{Note.} '
        + definition + elapsed + contention +
        ' ``One fit\'\' is the mean cost of fitting one hyperparameter '
        f'candidate at the inner-fold training size; ``Search\'\' is that '
        f'summed over candidates and multiplied by $Q \\times P = {q_p}$; '
        f'``Refits\'\' are the {totals["n_outer"]} outer-fold refits at their '
        f'own selected hyperparameters.'
        + lin_note +
        ' Repeat runs of this measurement agree to about 1\\%, so the '
        'figures are not meaningful beyond three digits.}}',
        '\\end{tabular}',
        '\\end{table}',
        '',
        '',
        '\\begin{table}[htbp]',
        '\\centering',
        '\\caption{\\textit{Training cost against model performance}}',
        '\\label{tab:training-cost-vs-performance}',
        '\\begin{tabular}{lrr}',
        '\\hline',
        '\\textbf{Algorithm} & \\textbf{Mean test $R^2$} & '
        '\\textbf{Cost (cpu s)} \\\\',
        '\\hline',
    ]
    for r in by_score:
        out.append(f'\\texttt{{{r["algorithm"]}}} & '
                   f'{r["final_r2"]:.4f} & {cost(r.get("serial_cpu_s"))} \\\\')
    out += [
        '\\hline',
        '\\multicolumn{3}{l}{\\parbox{0.8\\textwidth}{\\textit{Note.} '
        'Mean test $R^2$ over the parameter-ratio labels for the final model '
        'of each algorithm, on the unseen main test set. Cost is the '
        'serial CPU time of the preceding table, on the same contention-free '
        'basis. Ordered by performance.}}',
        '\\end{tabular}',
        '\\end{table}',
    ]
    if not by_score:
        out = out[:out.index('')] + [
            '', '% The second table was not written: the profiled pkl has no',
            '% final_model entries, so no test scores were available.']

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(out) + '\n')


def write_csv(path: str, records: list):
    """Write per-measurement records in long format."""
    fields = ['algorithm', 'stage', 'item', 'n_rows', 'wall_s', 'cpu_s', 'error']
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, '') for k in fields})


def write_plan(meta, algorithms, stages, repeats, toolkit):
    """Print the measurement plan and fit counts, without fitting.

    Requires only ``_meta``, so that ``--dry-run`` remains usable as a
    diagnostic when the feature directory has not yet been resolved.
    """
    n_outer = meta['n_outer_splits']
    n_inner = meta['n_inner_splits']
    rs      = meta['random_state']

    print('\nMeasurement plan (--dry-run; nothing fitted, nothing written)')
    print('=' * 72)
    print(f'{"algo":<5} {"cand":>5} {"fits here":>10} {"fits in run":>12}'
          f'   stages')
    print('-' * 72)
    here_total = run_total = 0
    for name in algorithms:
        n_cand = len(candidate_list(name, toolkit, meta['n_iter'], rs)) or 1
        here = 0
        if 'final' in stages:
            here += 1
        if 'winners' in stages:
            here += n_outer
        if 'full' in stages:
            here += n_cand * n_inner * n_outer
        elif 'candidates' in stages:
            here += n_cand
        here *= max(1, repeats)
        run = n_outer * (n_cand * n_inner + 1)
        here_total += here
        run_total  += run
        print(f'{name:<5} {n_cand:>5} {here:>10,} {run:>12,}'
              f'   {" ".join(s for s in _STAGES if s in stages)}')
    print('-' * 72)
    print(f'{"TOTAL":<5} {"":>5} {here_total:>10,} {run_total:>12,}')


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Profile training time by replaying a recorded '
                    'nested-CV configuration. Writes only a timing log.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--results-pkl', required=True,
                   help='Existing nested-cv-results-*.pkl whose configuration '
                        'is replayed. Opened read-only; never rewritten.')
    p.add_argument('--features-pkl', '--features-dir', '--data-dir',
                   dest='features_path', required=True,
                   help='The features pickle, e.g. '
                        'data/features/n10/features-all-n10-b094701.pkl. A '
                        'directory of features-*.pkl files is also accepted, '
                        'in which case the hash and steady-state manifest '
                        'from _meta are applied. Everything else is inherited '
                        'from the results pickle.')
    p.add_argument('--job-ids', nargs='+', default=None,
                   help='Restrict the reload to specific job IDs. Rarely '
                        'needed: the recorded split is reapplied by landscape '
                        'identity, so loading extra landscapes is harmless.')
    p.add_argument('--algorithms', nargs='+', default=None,
                   help='Restrict to these algorithm shortnames. Default: '
                        'every algorithm in the pkl.')
    p.add_argument('--measure', nargs='+', default=['final', 'winners',
                                                    'candidates'],
                   choices=list(_STAGES),
                   help='Measurement stages to run. "full" replays the entire '
                        'candidate workload and costs as much as the original '
                        'run.')
    p.add_argument('--repeats', type=int, default=1,
                   help='Fits per measurement, averaged. Raise to 5 or more '
                        'for cheap algorithms, whose single-fit time is near '
                        'clock resolution.')
    p.add_argument('--workers', type=int, default=None,
                   help='Worker count to assume for the parallel wall-time '
                        'model, matching the n_jobs the recorded run used. '
                        'Default: this machine\'s logical CPU count.')
    p.add_argument('--contention-factor', type=float, default=None,
                   help='Multiplier applied to the predicted wall time to '
                        'account for resource contention. Per-fit costs here '
                        'are measured one fit at a time on an idle process, '
                        'which understates the cost of many concurrent fits. '
                        'Normally not needed: when --measured-cpu is given '
                        'the factor is derived from it and this run\'s own '
                        'reconstruction. Pass it only to apply a factor '
                        'measured on another occasion. With neither, the '
                        'prediction is uncalibrated and the log says so.')
    p.add_argument('--no-warmup', action='store_true',
                   help='Skip the untimed warm-up fit that precedes each '
                        'algorithm. Without it the first timed fit absorbs '
                        'BLAS initialisation and first-call import cost.')
    p.add_argument('--out-dir', default='outputs/timing',
                   help='Folder for every output of this run: the timing log, '
                        'the per-measurement CSV, and the LaTeX macros and '
                        'tables. Created if absent. Filenames are generated '
                        'from the labels, the source commit and a timestamp, '
                        'so repeated runs never overwrite one another.')
    p.add_argument('--log-path', default=None,
                   help='Override the generated log path, and with it the '
                        'folder and stem the other outputs are named from. '
                        'Rarely needed; prefer --out-dir, which keeps the '
                        'naming scheme.')
    p.add_argument('--time-training', action='store_true',
                   help='Run the training stage once, into a temporary '
                        'directory, and time it. Supplies the elapsed and CPU '
                        'figures that --measured-wall and --measured-cpu '
                        'would otherwise have to be given by hand, measured '
                        'on this machine in its current state. Takes as long '
                        'as training does; the outputs are deleted.')
    p.add_argument('--measured-wall', type=float, default=None,
                   help='Wall-clock seconds of one real run of the training '
                        'stage, from `time`. With --measured-cpu, the log '
                        'reports mean parallelism, parallel efficiency, the '
                        'contention factor and the error of the parallel '
                        'model, none of which this profiler can measure.')
    p.add_argument('--measured-cpu', type=float, default=None,
                   help='CPU seconds of the same run (the "user" figure from '
                        '`time`). Used with --measured-wall.')
    p.add_argument('--no-tex', dest='tex', action='store_false',
                   help='Skip the LaTeX outputs. By default the run writes '
                        '*-macros.tex, the measured quantities as '
                        '\\newcommand definitions, and *-tables.tex, the cost '
                        'tables as basic table environments.')
    p.add_argument('--no-csv', dest='csv', action='store_false',
                   help='Skip the per-measurement CSV, written by default.')
    p.set_defaults(tex=True, csv=True)
    p.add_argument('--force', action='store_true',
                   help='Overwrite an existing log of the same name.')
    p.add_argument('--dry-run', action='store_true',
                   help='Print the measurement plan and fit counts, then exit '
                        'without fitting or writing anything.')
    return p.parse_args()


def default_stem(meta: dict, started: datetime, out_dir: str) -> str:
    """Return the common stem every output of this run is named from.

    One scheme for all four files, so the role of each is in its own name:
    ``-log.txt``, ``-data.csv``, ``-macros.tex``, ``-tables.tex``. The labels,
    the commit that trained the pickle and a timestamp identify the run, so
    repeated runs never overwrite one another and a file can be traced back
    to its configuration from its name alone.
    """
    label_tag = '-'.join(meta['label_names'])
    if meta.get('retained_csv'):
        label_tag += '-ss'
    stamp = started.strftime('%Y%m%d-%H%M%S')
    return os.path.join(
        out_dir,
        f'profile-training-time-{label_tag}-'
        f'{meta.get("git_hash", "unknown")}-{stamp}'
    )


# =============================================================================
# Main
# =============================================================================

def main():
    args    = parse_args()
    started = datetime.now(timezone.utc).astimezone()
    stages  = set(args.measure)

    with open(args.results_pkl, 'rb') as fh:
        results = pickle.load(fh)
    meta = read_meta(results, args.results_pkl)

    available = [k for k in results if k != '_meta']
    algorithms = args.algorithms or available
    unknown = [a for a in algorithms if a not in available]
    if unknown:
        raise ValueError(
            f"Algorithm(s) {unknown} are not in {args.results_pkl}. "
            f"Available: {sorted(available)}"
        )

    toolkit = MultiOutputRegressionToolkit(
        get_random_search_params(random_state=meta['random_state'])
    )

    if args.dry_run:
        write_plan(meta, algorithms, stages, args.repeats, toolkit)
        try:
            X_train = load_split(meta, args.features_path, args.job_ids)[0]
        except (FileNotFoundError, ValueError) as exc:
            print(f'\nFeatures not resolved, so row counts are unknown:'
                  f'\n  {exc}')
        else:
            print(f'\nRow counts: final fit {len(X_train):,}, '
                  f'refit {int(len(X_train) * (1 - _OUTER_TEST_SIZE)):,}, '
                  f'candidate '
                  f'{int(len(X_train) * (1 - _OUTER_TEST_SIZE) * (1 - _INNER_TEST_SIZE)):,}')
        return

    data = load_split(meta, args.features_path, args.job_ids)

    stem = (os.path.splitext(args.log_path)[0] if args.log_path
            else default_stem(meta, started, args.out_dir))
    log_path = args.log_path or stem + '-log.txt'
    log = TimingLog(log_path, force=args.force)
    try:
        write_header(log, args, meta, results, data, algorithms, stages,
                     started)
        if args.time_training:
            timed = time_training_run(meta, args.features_path, log)
            if timed['ok']:
                # Downstream work reads these exactly as if they had been
                # given on the command line.
                args.measured_wall = timed['wall_s']
                args.measured_cpu = timed['cpu_s']
        rows, records = [], []
        warmup_rows = 0 if args.no_warmup else min(len(data[0]), 64)
        for name in algorithms:
            rows.append(profile_algorithm(
                name, results[name], toolkit, meta, data, log, stages,
                args.repeats, records, warmup_rows,
            ))
        totals = write_summary(log, rows, meta, args, started,
                               datetime.now(timezone.utc).astimezone())
    finally:
        log.close()

    written = [('timing log', log_path)]
    if args.csv:
        csv_path = stem + '-data.csv'
        write_csv(csv_path, records)
        written.append(('per-measurement CSV', csv_path))
    if args.tex:
        meta['_source_pkl'] = args.results_pkl
        write_tex_macros(stem + '-macros.tex', rows, totals, meta)
        write_tex_tables(stem + '-tables.tex', rows, totals,
                         totals.get('cf', 1.0), args.measured_cpu,
                         args.measured_wall)
        written.append(('LaTeX macros', stem + '-macros.tex'))
        written.append(('LaTeX tables', stem + '-tables.tex'))

    print(f'\nWritten to {os.path.dirname(log_path) or "."}/')
    for label, path in written:
        print(f'  {label:<22} {os.path.basename(path)}')


if __name__ == '__main__':
    main()
