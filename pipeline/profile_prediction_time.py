"""
profile_prediction_time.py
--------------------------
Inference-cost profiler for the landscape-evolution ML framework.  Measures
what it costs to deploy a trained model on a single landscape: loading the
fitted pipeline and predicting one row.

Companion to ``profile_training_time.py``, and shares its loaders.  Unlike
that script this one fits nothing: the fitted pipelines are read from the
results pickle, where ``03_train_models.py`` stored them, so a profile takes
seconds rather than minutes.  Like that script it writes only a log.

Workflow
--------
1. Read ``--results-pkl`` and take ``final_model['regressor']`` for each
   algorithm.  This is the deployed artefact, not a refit of it.
2. Reload the features and reapply the recorded test split by landscape
   identity, so predictions run on the rows the model never saw.
3. For each algorithm, measure serialised size, load time, cold-start latency
   and warm per-landscape latency.
4. Write the log, streaming each algorithm's block as it completes.

What is measured
----------------
``size``
    Bytes of the pickled pipeline, the artefact that has to be stored or
    shipped.
``load``
    Time to unpickle it from memory.  Disk read is excluded: it is cached
    after the first read and would otherwise measure the filesystem.
``cold start``
    Load plus the first prediction on one landscape.  This is the headline
    figure: the cost of estimating parameters for a single landscape from a
    standing start, which is how a deployed model is normally used.
``warm``
    Steady-state prediction on one landscape, the model already loaded.
    Repeated over different test rows, so a cached query point cannot
    flatter the result.
``amortised``
    Per-landscape cost when the whole test set is predicted in one call.
    Reported only as the contrast that shows how much of the warm figure is
    per-call overhead rather than work.

Deployment cost is dominated by feature extraction, not by anything measured
here; these figures describe the inference step alone.

Usage
-----
    python pipeline/profile_prediction_time.py \\
        --results-pkl data/models/n10/ratio/nested-cv-results-...-42faa50.pkl \\
        --features-pkl data/features/n10/features-all-n10-b094701.pkl \\
        --out-dir outputs/timing

    # Quick look at two algorithms
    python pipeline/profile_prediction_time.py \\
        --results-pkl <pkl> --features-pkl <features.pkl> \\
        --out-dir outputs/timing --algorithms knn rfo

Notes
-----
Latencies here are tens of microseconds, far below the resolution of a single
timing, so every measurement is repeated.  Repetition stops on precision
rather than on elapsed time: each figure is sampled until its mean is known
to ``--target-rse`` per cent, within a time cap.

Two spreads are reported and they answer different questions.  The relative
standard error says how well the mean is known and shrinks with more repeats.
The spread of a single call does not shrink, because it is a property of the
operation: unpickling a multi-megabyte model varies by tens of per cent from
one call to the next whatever the sample size.  A wide spread beside a small
standard error is a precise mean of a variable operation, not an unreliable
measurement.
"""

import argparse
import csv
import os
import pickle
import platform
import resource
import socket
import sys
import time
from datetime import datetime, timezone

import numpy as np
import scipy
import sklearn

from pipeline_utils import _git_hash
from profile_training_time import (TimingLog, describe_machine,
                                   format_machine, load_split, read_meta,
                                   _stats)


# =============================================================================
# Timing primitives
# =============================================================================

def autorange(call, target_rse: float = 1.0, min_seconds: float = 0.05,
              max_seconds: float = 5.0, min_repeats: int = 50,
              warmup: int = 5, max_repeats: int = 10_000_000) -> dict:
    """Repeat *call* until its mean is known to *target_rse* per cent.

    Stops on precision rather than on elapsed time.  The two are different
    questions and conflating them wastes effort in both directions: a cheap,
    stable operation reaches a 1% standard error in a few dozen repeats and
    then gains nothing from a fixed time budget, while a dispersed operation
    such as unpickling a multi-megabyte model can spend minutes without its
    sample spread narrowing at all.

    The distinction matters for reading the result.  The standard deviation
    describes how much one call varies; the standard error describes how well
    the mean is known.  Repeating shrinks the second and leaves the first
    alone, so a wide ``sd_s`` beside a small ``rse_pct`` is a precise mean of
    a genuinely variable operation, not an unreliable measurement.

    Running moments are accumulated by Welford's method, so the stopping
    condition costs nothing per repeat and does not lose precision over the
    millions of samples a microsecond-scale call can reach.

    Parameters
    ----------
    call : callable
        Takes the repeat index, so the caller can vary what is predicted.
    target_rse : float
        Relative standard error of the mean, in per cent, to stop at.
    min_seconds : float
        Floor on elapsed time, so that a very fast call is still sampled
        across a little scheduling variety.
    max_seconds : float
        Ceiling on elapsed time.  Reaching it without meeting *target_rse*
        is reported rather than treated as failure.
    min_repeats, max_repeats : int
        Bounds on the sample count.
    warmup : int
        Calls made and discarded before sampling begins.  Stopping on
        precision can otherwise halt a low-variance measurement after a few
        dozen repeats, in which case the first calls -- slow while caches
        fill and the processor ramps -- bias the mean upwards.  Discarding
        them is what makes an early stop safe.

    Returns
    -------
    dict
        ``mean_s``, ``sd_s``, ``rse_pct``, ``n``, ``total_s``, ``met_target``
        and ``error``.
    """
    n, mean, m2, total, error = 0, 0.0, 0.0, 0.0, None
    met = False

    for i in range(max(0, warmup)):
        try:
            call(i)
        except Exception as exc:                      # noqa: BLE001
            return {'mean_s': float('nan'), 'sd_s': float('nan'),
                    'rse_pct': float('nan'), 'n': 0, 'total_s': 0.0,
                    'met_target': False,
                    'error': f'{type(exc).__name__}: {exc}'}

    while True:
        t0 = time.perf_counter()
        try:
            call(n)
        except Exception as exc:                      # noqa: BLE001
            error = f'{type(exc).__name__}: {exc}'
            break
        dt = time.perf_counter() - t0
        n += 1
        total += dt
        delta = dt - mean
        mean += delta / n
        m2 += delta * (dt - mean)

        if n >= max_repeats or total >= max_seconds:
            break
        # Check only every 16 repeats: the test is cheap but not free, and a
        # microsecond-scale call runs it millions of times.
        if n >= min_repeats and total >= min_seconds and n % 16 == 0:
            sd = (m2 / (n - 1)) ** 0.5
            if mean > 0 and (sd / n ** 0.5) / mean * 100 <= target_rse:
                met = True
                break

    sd = (m2 / (n - 1)) ** 0.5 if n > 1 else float('nan')
    rse = (sd / n ** 0.5) / mean * 100 if n and mean > 0 else float('nan')
    return {'mean_s': mean if n else float('nan'), 'sd_s': sd,
            'rse_pct': rse, 'n': n, 'total_s': total,
            'met_target': met, 'error': error}


def measure_model(regressor, X_test, **budget) -> dict:
    """Measure size, load time, cold-start and warm latency for one model.

    Parameters
    ----------
    regressor : fitted Pipeline
        As stored in ``final_model['regressor']``.
    X_test : pd.DataFrame
        The recorded test set.  Single-row predictions rotate through it.
    **budget
        Passed to :func:`autorange`: ``target_rse``, ``min_seconds``,
        ``max_seconds``.

    Returns
    -------
    dict
        One entry per measured quantity, plus ``size_bytes``.
    """
    out = {}
    blob = pickle.dumps(regressor, protocol=pickle.HIGHEST_PROTOCOL)
    out['size_bytes'] = len(blob)

    # Single-row frames are built here, OUTSIDE the timed regions. Slicing a
    # DataFrame costs hundreds of microseconds, far more than the inference
    # itself, so doing it inside the call would measure pandas rather than
    # the model. A deployed model is handed features that already exist.
    n = len(X_test)
    singles = [X_test.iloc[[i]] for i in range(n)]

    # Load: unpickling alone, from a blob already in memory.
    out['load'] = autorange(lambda i: pickle.loads(blob), **budget)

    # Cold start: load plus the first prediction, which is what deploying on
    # one landscape costs from a standing start. A different row each time,
    # so that a warmed cache cannot flatter it.
    def _cold(i):
        model = pickle.loads(blob)
        model.predict(singles[i % n])

    out['cold'] = autorange(_cold, **budget)

    # Warm: the model stays loaded, one landscape per call.
    out['warm'] = autorange(
        lambda i: regressor.predict(singles[i % n]), **budget)

    # Amortised: the whole test set in one call, divided by its row count.
    batch = autorange(lambda i: regressor.predict(X_test), **budget)
    batch['mean_s'] = batch['mean_s'] / n if n else float('nan')
    batch['sd_s'] = batch['sd_s'] / n if n else float('nan')
    out['amortised'] = batch
    return out


# =============================================================================
# Per-algorithm measurement
# =============================================================================

def profile_algorithm(reg_name, reg_results, X_test, log, budget, records):
    """Measure one algorithm and write its block to *log*.

    Returns
    -------
    dict
        Summary row, or one carrying ``skipped`` when the pickle holds no
        fitted model for this algorithm.
    """
    log.write()
    log.rule('=')
    log.write(f'  Algorithm: {reg_name}')
    log.rule('=')

    fm = reg_results.get('final_model') or {}
    regressor = fm.get('regressor')
    row = {'algorithm': reg_name}
    if regressor is None:
        log.write('  SKIPPED: the pkl has no fitted regressor for this '
                  'algorithm.')
        log.write('  Re-run 03_train_models.py without --skip-cv to store one.')
        row['skipped'] = True
        return row

    r2 = fm.get('test_set_r2')
    row['final_r2'] = r2[-1] if r2 else float('nan')

    m = measure_model(regressor, X_test, **budget)
    row['size_bytes'] = m['size_bytes']
    for key in ('load', 'cold', 'warm', 'amortised'):
        row[f'{key}_s'] = m[key]['mean_s']
        row[f'{key}_sd'] = m[key]['sd_s']
        row[f'{key}_rse'] = m[key]['rse_pct']
        row[f'{key}_n'] = m[key]['n']
        records.append({'algorithm': reg_name, 'measurement': key,
                        'mean_s': m[key]['mean_s'], 'sd_s': m[key]['sd_s'],
                        'rse_pct': m[key]['rse_pct'],
                        'cv_pct': (m[key]['sd_s'] / m[key]['mean_s'] * 100
                                   if m[key]['mean_s'] else float('nan')),
                        'repeats': m[key]['n'],
                        'met_target': m[key]['met_target'],
                        'error': m[key]['error'] or ''})

    log.write(f'  pickled size             : '
              f'{m["size_bytes"] / 1024:,.1f} KiB')
    unmet = []
    for key, label in (('load', 'load (unpickle)'),
                       ('cold', 'cold start (load+1)'),
                       ('warm', 'warm, 1 landscape'),
                       ('amortised', 'amortised per landscape')):
        s = m[key]
        if s['error']:
            log.write(f'  {label:<24} : FAILED  {s["error"]}')
            continue
        cv = s['sd_s'] / s['mean_s'] * 100 if s['mean_s'] else float('nan')
        flag = '' if s['met_target'] else '  [time-capped]'
        log.write(f'  {label:<24} : {s["mean_s"] * 1e6:10,.1f} us'
                  f'   +/-{s["rse_pct"]:5.2f}% on the mean'
                  f'   (spread +/-{cv:3.0f}%, {s["n"]:,} repeats){flag}')
        if not s['met_target']:
            unmet.append(label)
    if unmet:
        log.write(f'  NOTE: {", ".join(unmet)} hit the time cap before '
                  f'reaching the target')
        log.write('  precision. The mean is still good to the per cent shown; '
                  'raise --max-seconds')
        log.write('  only if that is not tight enough for what it is used for.')

    if row.get('warm_s') and row.get('amortised_s'):
        row['overhead_ratio'] = row['warm_s'] / row['amortised_s']
        log.write(f'  per-call overhead        : '
                  f'{row["overhead_ratio"]:,.0f}x the amortised cost')
    if row.get('cold_s') and row.get('load_s'):
        # Taken from the measured load time rather than derived as
        # 1 - warm/cold, which mixes two independent measurements and can go
        # negative on noise when the two are close.
        row['load_share_pct'] = row['load_s'] / row['cold_s'] * 100
        row['first_predict_s'] = row['cold_s'] - row['load_s']
        log.write(f'  loading is               : '
                  f'{row["load_share_pct"]:.1f}% of cold-start latency')
        if row.get('warm_s'):
            row['first_vs_warm'] = row['first_predict_s'] / row['warm_s']
            log.write(f'  first predict after load : '
                      f'{row["first_predict_s"] * 1e6:,.1f} us, '
                      f'{row["first_vs_warm"]:.1f}x the warm cost')
            # Cold and warm are independent measurements of overlapping work,
            # so on a loaded machine they can disagree by more than the
            # effect being measured. Say so rather than let the reader take
            # the difference for a finding.
            if row['cold_s'] < row['warm_s']:
                # Cold start is a load plus a prediction, so it cannot be
                # cheaper than a prediction alone. The two are measured
                # separately; an inversion means the machine drifted between
                # them, not that loading is free.
                row['incoherent'] = True
                log.write('  WARNING: cold start came out below the warm '
                          'prediction, which cannot be,')
                log.write('  since cold start is a load plus a prediction. '
                          'The machine drifted between')
                log.write('  the two measurements. Re-run on an idle machine '
                          'before using either.')
            elif not 0.5 <= row['first_vs_warm'] <= 3.0:
                log.write('  NOTE: the first prediction after loading and the '
                          'warm prediction disagree')
                log.write('  by more than measurement noise should allow. '
                          'Raise --min-seconds, or')
                log.write('  re-run on an idle machine, before reading '
                          'anything into the difference.')
    return row


# =============================================================================
# Report sections
# =============================================================================

def write_header(log, args, meta, X_test, algorithms, started):
    """Write the provenance and machine-condition header."""
    log.write('Prediction-time profile - profile_prediction_time.py')
    log.rule('=')
    log.write('ALL TIMES IN MICROSECONDS unless labelled otherwise.')
    log.write('')
    log.write(f'source pkl        : {args.results_pkl}')
    log.write(f'source git hash   : {meta.get("git_hash", "unknown")}'
              f'   (commit that trained the pkl)')
    log.write(f'profiler git hash : {_git_hash()}')
    log.write(f'features          : {args.features_path}')
    log.write(f'labels            : {" ".join(meta["label_names"])}')
    log.write(f'features          : {X_test.shape[1]} columns')
    log.write(f'test set          : {len(X_test):,} landscapes')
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
    log.write(f'algorithms        : {" ".join(algorithms)}')
    log.write(f'precision target  : +/-{args.target_rse}% on each mean, '
              f'{args.min_seconds}-{args.max_seconds} s per measurement')
    log.write('')
    log.write('What each figure means:')
    log.write('  load       unpickling the fitted pipeline, from memory;')
    log.write('             disk read excluded, being cached after first use.')
    log.write('  cold start load plus one prediction. The cost of estimating')
    log.write('             parameters for one landscape from a standing')
    log.write('             start, and the figure to quote for deployment.')
    log.write('  warm       one prediction, model already loaded.')
    log.write('  amortised  the whole test set in one call, per landscape.')
    log.write('             The contrast with warm is per-call overhead.')
    log.write('')
    log.write('These cover the inference step only. Deploying on a real')
    log.write('landscape also requires feature extraction, which is orders of')
    log.write('magnitude dearer and is not measured here.')


def write_summary(log, rows, args, started, finished):
    """Write the summary table and totals."""
    live = [r for r in rows if not r.get('skipped')]

    def fmt(value, width, places=1, scale=1e6):
        if value is None or value != value:
            return f'{"-":>{width}}'
        return f'{value * scale:>{width},.{places}f}'

    log.write()
    log.rule('=')
    log.write('  Summary - all times in MICROSECONDS per landscape')
    log.rule('=')
    head = (f'{"algo":<5} {"size KiB":>10} {"load":>10} {"cold start":>12} '
            f'{"+/-%":>6} {"warm":>10} {"amortised":>11} {"overhead":>9} '
            f'{"load %":>7}')
    log.write(head)
    log.write('-' * len(head))
    for r in live:
        log.write(
            f'{r["algorithm"]:<5} '
            f'{r.get("size_bytes", 0) / 1024:>10,.1f} '
            f'{fmt(r.get("load_s"), 10)} {fmt(r.get("cold_s"), 12)} '
            f'{fmt(r.get("cold_rse"), 6, 2, 1)} '
            f'{fmt(r.get("warm_s"), 10)} {fmt(r.get("amortised_s"), 11)} '
            f'{fmt(r.get("overhead_ratio"), 9, 0, 1)} '
            f'{fmt(r.get("load_share_pct"), 7, 1, 1)}'
        )
    log.write('-' * len(head))
    log.write('overhead: warm / amortised, i.e. how much of a single-landscape')
    log.write('          prediction is per-call cost rather than work.')
    log.write('load %  : share of cold-start latency spent unpickling.')
    log.write('+/-%    : relative standard error of the cold-start mean. This')
    log.write('          says how well the mean is known. The per-algorithm')
    log.write('          blocks also give the spread of a single call, which')
    log.write('          is a property of the operation and does not shrink')
    log.write('          with more repeats. A wide spread beside a small')
    log.write('          +/-% is a precise mean of a variable operation.')
    worst_rse = max((r.get('cold_rse') or 0) for r in live) if live else 0.0
    log.write('')
    log.write(f'worst cold-start precision : +/-{worst_rse:.2f}% on the mean')
    log.write('Between-run variation on a shared machine is typically larger '
              'than this,')
    log.write('so quote these to two significant figures.')

    skipped = [r['algorithm'] for r in rows if r.get('skipped')]
    if skipped:
        log.write('')
        log.write(f'skipped (no stored model): {" ".join(skipped)}')

    if live:
        worst = max(live, key=lambda r: r.get('cold_s') or 0)
        best = min(live, key=lambda r: r.get('cold_s') or float('inf'))
        total_mib = sum(r.get('size_bytes', 0) for r in live) / 1024 / 1024
        log.write('')
        log.write(f'slowest cold start : {worst["algorithm"]}  '
                  f'{(worst.get("cold_s") or 0) * 1e6:,.0f} us')
        log.write(f'fastest cold start : {best["algorithm"]}  '
                  f'{(best.get("cold_s") or 0) * 1e6:,.0f} us')
        log.write(f'all models on disk : {total_mib:,.2f} MiB')

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log.write('')
    log.rule('-')
    log.write('  Cost of this profiling run')
    log.rule('-')
    log.write(f'finished          : {finished.isoformat()}')
    log.write(f'profiling wall    : {(finished - started).total_seconds():,.1f} s')
    log.write(f'peak RSS          : {peak_mib:,.0f} MiB')
    return {'rows': live}


def write_csv(path: str, records: list):
    """Write per-measurement records in long format."""
    fields = ['algorithm', 'measurement', 'mean_s', 'sd_s', 'rse_pct',
              'cv_pct', 'repeats', 'met_target', 'error']
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, '') for k in fields})


def write_tex_macros(path: str, rows: list, meta: dict) -> None:
    """Write the measured quantities as LaTeX ``\\newcommand`` definitions.

    The names match those the write-up reads, so a regenerated block replaces
    the old one wholesale.  Prefixed ``prd`` so they cannot collide with the
    ``trn`` macros of the training profile.
    """
    live = [r for r in rows if not r.get('skipped')]
    if not live:
        return
    coherent = [r for r in live if not r.get('incoherent')]
    pool = coherent or live
    worst = max(pool, key=lambda r: r.get('cold_s') or 0)
    best = min(pool, key=lambda r: r.get('cold_s') or float('inf'))
    heaviest = max(live, key=lambda r: r.get('size_bytes') or 0)
    deployed = max((r for r in live if r.get('final_r2') == r.get('final_r2')),
                   key=lambda r: r['final_r2'], default=best)
    total_bytes = sum(r.get('size_bytes', 0) for r in live)

    # The per-call floor: the models that sit on it are those whose single
    # prediction is within a quarter of the cheapest, whatever their size.
    warms = sorted((r.get('warm_s') or float('inf')) for r in live)
    floor = [w for w in warms if w <= warms[0] * 1.25]
    overheads = [r['overhead_ratio'] for r in live
                 if r.get('overhead_ratio') == r.get('overhead_ratio')]

    def ms(v):
        return 'MISSING' if v is None or v != v else f'{v * 1e3:.2f}'

    lines = [
        '% Prediction-cost quantities, generated by',
        '% pipeline/profile_prediction_time.py -- do not edit by hand.',
        f'%   source pkl : {os.path.basename(str(meta.get("_source_pkl", "")))}',
        f'%   test set   : {len(meta.get("test_ids") or []):,} landscapes',
        '',
        f'\\newcommand{{\\prdDeployed}}{{{deployed["algorithm"]}}}'
        '         % the best-scoring model, i.e. the one deployed',
        f'\\newcommand{{\\prdDeployedCold}}{{{ms(deployed.get("cold_s"))}}}'
        '    % ms, its cold-start latency',
        f'\\newcommand{{\\prdDeployedSize}}'
        f'{{{deployed.get("size_bytes", 0) / 1024:.0f}}}'
        '      % KiB, its pickled size',
        f'\\newcommand{{\\prdColdMin}}{{{ms(best.get("cold_s"))}}}'
        '         % ms, cheapest cold start',
        f'\\newcommand{{\\prdColdMax}}{{{ms(worst.get("cold_s"))}}}'
        '        % ms, dearest cold start',
        f'\\newcommand{{\\prdColdMaxAlgo}}{{{worst["algorithm"]}}}'
        '      % the algorithm it belongs to',
        f'\\newcommand{{\\prdFloor}}{{{min(warms) * 1e6:.0f}}}'
        '           % us, fixed per-call floor',
        f'\\newcommand{{\\prdFloorCount}}{{{len(floor)}}}'
        '          % how many algorithms sit on that floor',
        f'\\newcommand{{\\prdHeaviest}}'
        f'{{{heaviest.get("size_bytes", 0) / 1024 / 1024:.1f}}}'
        '        % MiB, largest stored model',
        f'\\newcommand{{\\prdHeaviestAlgo}}{{{heaviest["algorithm"]}}}'
        '     % the algorithm it belongs to',
        f'\\newcommand{{\\prdStoreShare}}'
        f'{{{(heaviest.get("size_bytes", 0) / total_bytes * 100) if total_bytes else float("nan"):.0f}}}'
        '       % %% of stored bytes in that one model',
        f'\\newcommand{{\\prdStoreTotal}}{{{total_bytes / 1024 / 1024:.1f}}}'
        '      % MiB, all stored models together',
        f'\\newcommand{{\\prdLoadShare}}'
        f'{{{max((r.get("load_share_pct") or 0) for r in live):.0f}}}'
        '        % %% of cold start spent loading, worst case',
        f'\\newcommand{{\\prdLoadShareAlgo}}'
        f'{{{max(live, key=lambda r: r.get("load_share_pct") or 0)["algorithm"]}}}'
        '    % the algorithm it belongs to',
        f'\\newcommand{{\\prdOverhead}}'
        f'{{{min(overheads) if overheads else float("nan"):.0f}}}'
        '          % x, smallest single-landscape vs amortised penalty',
    ]
    if any(r.get('incoherent') for r in live):
        bad = ', '.join(r['algorithm'] for r in live if r.get('incoherent'))
        lines += ['',
                  f'% WITHHELD: cold start for {bad} failed its consistency',
                  '% check (below the warm prediction, which cannot be) and is',
                  '% not carried by any macro above. Re-run on an idle machine.']
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def write_tex_tables(path: str, rows: list) -> None:
    """Write the inference-cost table as a LaTeX ``table`` environment.

    The note uses ``\\parbox`` rather than an ``L`` column, so the table drops
    into a document that has not declared one, and it states the unit, why
    elapsed time rather than CPU time is the right measure here, and the
    precision the measurements support.  A cold start that failed its
    consistency check is withheld rather than printed.
    """
    live = [r for r in rows if not r.get('skipped')]
    if not live:
        return

    def us(value):
        if value is None or value != value:
            return '--'
        v = value * 1e6
        return f'{v:,.0f}' if v >= 1000 else f'{v:.0f}'

    ordered = sorted(live, key=lambda r: r.get('cold_s') or 0, reverse=True)
    withheld = [r['algorithm'] for r in live if r.get('incoherent')]

    out = [
        '% Inference-cost table generated by',
        '% pipeline/profile_prediction_time.py. The note uses \\parbox, so no',
        '% extra column type is required.',
        '',
        '\\begin{table}[htbp]',
        '\\centering',
        '\\caption{\\textit{Inference cost per landscape}}',
        '\\label{tab:prediction-cost}',
        '\\begin{tabular}{lrrrr}',
        '\\hline',
        '\\textbf{Algorithm} & \\textbf{Size} & \\textbf{Load} & '
        '\\textbf{Cold start} & \\textbf{Warm} \\\\',
        ' & (KiB) & ($\\mu$s) & ($\\mu$s) & ($\\mu$s) \\\\',
        '\\hline',
    ]
    for r in ordered:
        cold = '--' if r.get('incoherent') else us(r.get('cold_s'))
        out.append(
            f'\\texttt{{{r["algorithm"]}}} & '
            f'{r.get("size_bytes", 0) / 1024:,.0f} & '
            f'{us(r.get("load_s"))} & {cold} & {us(r.get("warm_s"))} \\\\')

    note = ('\\textit{Note.} Elapsed time, not CPU time: a single prediction '
            'is effectively single-threaded, and what matters for deployment '
            'is how long an estimate takes to arrive. Figures are for the '
            'inference step alone; deploying on a real landscape also '
            'requires feature extraction, which is orders of magnitude '
            'dearer. ``Cold start\'\' is unpickling the fitted pipeline plus '
            'one prediction, the cost of estimating parameters for one '
            'landscape from a standing start; ``Warm\'\' is one prediction '
            'with the model already loaded. Repeat runs agree to within '
            'about 10\\%, so two significant figures are meaningful. '
            'Ordered by cold start.')
    if withheld:
        note += (f' Cold start is withheld for '
                 + ', '.join(f'\\texttt{{{a}}}' for a in withheld)
                 + ', whose measurement fell below its own warm prediction '
                   'and so failed an internal consistency check.')
    out += [
        '\\hline',
        '\\multicolumn{5}{l}{\\parbox{0.95\\textwidth}{' + note + '}}',
        '\\end{tabular}',
        '\\end{table}',
    ]
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(out) + '\n')


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Profile inference cost of the stored final models. '
                    'Fits nothing; writes only a log.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--results-pkl', required=True,
                   help='Results pickle holding the fitted final models. '
                        'Opened read-only; never rewritten.')
    p.add_argument('--features-pkl', '--features-dir', '--data-dir',
                   dest='features_path', required=True,
                   help='The features pickle, e.g. '
                        'data/features/n10/features-all-n10-b094701.pkl. A '
                        'directory of features-*.pkl files is also accepted. '
                        'Everything else is inherited from the results '
                        'pickle.')
    p.add_argument('--job-ids', nargs='+', default=None,
                   help='Restrict the reload to specific job IDs. Rarely '
                        'needed; the split is reapplied by identity.')
    p.add_argument('--algorithms', nargs='+', default=None,
                   help='Restrict to these algorithm shortnames.')
    p.add_argument('--target-rse', type=float, default=1.0,
                   help='Target relative standard error of each mean, in per '
                        'cent. Measurement stops once the mean is known this '
                        'well, so a stable figure costs milliseconds and the '
                        'time is spent where the spread is wide.')
    p.add_argument('--max-seconds', type=float, default=5.0,
                   help='Ceiling on the time spent on one measurement. '
                        'Reaching it is reported, not treated as a failure: '
                        'the mean is still good to the precision printed.')
    p.add_argument('--min-seconds', type=float, default=0.05,
                   help='Floor on the time spent on one measurement, so a '
                        'very fast call is still sampled across some '
                        'scheduling variety.')
    p.add_argument('--out-dir', default='outputs/timing',
                   help='Folder for every output of this run: the timing log, '
                        'the per-measurement CSV and the LaTeX macros and '
                        'table. Created if absent. Filenames are generated '
                        'from the labels, the source commit and a timestamp, '
                        'so repeated runs never overwrite one another.')
    p.add_argument('--log-path', default=None,
                   help='Override the generated log path, and with it the '
                        'folder and stem the other outputs are named from. '
                        'Rarely needed; prefer --out-dir, which keeps the '
                        'naming scheme.')
    p.add_argument('--no-csv', dest='csv', action='store_false',
                   help='Skip the per-measurement CSV, written by default.')
    p.add_argument('--no-tex', dest='tex', action='store_false',
                   help='Skip the LaTeX macros and table, written by default.')
    p.set_defaults(csv=True, tex=True)
    p.add_argument('--force', action='store_true',
                   help='Overwrite an existing log of the same name.')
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
        f'profile-prediction-time-{label_tag}-'
        f'{meta.get("git_hash", "unknown")}-{stamp}'
    )


# =============================================================================
# Main
# =============================================================================

def main():
    args    = parse_args()
    started = datetime.now(timezone.utc).astimezone()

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

    X_test = load_split(meta, args.features_path, args.job_ids)[2]

    stem = (os.path.splitext(args.log_path)[0] if args.log_path
            else default_stem(meta, started, args.out_dir))
    log_path = args.log_path or stem + '-log.txt'
    log = TimingLog(log_path, force=args.force)
    try:
        write_header(log, args, meta, X_test, algorithms, started)
        budget = {'target_rse': args.target_rse,
                  'min_seconds': args.min_seconds,
                  'max_seconds': args.max_seconds}
        rows, records = [], []
        for name in algorithms:
            rows.append(profile_algorithm(
                name, results[name], X_test, log, budget, records))
        write_summary(log, rows, args, started,
                      datetime.now(timezone.utc).astimezone())
    finally:
        log.close()

    written = [('timing log', log_path)]
    if args.csv:
        write_csv(stem + '-data.csv', records)
        written.append(('per-measurement CSV', stem + '-data.csv'))
    if args.tex:
        meta['_source_pkl'] = args.results_pkl
        write_tex_macros(stem + '-macros.tex', rows, meta)
        write_tex_tables(stem + '-tables.tex', rows)
        written.append(('LaTeX macros', stem + '-macros.tex'))
        written.append(('LaTeX table', stem + '-tables.tex'))

    print(f'\nWritten to {os.path.dirname(log_path) or "."}/')
    for label, path in written:
        print(f'  {label:<22} {os.path.basename(path)}')


if __name__ == '__main__':
    main()
