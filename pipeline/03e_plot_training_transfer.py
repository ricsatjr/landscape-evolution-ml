#!/usr/bin/env python
"""
03e_plot_training_transfer.py
-----------------------------
Every manuscript output of the training and transfer analysis, from one
command: the three subfigures, a page proof, and the two tables.

Outputs
-------
    subfig-A-training-indiv-<hash>.pdf    nested-CV scores, log U, Ks, Kh
    subfig-B-training-ratio-<hash>.pdf    nested-CV scores, log U/Ks, Kh/Ks
    subfig-C-transfer-<alg>-<hash>.pdf    predicted against true, 2x2
    figure-proof-<hash>.png               the three laid out on the page
    table-1-transfer-<hash>.csv / .tex    R^2 with intervals, all algorithms
    within-condition-equivalence-<hash>.csv   n10 vs n01, paired

A and B are composed side by side in LaTeX, C below them; the proof shows
that arrangement so the fit can be checked without a LaTeX round trip.
Everything is regenerated on every run, so the set cannot drift apart.

Inputs
------
Resolved from ``--git-hash`` under ``--models-dir`` by the conventional
layout, so the usual command carries no paths:

    <models>/n10/indiv/nested-cv-results-full-*-<hash>.pkl
    <models>/n01/indiv/nested-cv-results-full-*-<hash>.pkl
    <models>/n10/ratio/nested-cv-results-full-*-<hash>.pkl
    <models>/n01/ratio/nested-cv-results-full-*-<hash>.pkl
    <models>/transfer-noise/transfer-noise-<hash>.pkl

Each must match exactly one file; a missing or ambiguous one is an error
naming the pattern that failed.

No model is loaded and no feature file is read.  A and B need only the
nested-CV fold scores, and C and the tables come from the transfer pkl,
which carries the held-out predictions that
``03d_evaluate_transfer_noise.py`` saved.  So this stage runs anywhere the
pkls are, and ``03d`` is the only place that touches ``pipeline_utils``,
the features and the steady-state manifest.

Usage
-----
    python pipeline/03e_plot_training_transfer.py --git-hash 42faa50

Notes
-----
Subfigures are produced at the width they will occupy on the page, and the
proof places each at its own natural width.  Nothing is scaled, so the type
is the same size in all three; do not resize them in ``\\includegraphics``.

The R^2 in A and B is the outer-fold score from nested cross-validation.
The R^2 in C and the tables is computed on the held-out set against the 1:1
line.  Both are near 1 for the within-condition ratio models and a reader
will take them for the same quantity, so the caption has to distinguish
them.
"""

import argparse
import glob
import io
import os
import pickle
import re

import matplotlib
matplotlib.use('Agg')  # non-interactive backend, as elsewhere in the pipeline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Constants
# =============================================================================

# Rows of A, B and C alike, top to bottom, so "row" means one thing on the
# composed page.
CONDITIONS = ['n01', 'n10']

# Fixed order, grouped by algorithm family: linear, instance-based, kernel,
# single tree, tree ensembles, neural network. Never sorted by score --- a
# per-panel performance sort puts a different algorithm at each x position
# in each panel, and at a different row in each table.
ALGORITHM_ORDER = ['lin', 'lso', 'knn', 'svm', 'dtr', 'rfo', 'gbs', 'mlp']

# Order of the training-condition blocks in the table.  Deliberately not
# CONDITIONS: the figures run n01 then n10 down the page, the table runs
# n10 first.  Change this, not CONDITIONS, to make the two agree.
TABLE_TRAIN_ORDER = ['n10', 'n01']

# Bare symbols, with no logarithm, because the two uses need it in different
# places: A and B carry it inside the mathematics of a panel title, while C
# puts it in the running text of an axis label ("true log U/Ks").  Holding
# one dict of symbols and adding the logarithm at each use keeps the two from
# doubling it up.
SYMBOL = {'u': 'U', 'ks': 'K_s', 'kh': 'K_h',
          'u_ks': 'U/K_s', 'kh_ks': 'K_h/K_s'}


def math(target: str) -> str:
    """``$U/K_s$`` --- the symbol alone."""
    return f'${SYMBOL.get(target, target)}$'


def log_math(target: str) -> str:
    """``$\\log U/K_s$`` --- the symbol under a logarithm."""
    return rf'$\log {SYMBOL.get(target, target)}$' if target in SYMBOL \
        else target

# Colour is bound to the test condition in C and never to the within/cross
# role, which changes from panel to panel; marker shape repeats the binding
# so the two stay separable in greyscale.
TEST = {
    'n10': dict(color='#0072B2', marker='o'),
    'n01': dict(color='#D55E00', marker='^'),
}

POINT_GREY = '#9A9A9A'
META_GREY = '#6B6B6B'

# Final widths on the page, and height as a fraction of width.
GEOMETRY = {
    'A': dict(width_cm=11.0, aspect=0.62),
    'B': dict(width_cm=7.3,  aspect=0.90),
    'C': dict(width_cm=14.0, aspect=0.935),
}

PAGE_W_MM, PAGE_H_MM, PAGE_GAP_MM = 183.0, 240.0, 3.0
PROOF_DPI, RASTER_DPI = 150, 300

FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
]


# =============================================================================
# Input resolution
# =============================================================================

def resolve_one(pattern: str) -> str:
    """Return the single file matching *pattern*, or fail naming it."""
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No file matches {pattern}")
    if len(hits) > 1:
        raise ValueError(
            f"{len(hits)} files match {pattern}; expected one:\n  "
            + "\n  ".join(hits)
        )
    return hits[0]


def resolve_inputs(models_dir: str, git_hash: str) -> dict:
    """Locate the four nested-CV bundles and the transfer pkl by hash."""
    paths = {}
    for kind in ('indiv', 'ratio'):
        for cond in CONDITIONS:
            paths[(kind, cond)] = resolve_one(os.path.join(
                models_dir, cond, kind,
                f'nested-cv-results-full-*-{git_hash}.pkl'))
    paths['transfer'] = resolve_one(os.path.join(
        models_dir, 'transfer-noise', f'transfer-noise-{git_hash}.pkl'))
    return paths


def load_pkl(path: str) -> dict:
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def algorithms_of(bundle: dict) -> list:
    """Algorithm shortnames in the canonical family-grouped order."""
    present = {k for k in bundle if k != '_meta'}
    known = [a for a in ALGORITHM_ORDER if a in present]
    return known + sorted(present - set(known))


def fold_scores(bundle: dict, alg: str) -> np.ndarray:
    """An ``(n_folds, n_targets)`` array of outer-fold R^2."""
    if 'per_target_r2' not in bundle[alg]:
        raise ValueError(
            f"'per_target_r2' absent for {alg}; the bundle predates "
            f"per-target fold scores."
        )
    return np.asarray([np.asarray(f) for f in bundle[alg]['per_target_r2']],
                      dtype=float)


def check_pair(b10: dict, b01: dict, kind: str) -> list:
    """Raise unless the two bundles cover the same targets and algorithms."""
    l10, l01 = list(b10['_meta']['label_names']), list(b01['_meta']['label_names'])
    if l10 != l01:
        raise ValueError(f"{kind}: targets differ, n10={l10}, n01={l01}.")
    if algorithms_of(b10) != algorithms_of(b01):
        raise ValueError(f"{kind}: algorithms differ between conditions.")
    return l10


# =============================================================================
# Shared style
# =============================================================================

def style():
    """Three font sizes, open frame, outward ticks."""
    base, mid, small = 9, 8, 7
    plt.rcParams.update({
        'font.size': base, 'axes.labelsize': base, 'axes.titlesize': base,
        'legend.fontsize': mid, 'xtick.labelsize': small,
        'ytick.labelsize': small, 'axes.titlelocation': 'left',
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'savefig.dpi': 400,
        'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def figsize_for(key: str) -> tuple:
    g = GEOMETRY[key]
    w = g['width_cm'] / 2.54
    return (w, w * g['aspect'])


# =============================================================================
# Subfigures A and B --- nested-CV scores
# =============================================================================

def plot_nested_cv(bundles: dict, targets: list, algs: list,
                   output_path: str, key: str):
    """Conditions (rows) by targets (columns), each outer fold with its mean.

    The scale is shared across every panel: the rows are the two error
    conditions and whether performance is equivalent across them is one of
    the claims the figure carries, so separately scaled rows would make
    that comparison unavailable.  A and B are scaled independently of each
    other --- a shared scale flattens both at this panel size.
    """
    style()
    n_rows, n_cols = len(CONDITIONS), len(targets)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize_for(key),
                             sharex=True, sharey=True, squeeze=False)

    for i, cond in enumerate(CONDITIONS):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            t = list(bundles[cond]['_meta']['label_names']).index(target)
            for k, alg in enumerate(algs):
                s = fold_scores(bundles[cond], alg)[:, t]
                ax.plot(np.full(len(s), k), s, lw=0, marker='o', ms=2.4,
                        mfc=POINT_GREY, mec='none', alpha=0.55, zorder=2)
                ax.plot([k - 0.32, k + 0.32], [s.mean()] * 2, lw=1.4, c='k',
                        solid_capstyle='butt', zorder=3)
            ax.set_xticks(np.arange(len(algs)))
            ax.set_xlim(-0.7, len(algs) - 0.3)
            if i == n_rows - 1:
                ax.set_xticklabels(algs, rotation=90)
            if i == 0:
                ax.set_title(log_math(target), loc='center')
            if j == 0:
                ax.set_ylabel('$R^2$')
            # The condition is marked in every panel rather than once per
            # row, so no panel depends on its neighbours to be identified.
            # The scores sit high or mid-panel, so the lower right is free.
            ax.annotate(cond, (0.96, 0.05), xycoords='axes fraction',
                        ha='right', va='bottom', fontsize=7, color=META_GREY)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path)
    return fig          # caller renders it for the proof, then closes it


# =============================================================================
# Subfigure C --- predicted against true
# =============================================================================

def plot_transfer(y_true: np.ndarray, pred: dict, cells: pd.DataFrame,
                  labels: list, alg: str, output_path: str):
    """Rows are the training condition, columns the target.

    Each key entry names the cell as source->test, so it identifies both
    the model and the data it was given.  Both entries of a panel share a
    source, which is what tells the reader which model the panel is: no
    title or row label is needed, and the target comes from the axis
    labels.  Nothing is drawn through the points --- a fitted line pulls
    the eye onto the cloud's own trend, when what matters is its distance
    from 1:1.
    """
    style()
    fig, axes = plt.subplots(len(CONDITIONS), len(labels),
                             figsize=figsize_for('C'), squeeze=False)

    def r2_of(source, test, target):
        row = cells[(cells['alg'] == alg)
                    & (cells['cell'] == f'{source}->{test}')
                    & (cells['target'] == target)
                    & (cells['metric'] == 'r2')]['point']
        if row.empty:
            raise ValueError(
                f"No R^2 for {alg} {source}->{test} {target} in the "
                f"transfer results.")
        return float(row.iloc[0])

    for i, source in enumerate(CONDITIONS):
        for j, target in enumerate(labels):
            ax = axes[i, j]
            disp = math(target)
            series = [y_true[:, j]] + [pred[f'{source}->{t}'][:, j]
                                       for t in CONDITIONS]
            lo, hi = min(v.min() for v in series), max(v.max() for v in series)
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad

            ax.plot([lo, hi], [lo, hi], ls='--', c='k', lw=0.8, zorder=1)
            for test in CONDITIONS:
                within = (test == source)
                ax.plot(y_true[:, j], pred[f'{source}->{test}'][:, j], lw=0,
                        ms=2.6, marker=TEST[test]['marker'],
                        mfc=TEST[test]['color'], mec='none', alpha=0.45,
                        zorder=3 if within else 2,
                        label=f"{source}\u2192{test}:  "
                              f"$R^2$ = {r2_of(source, test, target):.2f}")

            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect('equal')  # so the 1:1 line reads at 45 degrees
            ax.set_xlabel(f'true log {disp}')
            ax.set_ylabel(f'predicted log {disp}')

            # Key goes in whichever corner the clouds leave free: the cross
            # cloud lies either above the 1:1 line or below it, never both.
            cross = [t for t in CONDITIONS if t != source][0]
            above = (pred[f'{source}->{cross}'][:, j] - y_true[:, j]).mean() > 0
            ax.legend(loc='lower right' if above else 'upper left',
                      fontsize=7, frameon=False, handletextpad=0.2,
                      borderpad=0.2, labelspacing=0.4, labelcolor=META_GREY)

    # Panels are numbered, not lettered: the subfigures carry A, B, C, and
    # two lettering systems would make "panel a" ambiguous in the text.
    # Just inside the y axis and above the data, clear of the keys.
    for ax, n in zip(axes.ravel(), '1234'):
        ax.annotate(n, (0.02, 1.02), xycoords='axes fraction',
                    fontweight='bold', fontsize=10, va='bottom', ha='left')
    fig.tight_layout()
    fig.savefig(output_path)
    return fig          # caller renders it for the proof, then closes it


# =============================================================================
# Page proof
# =============================================================================

def saved_size_mm(path: str) -> tuple:
    """The size the saved file occupies when placed without scaling.

    Read from the file's own header, so it is the size LaTeX will use.
    A PDF's /MediaBox and an SVG's width and height are plain text in what
    matplotlib writes, so no PDF or SVG library is needed; a PNG carries
    its resolution in the file.

    Not taken from the raster below: Agg and the PDF backend measure text
    slightly differently, so the raster's own width can be about 0.1 % off
    the saved file's.  Immaterial for the fit, but this is the number that
    goes into the manuscript, so it comes from the file.
    """
    ext = path.lower().rsplit('.', 1)[-1]
    if ext == 'pdf':
        box = re.search(rb'/MediaBox\s*\[\s*([\d.+-]+)\s+([\d.+-]+)\s+'
                        rb'([\d.+-]+)\s+([\d.+-]+)\s*\]',
                        open(path, 'rb').read())
        if not box:
            raise ValueError(f"No /MediaBox in {path}; cannot size it.")
        x0, y0, x1, y1 = (float(v) for v in box.groups())
        return (x1 - x0) / 72 * 25.4, (y1 - y0) / 72 * 25.4
    if ext == 'svg':
        head = open(path, 'rb').read(2048)
        got = dict((k.decode(), float(v))
                   for k, v, _ in re.findall(
                       rb'(width|height)="([\d.]+)pt"', head))
        if {'width', 'height'} - set(got):
            raise ValueError(f"No width and height in points in {path}.")
        return got['width'] / 72 * 25.4, got['height'] / 72 * 25.4
    from PIL import Image
    im = Image.open(path)
    dpi = (im.info.get('dpi') or (400, 400))[0] or 400
    return im.width / dpi * 25.4, im.height / dpi * 25.4


def render(fig):
    """Rasterise a figure as it was just saved, for the proof.

    This script drew the subfigures, so the proof renders them again from
    the figure object rather than reading the saved files back.  That keeps
    the dependencies to matplotlib and the Pillow it already brings --- no
    PDF reader --- and removes a failure mode: a reader that rendered a PDF
    differently from the way matplotlib wrote it would misreport the fit.
    """
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=RASTER_DPI)  # same tight bounding box
    buf.seek(0)
    im = Image.open(buf)
    im.load()
    return im.convert('RGB')


def make_proof(rows: list, output_path: str) -> dict:
    """Lay the subfigures out at their natural widths and report the fit.

    Each row is a list of ``(letter, name, image, width_mm, height_mm)``
    panels, as ``render`` returned them.  Natural width is the intended
    width: each subfigure was produced at the size it will occupy, so
    placing it at anything else would rescale its type.  Taking the width
    from the render rather than from an argument removes the one coupling
    that is not in the code --- a width passed here that no longer matches
    what the renderer produced.
    """
    from PIL import Image, ImageDraw, ImageFont
    px = PROOF_DPI / 25.4
    W, H = int(PAGE_W_MM * px), int(PAGE_H_MM * px)
    gap = int(PAGE_GAP_MM * px)

    font = ImageFont.load_default()
    for cand in FONT_CANDIDATES:
        if os.path.exists(cand):
            font = ImageFont.truetype(cand, 20)
            break

    loaded, report = [], []
    for row in rows:
        imgs = []
        for letter, name, im, w_mm, h_mm in row:
            size = (max(1, round(w_mm * px)), max(1, round(h_mm * px)))
            imgs.append((letter, im.resize(size, Image.LANCZOS)))
            report.append({'letter': letter, 'file': name,
                           'w_mm': w_mm, 'h_mm': h_mm})
        loaded.append(imgs)

    heights = [max(im.height for _, im in r) for r in loaded]
    total = sum(heights) + gap * (len(loaded) - 1)

    page = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(page)
    draw.rectangle([0, 0, W - 1, H - 1], outline='#CCCCCC')

    y = 0
    for imgs, h in zip(loaded, heights):
        x = max(0, (W - sum(im.width for _, im in imgs)) // 2)
        for letter, im in imgs:
            page.paste(im, (x, y))
            draw.text((x + 4, y + 2), letter, fill='black', font=font)
            x += im.width
        y += h + gap

    rule = min(H - 1, total + gap)
    draw.line([0, rule, W, rule], fill='#DDDDDD')
    draw.text((4, rule + 4), 'Figure N.  <caption>', fill='#888888', font=font)
    page.save(output_path)

    return {'subfigures': report, 'total_mm': total / px,
            'free_mm': (H - total) / px, 'overflows': total > H}


# =============================================================================
# Tables
# =============================================================================

def target_sigma(cells: pd.DataFrame, target: str) -> float:
    """SD of the held-out log target, recovered from RMSE and R^2.

    R^2 = 1 - SSE/SST and RMSE^2 = SSE/n give RMSE = sigma*sqrt(1-R^2), and
    every cell shares one held-out set, so every cell implies the same
    sigma.  Recovering it from the whole table and checking the spread is a
    consistency check on the results as well as a way to get the value.
    """
    sub = cells[cells['target'] == target]
    r2 = sub[sub['metric'] == 'r2'].set_index(['alg', 'cell'])['point']
    rmse = sub[sub['metric'] == 'rmse'].set_index(['alg', 'cell'])['point']
    implied = (rmse / np.sqrt(1.0 - r2)).to_numpy()
    if np.ptp(implied) > 1e-6:
        raise ValueError(
            f"{target}: implied sigma varies by {np.ptp(implied):.2e} across "
            f"cells; the table does not come from one held-out set."
        )
    return float(implied.mean())


def table_1(cells: pd.DataFrame, labels: list, algs: list) -> pd.DataFrame:
    """R^2 with its bootstrap interval, one row per cell.

    Grouped the way subfigure C is: by the condition the model was trained
    on, then by target, then by algorithm.  The condition the model was
    trained on comes first in each block and the other second, so the first
    column is always the within-condition score and the second always the
    cross-condition one --- the same pairing as a panel of C, for all eight
    algorithms rather than one.

    Long rather than wide, because the two test sets swap between the two
    halves of the table: a wide frame would need column names that mean
    different things in different blocks.
    """
    # sigma is no longer printed in the table, but it stays in the CSV: it
    # is what converts an R^2 back to a physical error factor,
    # 10**(sigma * sqrt(1 - R^2)), for a reader who wants that reading.
    sub = cells[cells['metric'] == 'r2']
    rows = []
    for train in TABLE_TRAIN_ORDER:
        for target in labels:
            sig = target_sigma(cells, target)
            block = sub[(sub['source'] == train) & (sub['target'] == target)]
            tests = [train] + [c for c in TABLE_TRAIN_ORDER if c != train]
            for alg in algs:
                for test in tests:
                    r = block[(block['test_set'] == test)
                              & (block['alg'] == alg)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    rows.append({
                        'train': train, 'target': target,
                        'sigma': round(sig, 4), 'alg': alg,
                        'tested_on': test,
                        'role': 'within' if test == train else 'cross',
                        'r2': round(float(r['point']), 4),
                        'ci_lo': round(float(r['ci_lo']), 4),
                        'ci_hi': round(float(r['ci_hi']), 4),
                    })
    return pd.DataFrame(rows)


def table_s1(deltas: pd.DataFrame, labels: list, algs: list) -> pd.DataFrame:
    """Within-n10 minus within-n01 in R^2, with the bootstrap interval."""
    contrast = 'n10->n10 - n01->n01'
    sub = deltas[(deltas['metric'] == 'r2')
                 & (deltas['contrast'] == contrast)]
    if sub.empty:
        raise ValueError(f"Contrast {contrast!r} absent from the deltas table.")
    rows = []
    for target in labels:
        for alg in algs:
            r = sub[(sub['target'] == target) & (sub['alg'] == alg)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({'target': target, 'alg': alg,
                         'delta_r2': round(float(r['point']), 4),
                         'ci_lo': round(float(r['ci_lo']), 4),
                         'ci_hi': round(float(r['ci_hi']), 4),
                         'excludes_zero': bool(r['excludes_zero']),
                         'n_bootstrap': int(r['n_bootstrap']),
                         'ci': float(r['ci'])})
    return pd.DataFrame(rows)


def tex_num(value: float, places: int = 2, sign: bool = False) -> str:
    """Format for a LaTeX table, with a real minus rather than a hyphen."""
    s = f'{value:+.{places}f}' if sign else f'{value:.{places}f}'
    return s.replace('-', '$-$')


def tex_table_1(df: pd.DataFrame, labels: list, n_test: int,
                n_boot: int, ci: float) -> str:
    """Table 1 as a booktabs fragment, one block per training condition.

    Targets span pairs of columns and the two test sets sit under each, so
    one row carries an algorithm's whole behaviour: within and cross, for
    both targets.  The pairs that matter --- how one algorithm fares on the
    two targets --- are then side by side rather than a block apart.

    Cells are the interval alone.  The point estimate lies within the
    middle half of its own interval in every cell, so the interval places
    it closely enough, and dropping it takes about a quarter off the width.
    The point estimates remain in the CSV.

    The test-set sub-heading is repeated for each block because the two
    columns swap over: the within-condition test always comes first.
    """
    n_t = len(labels)
    span = lambda i: f'{2 * i + 2}-{2 * i + 3}'
    out = [r'\begin{table}[htbp]', r'  \centering',
           r'  \caption{Cross-condition transfer of LEM parameter recovery, '
           f'eight algorithms, $n = {n_test}$ held-out landscapes shared by '
           f'every entry. Entries are the {ci:g}\\% percentile interval of '
           r'$R^2$ against the 1:1 line, over '
           f'{n_boot:,} paired bootstrap resamples; point estimates '
           r'accompany this table as a CSV. Within each block the model was '
           r'trained on the condition in the block heading, so the first '
           r'column of each pair is the within-condition result and the '
           r'second the cross-condition one. $R^2$ is scaled by the spread '
           r'of its own target, so it is comparable within a target but not '
           r'between them.}',
           r'  \label{tab:transfer}',
           r'  \begin{tabular}{l' + 'c' * (2 * n_t) + '}', r'    \toprule']

    def cell(r):
        return f"[{tex_num(r['ci_lo'])}, {tex_num(r['ci_hi'])}]"

    for b, train in enumerate(TABLE_TRAIN_ORDER):
        blk = df[df['train'] == train]
        if blk.empty:
            continue
        tests = list(dict.fromkeys(blk['tested_on']))
        sig = {t: blk[blk['target'] == t]['sigma'].iloc[0] for t in labels
               if not blk[blk['target'] == t].empty}
        if b:
            out.append(r'    \midrule')
        out += [f'    \\multicolumn{{{2 * n_t + 1}}}{{l}}'
                f'{{\\textbf{{Trained on {train}}}}} \\\\',
                '     & ' + ' & '.join(
                    f'\\multicolumn{{2}}{{c}}{{{log_math(t)}}}'
                    for t in labels if t in sig) + r' \\',
                '    ' + ' '.join(f'\\cmidrule(lr){{{span(i)}}}'
                                  for i in range(n_t)),
                '     & ' + ' & '.join(f'on {t}' for t in tests * n_t) + r' \\',
                r'    \midrule']
        for alg in dict.fromkeys(blk['alg']):
            cs = []
            for target in labels:
                rs = blk[(blk['alg'] == alg) & (blk['target'] == target)]
                if rs.empty:
                    cs += ['--'] * len(tests)
                    continue
                rs = rs.set_index('tested_on')
                cs += [cell(rs.loc[t]) for t in tests]
            out.append(f"    \\texttt{{{alg}}} & {' & '.join(cs)} \\\\")
    out += [r'    \bottomrule', r'  \end{tabular}', r'\end{table}']
    return '\n'.join(out)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='All manuscript outputs of the training and transfer '
                    'analysis, from one command.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--git-hash', required=True,
                   help='Hash the inputs are tagged with, e.g. 42faa50.')
    p.add_argument('--models-dir', default='data/models',
                   help='Root the conventional layout is resolved under.')
    p.add_argument('--output-dir', default='data/models/manuscript',
                   help='Directory for the subfigures, proof and tables.')
    p.add_argument('--alg', default='mlp',
                   help='Algorithm drawn in subfigure C. One per figure.')
    p.add_argument('--format', default='pdf', choices=['pdf', 'png', 'svg'],
                   help='Subfigure format. Vector by default, for inclusion '
                        'at reduced size.')
    p.add_argument('--no-proof', action='store_true',
                   help='Skip the page proof.')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    h = args.git_hash

    print('Resolving inputs...')
    paths = resolve_inputs(args.models_dir, h)
    for k, v in paths.items():
        print(f'  {str(k):22s} {v}')

    bundles = {k: load_pkl(v) for k, v in paths.items()}
    transfer = bundles.pop('transfer')
    indiv = {c: bundles[('indiv', c)] for c in CONDITIONS}
    ratio = {c: bundles[('ratio', c)] for c in CONDITIONS}
    indiv_targets = check_pair(indiv['n10'], indiv['n01'], 'indiv')
    ratio_targets = check_pair(ratio['n10'], ratio['n01'], 'ratio')
    algs = algorithms_of(indiv['n10'])

    for key in ('y_true', 'predictions', 'summary_cells', 'summary_deltas'):
        if key not in transfer:
            raise ValueError(
                f"'{key}' absent from {paths['transfer']}; re-run "
                f"03d_evaluate_transfer_noise.py, which saves it."
            )
    y_true = np.asarray(transfer['y_true'])
    cells = transfer['summary_cells']
    deltas = transfer['summary_deltas']
    labels = list(transfer['_meta']['label_names'])
    n_test = int(transfer['_meta']['n_test'])
    if args.alg not in transfer['predictions']:
        raise ValueError(f"--alg {args.alg!r} absent from the transfer "
                         f"results. Available: "
                         f"{sorted(transfer['predictions'])}")

    print(f'\n  algorithms : {algs}')
    print(f'  indiv      : {indiv_targets}')
    print(f'  ratio      : {ratio_targets}')
    print(f'  held out   : {n_test:,} landscapes')

    print('\nSubfigures...')
    out_a = os.path.join(args.output_dir,
                         f'subfig-A-training-indiv-{h}.{args.format}')
    out_b = os.path.join(args.output_dir,
                         f'subfig-B-training-ratio-{h}.{args.format}')
    out_c = os.path.join(args.output_dir,
                         f'subfig-C-transfer-{args.alg}-{h}.{args.format}')
    figs = [
        ('A', out_a, plot_nested_cv(indiv, indiv_targets, algs, out_a, 'A')),
        ('B', out_b, plot_nested_cv(ratio, ratio_targets, algs, out_b, 'B')),
        ('C', out_c, plot_transfer(y_true, transfer['predictions'][args.alg],
                                   cells, labels, args.alg, out_c)),
    ]
    panels = {}
    for letter, path, fig in figs:
        print(f'  {path}')
        if not args.no_proof:
            w_mm, h_mm = saved_size_mm(path)
            panels[letter] = (letter, os.path.basename(path),
                              render(fig), w_mm, h_mm)
        plt.close(fig)

    print('\nTables...')
    t1 = table_1(cells, labels, algs)
    ts1 = table_s1(deltas, labels, algs)
    n_boot = int(transfer['_meta']['n_bootstrap'])
    ci_pct = float(transfer['_meta']['ci'])
    csv_path = os.path.join(args.output_dir, f'table-1-transfer-{h}.csv')
    tex_path = os.path.join(args.output_dir, f'table-1-transfer-{h}.tex')
    t1.to_csv(csv_path, index=False)
    with open(tex_path, 'w') as fh:
        fh.write(tex_table_1(t1, labels, n_test, n_boot, ci_pct) + '\n')
    print(f'  {csv_path}\n  {tex_path}')

    # Not a manuscript table: the paired within-condition comparison is a
    # single sentence in the text, and this is the record behind it.
    eq_path = os.path.join(args.output_dir,
                           f'within-condition-equivalence-{h}.csv')
    ts1.to_csv(eq_path, index=False)
    print(f'  {eq_path}')

    status = 0
    if not args.no_proof:
        print('\nPage proof...')
        proof = os.path.join(args.output_dir, f'figure-proof-{h}.png')
        info = make_proof([[panels['A'], panels['B']], [panels['C']]], proof)
        for sub in info['subfigures']:
            print(f"  {sub['letter']}  {sub['file'][:43]:45s}"
                  f"{sub['w_mm']:7.1f} x {sub['h_mm']:6.1f} mm")
        print(f"  total {info['total_mm']:.1f} mm of {PAGE_H_MM:g}; "
              f"{info['free_mm']:.1f} mm left for the caption")
        print(f'  {proof}')
        if info['overflows']:
            print('\n  OVERFLOW: the content is taller than the text block.')
            status = 1
    return status


if __name__ == '__main__':
    raise SystemExit(main())
