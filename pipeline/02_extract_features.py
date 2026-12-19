#!/usr/bin/env python
# coding: utf-8
"""
02_extract_features.py
======================
Extracts topographic features from synthetic landscape elevation grids for
training the LE-ML inverse model pipeline.

This script implements the feature generation step and operates in two
stages that can be run independently:

Stage 1 -- rasnet
    Loads a steady-state elevation grid (.npy), adds measurement noise,
    runs D8 flow routing, constructs the drainage network, and saves an
    intermediate rasnet (.pkl) file containing the Landlab grid, watershed
    mask, NetworkX drainage graph, and LE parameter labels.

    Intermediate rasnet files are saved because Stage 1 is computationally
    expensive (flow routing + network construction). Saving the intermediate
    objects allows Stage 2 (feature computation) to be rerun independently
    without re-executing the flow routing, which is useful when exploring
    alternative feature definitions or aggregation methods.

Stage 2 -- features
    Loads rasnet (.pkl) files and computes the full 39-feature vector for
    each landscape: 28 raster-based features and 11 network-based
    features. Saves label-feature
    DataFrames as .pkl files ready for model training.

Usage
-----
    # Run Stage 1 only (rasnet extraction):
    python 02_extract_features.py --stage rasnet \\
        --data-dir data/landscapes/ --job-id 42 --rasnet-dir data/rasnet/

    # Run Stage 2 only (feature computation from saved rasnets):
    python 02_extract_features.py --stage features \\
        --data-dir data/rasnet/ --job-id 42 --output-dir data/features/

    # Run both stages end-to-end with separate directories:
    python 02_extract_features.py --stage all \\
        --data-dir data/landscapes/ --job-id 42 \\
        --rasnet-dir data/rasnet/ --output-dir data/features/

    # Run both stages with rasnet and features in the same directory:
    python 02_extract_features.py --stage all \\
        --data-dir data/landscapes/ --job-id 42 --output-dir data/features/

Arguments
---------
    --stage         Pipeline stage to run: 'rasnet', 'features', or 'all'
    --data-dir      Input data directory (elevts for 'rasnet'; rasnet files
                    for 'features'; elevts for 'all')
    --job-id        Job identifier for filtering files (int, or 'all' for all)
    --rasnet-dir    Directory for rasnet intermediate files; output of Stage 1
                    and input of Stage 2. Defaults to --output-dir if not set.
    --output-dir    Directory for final features-{job_id}.pkl output
                    (default: current directory)
    --elev-err      Elevation measurement error magnitude in meters (default: 10)
    --ts-index      Time step index to extract from elevation time series
                    (default: 99, i.e., the final steady-state snapshot).
                    Ignored when --transient-map is provided.
    --transient-map Path to transient_map.csv produced by
                    01b_select_transient_snapshots.py. When provided, each
                    landscape uses its own selected_ts_index rather than a
                    uniform --ts-index. Both Stage 1 and Stage 2 use the map
                    to construct exact rasnet filenames, preventing accidental
                    mixing of transient and steady-state files.

Output (Stage 1)
----------------
    rasnet-n{elev_err}-{job_id}-{landscape_idx}-{ts_index}.pkl
        Pickle file containing:
        [le_params, mg, mask, chNet, wsOutlets, wsOutletsDA]

Output (Stage 2)
----------------
    features-{job_id}.pkl
        Pandas DataFrame with LE parameter labels and 39 topographic features
        for all landscapes in the specified job.

Feature Names
-------------
    Raster-based (28 features):
        Z_mean, Z_cv, Z_med, Z_max, Z_skew, Z_kurt
        grd_mean, grd_std, grd_med, grd_max, grd_skew, grd_kurt
        crv_mean, crv_std, crv_min, crv_med, crv_max, crv_skew, crv_kurt
        htcrv_mean, htcrv_std, htcrv_min, htcrv_med, htcrv_max,
        htcrv_skew, htcrv_kurt
        hyp_int
        Ly

    Network-based (11 features):
        n_nodes, Rb, Rl, Rb0, Rl0
        n0, L0, l0_mean, rlf0_mean, grd0_mean, path_max

See DATA_PROVENANCE.md for the elevation noise seed convention used
during feature extraction.

Dependencies
------------
    landlab >= 2.9.2, networkx >= 3.4.2, numpy, scipy, pandas
    See environment.yml for pinned versions.
"""

import sys
import time
import os
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy import ndimage
import scipy.stats as st


from landlab import RasterModelGrid
from landlab.components import (
    FlowAccumulator,
    DepressionFinderAndRouter,
    ChannelProfiler,
)
from landlab.utils.watershed import get_watershed_masks

from pipeline_utils import _git_hash


# =============================================================================
# FIXED CONSTANTS
# =============================================================================

ELEV_ERR   = 10.0  # Default elevation measurement error magnitude (m)
                    # Represents ±10m random noise simulating DEM uncertainty
                    # (Mercuri et al., 2006)
TS_INDEX   = 99    # Default time step index for steady-state snapshot
                    # Index 99 = final time step (t = T_ss); zero-based
DX         = 30    # Grid cell resolution (m); must match forward model

MEDIAN_FILTER_SIZE = 5   # Size of median filter applied before gradient and
                          # curvature computation
HTCURV_MAX_GRAD    = 20  # Maximum gradient (degrees) for hilltop curvature
                          # cells (Hurst et al., 2012)


# =============================================================================
# UTILITY
# =============================================================================

def make_elev_seed(job_id, landscape_idx, ts_index):
    """
    Compute the random seed for elevation measurement noise added during
    feature extraction (Stage 1).

    The seed is constructed by string-concatenating job_id, landscape_idx,
    and ts_index and adding 1:

        elev_seed = int(str(job_id) + str(landscape_idx) + str(ts_index)) + 1

    This convention is deliberately different from the landscape generation
    seed (100 * job_id + landscape_idx) to ensure that the measurement noise
    added during feature extraction is statistically independent of the
    initial elevation noise used during landscape evolution. See
    DATA_PROVENANCE.md for full documentation of both seed conventions.

    Parameters
    ----------
    job_id : int
        Job identifier.
    landscape_idx : int
        Landscape index within the job.
    ts_index : int
        Time step index of the elevation snapshot.

    Returns
    -------
    int
        Random seed for elevation noise.

    Examples
    --------
    >>> make_elev_seed(9916, 1, 99)
    991620
    """
    return int(f"{job_id}{landscape_idx}{ts_index}") + 1


# =============================================================================
# STAGE 1: GRID LOADING AND DRAINAGE NETWORK CONSTRUCTION
# =============================================================================

def load_elev_grid(fp, dx=DX, elev_err=ELEV_ERR,
                   elev_seed=None, add_noise=True):
    """
    Load a steady-state elevation grid from a .npy file into a Landlab
    RasterModelGrid, and optionally add elevation measurement noise.

    The .npy file contains core node elevations only. This function pads the
    array with a 1-cell boundary (zero elevation) to restore the full grid
    including open boundary rows, then sets up the same boundary conditions
    used during landscape generation (closed left/right, open top/bottom).

    Noise simulates DEM measurement uncertainty.
    Noise is drawn from a uniform distribution over [-elev_err, +elev_err],
    i.e., (np.random.rand() - 0.5) * elev_err * 2. The resulting negative
    elevations are set to zero to prevent unphysical values.

    Parameters
    ----------
    fp : str or Path
        Path to .npy elevation grid file.
    dx : float
        Grid cell resolution (m). Default: DX (30 m).
    elev_err : float
        Half-range of uniform elevation noise (m). Default: ELEV_ERR (10 m).
    elev_seed : int or None
        Random seed for elevation noise. Use make_elev_seed() to compute.
        See DATA_PROVENANCE.md for seed convention.
    add_noise : bool
        If True, add random elevation noise. Default: True.

    Returns
    -------
    mg : RasterModelGrid
        Landlab grid with 'topographic__elevation' field populated.
    """
    # Load core node elevations and pad with 1-cell zero boundary
    arr = np.load(fp)
    arr = np.pad(arr, pad_width=1, mode='constant', constant_values=0)

    nY, nX = arr.shape
    mg = RasterModelGrid((nY, nX), dx)

    # Boundary conditions matching landscape generation (01_generate_landscapes.py)
    mg.set_closed_boundaries_at_grid_edges(
        right_is_closed=True,
        top_is_closed=False,
        left_is_closed=True,
        bottom_is_closed=False,
    )

    # Initialize elevation field
    z = mg.add_zeros("topographic__elevation", at="node")
    z += arr.flatten()

    # Add elevation measurement noise
    if add_noise:
        np.random.seed(elev_seed)   # See DATA_PROVENANCE.md
        noise = (np.random.rand(mg.number_of_nodes) - 0.5) * elev_err * 2
        z += noise

    # Enforce boundary and non-negative elevation conditions
    z[mg.status_at_node != 0] = 0
    z[:] = np.where(z >= 0, z, 0)
    mg.at_node['topographic__elevation'] = z

    return mg


def extract_channels_from_grid(mg,
                                minimum_cell_contrib_channel=1,
                                minimum_cell_contrib_outlet=1,
                                number_of_watersheds=None):
    """
    Run D8 flow routing and extract the drainage network from a Landlab grid.

    Flow routing uses D8 with depression filling (DepressionFinderAndRouter).
    The ChannelProfiler is run with no drainage area threshold
    (minimum_cell_contrib_channel=1), which extends the network into the
    hillslope domain and enables zero-order edge detection.

    Watersheds whose outlets drain into, or are adjacent to, the closed
    left/right grid boundaries are excluded from the network and masked out
    of the raster analysis. These catchments have underestimated drainage
    areas due to the boundary conditions.

    Parameters
    ----------
    mg : RasterModelGrid
        Grid with 'topographic__elevation' field.
    minimum_cell_contrib_channel : int
        Minimum contributing cells to define a channel cell. Default: 1
        (no threshold — extends network into hillslopes).
    minimum_cell_contrib_outlet : int
        Minimum contributing cells to define a watershed outlet. Default: 1.
    number_of_watersheds : int or None
        Number of watersheds to extract. None = all watersheds.

    Returns
    -------
    mg : RasterModelGrid
        Updated grid with drainage fields added at node:
        'drainage_area', 'flow__receiver_node', 'watershed__outlet'.
    rastermask : np.ndarray of bool, shape (nY, nX)
        True for valid core nodes not connected to closed boundaries.
    chNet : nx.DiGraph
        Directed acyclic graph of the drainage network with Strahler orders
        (including zero order) assigned to edges.
    wsOutlets : np.ndarray of int
        Node IDs of valid watershed outlets.
    wsOutletsDA : list of int
        Drainage areas (in cells) of valid watershed outlets.
    """
    # Flow routing
    fac = FlowAccumulator(
        mg,
        flow_director="FlowDirectorD8",
        depression_finder=DepressionFinderAndRouter,
        routing='D8',
    )
    fac.run_one_step()

    # Channel extraction with no drainage area threshold
    channels = ChannelProfiler(
        mg,
        number_of_watersheds=number_of_watersheds,
        minimum_outlet_threshold=mg.dx * mg.dy * minimum_cell_contrib_outlet,
        main_channel_only=False,
        minimum_channel_threshold=mg.dx * mg.dy * minimum_cell_contrib_channel,
    )
    channels.run_one_step()

    # Identify and exclude boundary-connected watersheds
    mg.at_node['watershed__outlet'] = get_watershed_masks(mg)
    outlets = mg.at_node['watershed__outlet'].reshape(mg.nodes.shape)
    exclude_outlets = np.unique(np.concatenate([
        outlets[:, 0:2].flatten(),
        outlets[:, -2:].flatten(),
    ]))

    # Build raster mask: True = valid core node, not boundary-connected
    rastermask = (
        (~np.isin(outlets, exclude_outlets)) *
        (np.isin(mg.nodes, mg.core_nodes))
    )

    # Build NetworkX drainage graph and assign modified Strahler orders
    chNet = _build_nx_graph(mg, channels, exclude_outlets)
    chNet = _assign_stream_order(chNet)

    # Valid outlets and their drainage areas
    wsOutlets = np.sort(
        list(set(mg.at_node['watershed__outlet']) - set(exclude_outlets))
    )
    wsOutletsDA = [
        int(da / (mg.dx * mg.dy))
        for da in mg.at_node['drainage_area'][wsOutlets]
    ]

    return mg, rastermask, chNet, wsOutlets, wsOutletsDA


def _build_nx_graph(mg, channels, exclude_outlets):
    """
    Convert a Landlab ChannelProfiler result to a NetworkX DiGraph.

    Each graph edge corresponds to one branch in the channel network.
    Edge attributes: length (m), relief (m), outlet (node ID).

    Parameters
    ----------
    mg : RasterModelGrid
    channels : ChannelProfiler
    exclude_outlets : array-like
        Outlet node IDs to exclude (boundary-connected watersheds).

    Returns
    -------
    G : nx.DiGraph or None
        Directed acyclic graph, or None if cycles are detected.
    """
    G = nx.DiGraph()

    for outlet in channels.data_structure.keys():
        if outlet in exclude_outlets:
            continue
        for branch in channels.data_structure[outlet].keys():
            # Reverse to get upstream → downstream ordering
            ids = list(channels.data_structure[outlet][branch]['ids'][::-1])
            if len(ids) <= 1:
                continue
            distances = channels.data_structure[outlet][branch]['distances'][::-1]

            # Add terminal and outlet nodes with outlet-distance attribute
            G.add_nodes_from([
                (ids[0],  {'o_dst': distances[0]}),
                (ids[-1], {'o_dst': distances[-1]}),
            ])

            # Add edge with geometric and topographic attributes
            elev = mg.at_node['topographic__elevation']
            G.add_edges_from([(
                ids[0], ids[-1],
                {
                    'length':  np.round(distances[0] - distances[-1], 2),
                    'relief':  np.round(elev[ids[0]] - elev[ids[-1]], 2),
                    'outlet':  outlet,
                }
            )])

    # Validate: all components must be directed acyclic graphs
    for component in nx.weakly_connected_components(G):
        if not nx.is_directed_acyclic_graph(G.subgraph(component)):
            print('Warning: channel network contains cycles — returning None')
            return None

    return G


def _assign_stream_order(G):
    """
    Assign modified Strahler stream order to graph edges.

    The standard Strahler ordering is modified so that terminal (source)
    branches are assigned order zero rather than order one. This emphasizes
    that the uppermost drainages may not be true streams but rather hillslope
    flow paths — i.e., zero-order basins (Tsuboyama et al., 2000). This
    extension into the hillslope domain is what makes zero-order edges
    available as features.

    Ordering rules:
      - Source nodes (in-degree = 0): assigned order 0
      - Nodes with one upstream branch: inherit upstream order
      - Nodes where all upstream branches share the same order: order + 1
      - Nodes where upstream branches differ in order: maximum upstream order

    Parameters
    ----------
    G : nx.DiGraph

    Returns
    -------
    G : nx.DiGraph
        Graph with 'str_order' attribute added to all edges.
    """
    node_order = {}

    for component in nx.weakly_connected_components(G):
        sG = G.subgraph(component)
        for node in nx.topological_sort(sG):
            if sG.in_degree(node) == 0:
                node_order[node] = 0
            else:
                upstream_orders = np.array(
                    [node_order[pred] for pred in sG.predecessors(node)],
                    dtype=int,
                )
                if len(upstream_orders) == 1:
                    node_order[node] = upstream_orders[0]
                else:
                    max_order = np.max(upstream_orders)
                    if np.all(upstream_orders == max_order):
                        node_order[node] = max_order + 1
                    else:
                        node_order[node] = max_order

    for u, v in G.edges():
        G.edges[u, v]['str_order'] = node_order[u]

    return G


# =============================================================================
# STAGE 2: RASTER FEATURE EXTRACTION
# =============================================================================

def compute_raster_features(mg, mask):
    """
    Compute 28 raster-based topographic features from a Landlab grid.

    Features are derived from four spatial fields — elevation, gradient,
    curvature, and hilltop curvature — each computed over the valid (masked)
    core nodes. Landscape width Ly and hypsometric integral are also included.

    Feature names and symbols:

    Elevation (Z): Z_mean, Z_cv, Z_med, Z_max, Z_skew, Z_kurt
        Coefficient of variation (cv = std/mean) is used instead of std
        for elevation. It is more indicative of terrain roughness, as it
        removes the effect of vertical scale.

    Gradient (grd): grd_mean, grd_std, grd_med, grd_max, grd_skew, grd_kurt
        Gradient magnitude computed from finite differences on a 5×5
        median-filtered elevation grid.

    Curvature (crv): crv_mean, crv_std, crv_min, crv_med, crv_max,
                     crv_skew, crv_kurt
        Negative Laplacian of the smoothed elevation grid (divided by dx²).
        Convention: positive = convex (ridges), negative = concave (channels).

    Hilltop curvature (htcrv): htcrv_mean, htcrv_std, htcrv_min, htcrv_med,
                                htcrv_max, htcrv_skew, htcrv_kurt
        Subset of curvature for cells with: drainage area = 1 cell (no
        contributing cells), positive curvature, and gradient < 20°.
        After Hurst et al. (2012).

    Hypsometric integral (hyp_int): area under the normalized elevation-area
        curve (Strahler, 1952).

    Note: Landscape width Ly is stored in le_params (Stage 1) and flows
    into the feature row via dict merging in Stage 2. It is not computed
    here to avoid duplication.

    Parameters
    ----------
    mg : RasterModelGrid
        Grid with 'topographic__elevation' and 'drainage_area' fields.
    mask : np.ndarray of bool, shape (nY, nX)
        Valid node mask from extract_channels_from_grid().

    Returns
    -------
    features : dict
        Dictionary of 28 raster feature values keyed by paper symbol names.
    """
    features = {}

    # --- Compute spatial fields ---
    z   = mg.at_node['topographic__elevation'].copy().reshape(mg.shape)
    da  = (mg.at_node['drainage_area'] / mg.dx ** 2).reshape(mg.shape)

    # Smooth elevation before derivative computation (5×5 median filter)
    zs  = ndimage.median_filter(z, size=MEDIAN_FILTER_SIZE)

    # Gradient: magnitude of finite-difference first derivatives
    dz_dy, dz_dx = np.gradient(zs)
    grd = np.sqrt((dz_dx / mg.dx) ** 2 + (dz_dy / mg.dx) ** 2)

    # Curvature: negative Laplacian (convention: +ve = convex)
    crv = -ndimage.laplace(zs) / mg.dx ** 2

    # Hilltop curvature: convex cells, low gradient, no contributing area
    # (Hurst et al., 2012)
    htcrv = np.where(da  == 1,   crv,  np.nan)   # no contributing cells
    htcrv = np.where(crv >  0,   htcrv, np.nan)  # convex surfaces only
    htcrv = np.where(
        np.degrees(np.arctan(grd)) < HTCURV_MAX_GRAD, htcrv, np.nan
    )  # gentle gradient (<20°)

    # Apply mask (set boundary/excluded cells to NaN)
    z    = np.where(mask, z,    np.nan)
    grd  = np.where(mask, grd,  np.nan)
    crv  = np.where(mask, crv,  np.nan)
    htcrv = np.where(mask, htcrv, np.nan)

    # --- Compute statistics for each field ---
    # Elevation: cv instead of std
    features['Z_mean'] = np.nanmean(z)
    features['Z_cv']   = np.nanstd(z) / np.nanmean(z)   # coefficient of variation
    features['Z_med']  = np.nanmedian(z)
    features['Z_max']  = np.nanmax(z)
    features['Z_skew'] = float(st.skew(z, axis=None, nan_policy='omit'))
    features['Z_kurt'] = float(st.kurtosis(z, axis=None, nan_policy='omit'))

    # Gradient
    features['grd_mean'] = np.nanmean(grd)
    features['grd_std']  = np.nanstd(grd)
    features['grd_med']  = np.nanmedian(grd)
    features['grd_max']  = np.nanmax(grd)
    features['grd_skew'] = float(st.skew(grd, axis=None, nan_policy='omit'))
    features['grd_kurt'] = float(st.kurtosis(grd, axis=None, nan_policy='omit'))

    # Curvature (includes min)
    features['crv_mean'] = np.nanmean(crv)
    features['crv_std']  = np.nanstd(crv)
    features['crv_min']  = np.nanmin(crv)
    features['crv_med']  = np.nanmedian(crv)
    features['crv_max']  = np.nanmax(crv)
    features['crv_skew'] = float(st.skew(crv, axis=None, nan_policy='omit'))
    features['crv_kurt'] = float(st.kurtosis(crv, axis=None, nan_policy='omit'))

    # Hilltop curvature (includes min)
    features['htcrv_mean'] = np.nanmean(htcrv)
    features['htcrv_std']  = np.nanstd(htcrv)
    features['htcrv_min']  = np.nanmin(htcrv)
    features['htcrv_med']  = np.nanmedian(htcrv)
    features['htcrv_max']  = np.nanmax(htcrv)
    features['htcrv_skew'] = float(st.skew(htcrv, axis=None, nan_policy='omit'))
    features['htcrv_kurt'] = float(st.kurtosis(htcrv, axis=None, nan_policy='omit'))

    # Hypsometric integral (Strahler, 1952)
    features['hyp_int'] = _compute_hypsometric_integral(mg, mask)

    return features


def _compute_hypsometric_integral(mg, mask):
    """
    Compute the hypsometric integral from the normalized elevation-area curve.

    The hypsometric integral is the area under the curve of normalized
    cumulative area (x-axis) vs normalized elevation (y-axis), where both
    are scaled to [0, 1] by their respective ranges (Strahler, 1952).

    Parameters
    ----------
    mg : RasterModelGrid
    mask : np.ndarray of bool

    Returns
    -------
    float
        Hypsometric integral in [0, 1].
    """
    elevs = mg.at_node['topographic__elevation'][mask.flatten()]
    e_min, e_max = np.min(elevs), np.max(elevs)
    normed_elev = np.sort((elevs - e_min) / (e_max - e_min))[::-1]
    return float(np.sum(normed_elev * (1.0 / len(elevs))))


# =============================================================================
# STAGE 2: NETWORK FEATURE EXTRACTION
# =============================================================================

def compute_network_features(G, mg):
    """
    Compute 11 network-based topographic features from a drainage graph.

    Catchment-level metrics are aggregated to landscape level using
    catchment-weighted means, where the weight for each catchment is its
    number of source, junction, and outlet nodes -- the nodes retained when
    through nodes are removed by the simplification.

    Landscape-level features:
        n_nodes   Total number of source, junction, and outlet nodes
        Rb        Bifurcation ratio, from a least-squares fit of
                  ln(N_o) on order o over all orders present
        Rl        Length ratio, from a least-squares fit of
                  ln(L_mean_o) on order o over all orders present
        Rb0       Bifurcation ratio between the two lowest orders,
                  N_0 / N_1, taken directly rather than by fitting
        Rl0       Length ratio between the two lowest orders,
                  L_mean_1 / L_mean_0, taken directly rather than by fitting

    Catchment-weighted mean features (zero-order edges):
        n0        Number of zero-order edges per catchment
        L0        Total length of zero-order edges per catchment (m)
        l0_mean   Mean length of zero-order edges (m)
        rlf0_mean Mean relief of zero-order edges (m)
        grd0_mean Mean gradient of zero-order edges (m/m)
        path_max  Maximum path length from any node to catchment outlet (m)

    Parameters
    ----------
    G : nx.DiGraph
        Drainage network graph from extract_channels_from_grid().
    mg : RasterModelGrid
        Grid with 'drainage_area' field.

    Returns
    -------
    features : dict
        Dictionary of 11 network feature values, or empty dict if network
        has no edges or components.
    """
    features = {}

    if not G or not G.edges():
        return features

    components = list(nx.weakly_connected_components(G))
    if not components:
        return features

    # --- Landscape-level features ---
    features['n_nodes'] = len(G.nodes)

    Rb, Rl, Rb0, Rl0 = _compute_bifurcation_length_ratios(G)
    features['Rb']  = Rb
    features['Rl']  = Rl
    features['Rb0'] = Rb0
    features['Rl0'] = Rl0

    # --- Catchment-level features (weighted aggregation) ---
    catchment_props = {}
    for component_nodes in components:
        sG = G.subgraph(component_nodes)
        outlet = [n for n in sG.nodes() if sG.out_degree(n) == 0][0]

        n_zero = len([n for n in sG.nodes() if sG.in_degree(n) == 0])
        zero_edges = [e for e in sG.edges() if sG.edges[e]['str_order'] == 0]

        catchment_props[outlet] = {
            'num_nodes':    len(sG.nodes),
            'n0':           n_zero,
            'L0':           sum(sG.edges[e]['length'] for e in zero_edges),
            'l0_mean':      (sum(sG.edges[e]['length'] for e in zero_edges)
                             / n_zero if n_zero > 0 else np.nan),
            'rlf0_mean':    (np.mean([sG.edges[e]['relief'] for e in zero_edges])
                             if zero_edges else np.nan),
            'grd0_mean':    (np.mean([sG.edges[e]['relief'] / sG.edges[e]['length']
                                      for e in zero_edges if sG.edges[e]['length'] > 0])
                             if zero_edges else np.nan),
            'path_max':     max(
                nx.shortest_path_length(sG, target=outlet, weight='length').values()
            ),
        }

    # Catchment-weighted means (weight = number of nodes per catchment)
    weighted_props = ['n0', 'L0', 'l0_mean', 'rlf0_mean', 'grd0_mean', 'path_max']
    total_weight = sum(p['num_nodes'] for p in catchment_props.values())

    for prop in weighted_props:
        features[prop] = sum(
            p[prop] * p['num_nodes']
            for p in catchment_props.values()
            if not np.isnan(p[prop])
        ) / total_weight

    return features


def _compute_bifurcation_length_ratios(G):
    """
    Compute bifurcation and length ratios using linear regression.

    For every adjacent pair of edge orders present, a bifurcation ratio and
    a length ratio are defined, so a landscape has several of each rather
    than a single value. Reducing them to one value per landscape requires
    an assumption about how the ratios behave across orders; Horton's laws
    of stream numbers and stream lengths supply one, that each is constant:

        N_o / N_(o+1) = Rb,    L_mean_(o+1) / L_mean_o = Rl

    Those laws are stated for streams delineated by a drainage area
    threshold, whereas the same form is applied here to the edges of the
    flow path network under the modified ordering, so the ratios are
    analogous to the stream-based ones rather than identical to them.

    Constancy across all orders makes each quantity log-linear in order o:

        ln(N_o)      = a - o * ln(Rb)
        ln(L_mean_o) = b + o * ln(Rl)

    with intercepts a and b, each fitted together with its slope over all
    orders present. Rb0 and Rl0 are instead taken directly between the two
    lowest orders, which is what the fit reduces to when the order range is
    restricted to two points.

    Parameters
    ----------
    G : nx.DiGraph
        Edges must have 'str_order' and 'length' attributes.
        Each edge is one flow path segment, between source, junction, or
        outlet nodes.

    Returns
    -------
    Rb, Rl, Rb0, Rl0 : float
    """
    # 1. Aggregate data by order
    order_data = {}
    for _, _, d in G.edges(data=True):
        o = d['str_order']
        if o not in order_data:
            order_data[o] = []
        order_data[o].append(d['length'])

    orders = sorted(order_data.keys())
    
    # Need at least two orders to compute any ratio
    if len(orders) < 2:
        return np.nan, np.nan, np.nan, np.nan

    # 2. Calculate N (counts) and Mean Length per order
    N = np.array([len(order_data[o]) for o in orders])
    L_mean = np.array([np.mean(order_data[o]) for o in orders])
    omega = np.array(orders)

    # 3. Regression for Bifurcation Ratio (Rb)
    # Equation: ln(N) = Intercept - omega * ln(Rb)
    # Slope = -ln(Rb)  =>  Rb = exp(-slope)
    slope_n, _, _, _, _ = st.linregress(omega, np.log(N))
    Rb = np.exp(-slope_n)

    # 4. Regression for Length Ratio (Rl)
    # Equation: ln(L_mean) = Intercept + omega * ln(Rl)
    # Slope = ln(Rl)  =>  Rl = exp(slope)
    slope_l, _, _, _, _ = st.linregress(omega, np.log(L_mean))
    Rl = np.exp(slope_l)

    # 5. Local Ratios (Diagnostic for Kh/Ks)
    # These are strictly between the first two available orders (usually 0 and 1)
    # Rb0 = N[0]/N[1], Rl0 = L_mean[1]/L_mean[0]
    Rb0 = N[0] / N[1]
    Rl0 = L_mean[1] / L_mean[0]

    return float(Rb), float(Rl), float(Rb0), float(Rl0)


# =============================================================================
# LEGACY COMPATIBILITY
# =============================================================================

# Mapping from legacy le_params key names to refactored names.
# Legacy rasnet files (generated before refactoring) used different column
# names for LE parameters and identifiers.
_LEGACY_LE_PARAM_RENAMES = {
    'tmux-sess': 'job_id',
    'df-ind':    'landscape_idx',
    'ts-ind':    'ts_index',
    'ly':        'Ly',
}


def _convert_legacy_rasnet_params(le_params: dict) -> dict:
    """Rename legacy le_params keys to refactored conventions.

    Legacy rasnet files (generated before pipeline refactoring) stored
    LE parameters and identifiers under different key names. This function
    detects and renames any legacy keys so that Stage 2 feature extraction
    produces consistent column names regardless of whether the rasnet file
    was generated by the legacy or refactored code.

    Legacy → Refactored mapping:
        'tmux-sess' → 'job_id'
        'df-ind'    → 'landscape_idx'
        'ts-ind'    → 'ts_index'
        'ly'        → 'Ly'

    Parameters
    ----------
    le_params : dict
        As loaded from a rasnet pickle file.

    Returns
    -------
    dict
        le_params with any legacy keys renamed to refactored conventions.
    """
    for old, new in _LEGACY_LE_PARAM_RENAMES.items():
        if old in le_params:
            le_params[new] = le_params.pop(old)
    return le_params


# =============================================================================
# STAGE 1 MAIN: EXTRACT AND SAVE RASNET FILES
# =============================================================================

def run_stage1_rasnet(data_dir, output_dir, job_id,
                      elev_err=ELEV_ERR, ts_index=TS_INDEX,
                      transient_map=None):
    """
    Stage 1: Load elevation grids, run flow routing, build drainage networks,
    and save intermediate rasnet pickle files.

    For each landscape in the job's parameter file, this function:
      1. Locates the elevation grid (.npy) at the appropriate ts_index
      2. Loads it into a Landlab grid with measurement noise added
      3. Runs D8 flow routing and extracts the drainage network
      4. Saves [le_params, mg, mask, chNet, wsOutlets, wsOutletsDA] to .pkl

    Parameters
    ----------
    data_dir : Path
        Directory containing elevts-*.npy and params-*.pkl files.
    output_dir : Path
        Directory for rasnet output files.
    job_id : int
        Job identifier for filtering input files.
    elev_err : float
        Elevation noise magnitude (m). Default: ELEV_ERR (10 m).
    ts_index : int
        Time step index of elevation snapshot used for all landscapes when
        transient_map is None. Default: TS_INDEX (99).
    transient_map : pd.DataFrame or None
        Transient snapshot lookup table from 01b_select_transient_snapshots.py,
        pre-filtered to the current job_id. When provided, each landscape uses
        its own selected_ts_index from the map. When None, ts_index is used
        for all landscapes.
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    param_file = data_dir / f'params-{job_id}.pkl'
    if not param_file.exists():
        raise FileNotFoundError(f"Parameter file not found: {param_file}")

    param_df = pd.read_pickle(param_file)


    # Legacy fix: build tmux-sess lookup for elevts filename construction
    if 'tmux-sess' in param_df.columns and 'df-ind' in param_df.columns:
        tmux_lookup = param_df.set_index('df-ind')['tmux-sess'].to_dict()
    else:
        tmux_lookup = None


    # Build per-landscape ts_index lookup
    if transient_map is not None:
        ts_lookup = transient_map.set_index('landscape_idx')['selected_ts_index'].to_dict()
        mode_label = 'transient'
    else:
        ts_lookup = None
        mode_label = f'ts_index={ts_index}'

    print(f"Stage 1 | Job {job_id} | {len(param_df)} landscapes | "
          f"elev_err={elev_err}m | {mode_label}")

    t_start = time.time()

    for landscape_idx in param_df.index:
        # Resolve ts_index for this landscape
        landscape_ts = ts_lookup[landscape_idx] if ts_lookup is not None else ts_index

	#legacy fix:
        if tmux_lookup is not None:
            tmux_sess = tmux_lookup[landscape_idx]
            npy_file = data_dir / f'elevts-{tmux_sess}-{landscape_idx}-{landscape_ts}.npy'
        else:
            npy_file = data_dir / f'elevts-{job_id}-{landscape_idx}-{landscape_ts}.npy'


        if not npy_file.exists():
            print(f"  [{landscape_idx}] NOT FOUND: {npy_file.name}")
            continue

        # Elevation seed: see make_elev_seed() and DATA_PROVENANCE.md
        elev_seed = make_elev_seed(job_id, landscape_idx, landscape_ts)

        t0 = time.time()
        print(f"  [{landscape_idx:>3d}] {npy_file.name} ...", end='', flush=True)

        mg = load_elev_grid(npy_file, dx=DX,
                            elev_err=elev_err, elev_seed=elev_seed,
                            add_noise=True)

        mg, mask, chNet, wsOutlets, wsOutletsDA = extract_channels_from_grid(mg)

        le_params = {
            'u':             param_df.loc[landscape_idx, 'u'],
            'kh':            param_df.loc[landscape_idx, 'kh'],
            'ks':            param_df.loc[landscape_idx, 'ks'],
            'elev_err':      elev_err,
            'job_id':        job_id,
            'landscape_idx': landscape_idx,
            'ts_index':      landscape_ts,
        }

        out_file = output_dir / f'rasnet-n{int(elev_err)}-{job_id}-{landscape_idx}-{landscape_ts}.pkl'
        with open(out_file, 'wb') as f:
            pickle.dump([le_params, mg, mask, chNet, wsOutlets, wsOutletsDA], f)

        print(f" {(time.time()-t0)/60:.1f} min")

    print(f"Stage 1 complete | Total: {(time.time()-t_start)/3600:.2f} hrs")


# =============================================================================
# STAGE 2 MAIN: COMPUTE AND SAVE FEATURE DATAFRAMES
# =============================================================================

def run_stage2_features(data_dir, output_dir, job_id, git_hash='latest',
                        transient_map=None, ts_index=TS_INDEX,elev_err=ELEV_ERR):
    """
    Stage 2: Load rasnet files and compute the full 39-feature vector for
    each landscape. Save label-feature DataFrames as .pkl files.

    For each rasnet file, this function:
      1. Loads [le_params, mg, mask, chNet, wsOutlets, wsOutletsDA]
      2. Computes 28 raster features via compute_raster_features()
      3. Computes 11 network features via compute_network_features()
      4. Combines LE parameter labels + features into a single row

    Rasnet filenames are constructed deterministically from (job_id,
    landscape_idx, ts_index) rather than resolved by glob, preventing
    accidental mixing of transient and steady-state files.

    The output DataFrame has one row per landscape with columns for:
      - LE parameter labels: u, kh, ks, ly, job_id, landscape_idx, ts_index
      - Derived labels: u_ks = u/ks, kh_ks = kh/ks  (raw ratios; log-transformed at training time)
      - 39 topographic features

    Parameters
    ----------
    data_dir : Path
        Directory containing rasnet-*.pkl files.
    output_dir : Path
        Directory for output feature DataFrame.
    job_id : int or str
        Job identifier, or 'all' to process all jobs in transient_map.
    git_hash : str
        Git hash string embedded in output filename.
    transient_map : pd.DataFrame or None
        Transient snapshot lookup table from 01b_select_transient_snapshots.py.
        When provided, rasnet filenames are constructed using selected_ts_index
        per landscape. When None, ts_index is used for all landscapes.
    ts_index : int
        Time step index used for all landscapes when transient_map is None.
        Default: TS_INDEX (99).
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build (job_id, landscape_idx, ts_index) triplets for rasnet filename construction
    if transient_map is not None:
        if str(job_id) == 'all':
            triplets = [
                (int(row['job_id']), int(row['landscape_idx']), int(row['selected_ts_index']))
                for _, row in transient_map.iterrows()
            ]
        else:
            job_map = transient_map[transient_map['job_id'] == job_id]
            triplets = [
                (job_id, int(row['landscape_idx']), int(row['selected_ts_index']))
                for _, row in job_map.iterrows()
            ]
    else:
        # Steady-state
        if str(job_id) == 'all':
            # Parse triplets from rasnet filenames — params files are not in
            # data_dir (rasnet dir), so filename parsing is the only reliable
            # approach here.
            # Filename convention: rasnet-n{elev_err}-{job_id}-{landscape_idx}-{ts_index}.pkl
            rasnet_files = sorted(data_dir.glob(f'rasnet-n{int(elev_err)}-*.pkl'))
            if not rasnet_files:
                raise FileNotFoundError(
                    f"No rasnet-n{int(elev_err)}-*.pkl files found in {data_dir}"
                )
            triplets = []
            for rf in rasnet_files:
                parts = rf.stem.split('-')
                # parts: ['rasnet', 'n{elev_err}', job_id, landscape_idx, ts_index]
                try:
                    triplets.append((int(parts[2]), int(parts[3]), int(parts[4])))
                except (IndexError, ValueError):
                    print(f"  Warning: could not parse triplet from {rf.name}, skipping.")
        else:
            param_file = data_dir / f'params-{job_id}.pkl'
            if not param_file.exists():
                raise FileNotFoundError(f"Parameter file not found: {param_file}")
            df_p = pd.read_pickle(param_file)
            triplets = [(job_id, int(idx), ts_index) for idx in df_p['landscape_idx']]

    # Determine output filename
    if str(job_id) == 'all':
        out_file = output_dir / f'features-all-{git_hash}.pkl'
    else:
        out_file = output_dir / f'features-{job_id}-{git_hash}.pkl'

    if not triplets:
        raise ValueError(f"No landscapes found for job_id={job_id}")

    print(f"Stage 2 | {len(triplets)} landscapes | elev_err={elev_err}m | output: {out_file.name}")						

    all_rows = []
    t_start  = time.time()

    for i, (jid, landscape_idx, lts_index) in enumerate(triplets):
        rasnet_file = data_dir / f'rasnet-n{int(elev_err)}-{jid}-{landscape_idx}-{lts_index}.pkl'

        if not rasnet_file.exists():
            print(f"  [{i+1}/{len(triplets)}] NOT FOUND: {rasnet_file.name}")
            continue

        print(f"  [{i+1}/{len(triplets)}] {rasnet_file.name} ...",
              end='', flush=True)
        t0 = time.time()

        with open(rasnet_file, 'rb') as f:
            le_params, mg, mask, chNet, wsOutlets, wsOutletsDA = pickle.load(f)

        le_params = _convert_legacy_rasnet_params(le_params)

        # Compute features
        raster_features  = compute_raster_features(mg, mask)
        network_features = compute_network_features(chNet, mg)

        # Add derived label columns (raw ratios; log10-transformed at training time in 03_train_models.py)
        le_params['u_ks']  = le_params['u']  / le_params['ks']
        le_params['kh_ks'] = le_params['kh'] / le_params['ks']

        row = {**le_params, **raster_features, **network_features}
        all_rows.append(row)

        print(f" {(time.time()-t0):.1f} s")

    df = pd.DataFrame(all_rows)
    with open(out_file, 'wb') as f:
        pickle.dump(df, f)

    print(f"Stage 2 complete | {len(df)} rows | {len(df.columns)} columns | "
          f"saved: {out_file} | "
          f"Total: {(time.time()-t_start)/60:.1f} min")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Extract topographic features from synthetic landscape elevation "
            "grids for the LE-ML pipeline. "
            "See DATA_PROVENANCE.md for full documentation of file naming "
            "and seed conventions."
        )
    )
    parser.add_argument(
        '--stage', type=str, required=True,
        choices=['rasnet', 'features', 'all'],
        help=(
            "Pipeline stage to run. 'rasnet': load elevation grids, run flow "
            "routing, save intermediate rasnet files. 'features': load rasnet "
            "files, compute 39-feature vectors, save feature DataFrames. "
            "'all': run both stages sequentially."
        )
    )
    parser.add_argument(
        '--data-dir', type=str, required=True,
        help="Input data directory (elevation .npy files for 'rasnet' stage; "
             "rasnet .pkl files for 'features' stage)."
    )
    parser.add_argument(
        '--job-id', type=str, required=True,
        help="Job identifier for filtering input files (integer), or 'all' "
             "to process all available files."
    )
    parser.add_argument(
        '--output-dir', type=str, default='.',
        help="Output directory for feature pkl files (default: current)."
    )
    parser.add_argument(
        '--rasnet-dir', type=str, default=None,
        help=(
            "Directory for rasnet intermediate files. Used as output for "
            "'rasnet' stage and input for 'features' stage. "
            "Defaults to --output-dir if not specified."
        )
    )
    parser.add_argument(
        '--elev-err', type=float, default=ELEV_ERR,
        help=f"Elevation noise magnitude in meters (default: {ELEV_ERR} m)."
    )
    parser.add_argument(
        '--ts-index', type=int, default=TS_INDEX,
        help=f"Time step index of elevation snapshot (default: {TS_INDEX}). "
             f"Ignored when --transient-map is provided."
    )
    parser.add_argument(
        '--transient-map', type=str, default=None,
        help="Path to transient_map.csv from 01b_select_transient_snapshots.py. "
             "When provided, each landscape uses its own selected_ts_index. "
             "When absent, --ts-index is used for all landscapes."
    )

    args = parser.parse_args()

    git_hash = _git_hash()
    job_id = args.job_id if args.job_id == 'all' else int(args.job_id)
    rasnet_dir = args.rasnet_dir if args.rasnet_dir else (
        args.output_dir if args.stage == 'all' else args.data_dir
    )

    # Load transient map if provided
    if args.transient_map is not None:
        transient_map = pd.read_csv(args.transient_map)
        if job_id != 'all':
            transient_map = transient_map[transient_map['job_id'] == job_id].reset_index(drop=True)
        if transient_map.empty:
            raise ValueError(
                f"No entries found for job_id={job_id} in {args.transient_map}"
            )
    else:
        transient_map = None

    if args.stage in ('rasnet', 'all'):
        if job_id == 'all':
            if transient_map is not None:
                job_ids = sorted(transient_map['job_id'].unique())
            else:
                # Get job_ids from params filenames in data_dir
                job_ids = sorted([
                    int(p.stem.split('-')[1])
                    for p in Path(args.data_dir).glob('params-*.pkl')
                ])
            print(f"Processing {len(job_ids)} jobs: {job_ids[:5]}...")
            for jid in job_ids:
                jid_map = transient_map[transient_map['job_id'] == jid].reset_index(drop=True) if transient_map is not None else None
                run_stage1_rasnet(
                    data_dir=args.data_dir,
                    output_dir=rasnet_dir,
                    job_id=int(jid),
                    elev_err=args.elev_err,
                    ts_index=args.ts_index,
                    transient_map=jid_map,
                )
        else:
            run_stage1_rasnet(
                data_dir=args.data_dir,
                output_dir=rasnet_dir,
                job_id=job_id,
                elev_err=args.elev_err,
                ts_index=args.ts_index,
                transient_map=transient_map,
            )

    if args.stage in ('features', 'all'):
        run_stage2_features(
            data_dir=rasnet_dir,
            output_dir=args.output_dir,
            job_id=job_id,
            git_hash=git_hash,
            transient_map=transient_map,
            ts_index=args.ts_index,
            elev_err=args.elev_err,
        )
