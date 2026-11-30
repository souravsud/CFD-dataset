"""
Batch Post-Processor: OpenFOAM terrain cases → NPZ dataset
=============================================================
Outputs per case:
    maps.npz    — dem, roughness, h_agl, metadata (JSON string)
    fields.npz  — Ux, Uy, Uz, k

Features:
  - Resume: skips cases where fields.npz already exists
  - Skips running cases (only time=0 directory present)
  - Convergence checking from log.simpleFoam
  - Mesh quality metrics from log.checkMesh
  - Metadata consolidation from pipeline_metadata.json
  - Diagnostic thumbnails (DEM + roughness + wind speed)
  - case_index.csv and dataset_summary.json

Usage:
    python batch_process_npz.py /path/to/openFoamCases/ --output ./dataset/
    python batch_process_npz.py /path/to/openFoamCases/ --output ./dataset/ --dry-run
    python batch_process_npz.py /path/to/openFoamCases/ --output ./dataset/ --fixed-nk 32

Requirements:
    pip install numpy scipy matplotlib
"""

import os
import re
import json
import time
import csv
import traceback
import logging
from datetime import datetime

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# =============================================================================
# LOGGING
# =============================================================================

def setup_logging(output_dir):
    log_path = os.path.join(output_dir, 'batch_processing.log')
    logger = logging.getLogger('batch')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode='a')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)

    return logger


# =============================================================================
# LOG PARSERS
# =============================================================================

def parse_log_simpleFoam(case_path):
    log_file = os.path.join(case_path, 'log.simpleFoam')
    result = {
        'iterations': -1,
        'converged': False,
        'residuals': {},
        'solver_time_s': -1,
    }
    if not os.path.exists(log_file):
        return result
    try:
        with open(log_file, 'r') as f:
            content = f.read()
        pattern = re.compile(
            r'Solving for (\w+), Initial residual = [\d.e+-]+, '
            r'Final residual = ([\d.e+-]+), No Iterations (\d+)')
        last_residuals = {}
        for m in pattern.finditer(content):
            last_residuals[m.group(1)] = float(m.group(2))
        result['residuals'] = last_residuals
        time_matches = list(re.finditer(r'^Time = (\d+)', content, re.MULTILINE))
        if time_matches:
            result['iterations'] = int(time_matches[-1].group(1))
        if 'solution converged' in content.lower():
            result['converged'] = True
        elif last_residuals:
            result['converged'] = max(last_residuals.values()) < 1e-3
        m = re.search(r'ExecutionTime\s*=\s*([\d.]+)\s*s', content)
        if m:
            result['solver_time_s'] = float(m.group(1))
    except Exception as e:
        result['parse_error'] = str(e)
    return result


def parse_log_checkMesh(case_path):
    log_file = os.path.join(case_path, 'log.checkMesh')
    result = {}
    if not os.path.exists(log_file):
        return result
    try:
        with open(log_file, 'r') as f:
            content = f.read()
        m = re.search(r'Build\s*:\s*(.+)', content)
        if m:
            result['openfoam_build'] = m.group(1).strip()
        for key, pat in [
            ('n_points', r'points:\s+(\d+)'),
            ('n_faces', r'faces:\s+(\d+)'),
            ('n_internal_faces', r'internal faces:\s+(\d+)'),
            ('n_cells', r'cells:\s+(\d+)'),
        ]:
            m = re.search(pat, content)
            if m:
                result[key] = int(m.group(1))
        m = re.search(
            r'Mesh non-orthogonality Max:\s*([\d.]+)\s+average:\s*([\d.]+)', content)
        if m:
            result['max_non_orthogonality'] = float(m.group(1))
            result['avg_non_orthogonality'] = float(m.group(2))
        m = re.search(r'Max skewness\s*=\s*([\d.]+)', content)
        if m:
            result['max_skewness'] = float(m.group(1))
        m = re.search(r'Max aspect ratio\s*=\s*([\d.]+)', content)
        if m:
            result['max_aspect_ratio'] = float(m.group(1))
        m = re.search(
            r'Min volume\s*=\s*([\d.e+-]+)\.\s*Max volume\s*=\s*([\d.e+-]+)\.\s*'
            r'Total volume\s*=\s*([\d.e+-]+)\.', content)
        if m:
            result['min_volume'] = float(m.group(1))
            result['max_volume'] = float(m.group(2))
            result['total_volume'] = float(m.group(3))
        result['mesh_ok'] = 'Mesh OK' in content
    except Exception as e:
        result['parse_error'] = str(e)
    return result


# =============================================================================
# FIELD PARSERS
# =============================================================================

def parse_scalar_field(filepath):
    with open(filepath, 'r') as f:
        content = f.read()
    match = re.search(
        r'internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\n\(', content)
    if not match:
        raise ValueError(f"Cannot find scalar internalField in {filepath}")
    n = int(match.group(1))
    start = match.end()
    end = content.index('\n)', start)
    vals = np.fromstring(content[start:end], dtype=np.float64, sep='\n')
    del content
    if len(vals) != n:
        raise ValueError(f"Expected {n}, got {len(vals)} in {filepath}")
    return vals


def parse_vector_field(filepath):
    with open(filepath, 'r') as f:
        content = f.read()
    match = re.search(
        r'internalField\s+nonuniform\s+List<vector>\s*\n(\d+)\s*\n\(', content)
    if not match:
        raise ValueError(f"Cannot find vector internalField in {filepath}")
    n = int(match.group(1))
    start = match.end()
    end = content.index('\n)', start)
    data = content[start:end].replace('(', ' ').replace(')', ' ')
    vals = np.fromstring(data, dtype=np.float64, sep=' ').reshape(n, 3)
    del content, data
    return vals


# =============================================================================
# GRID RECONSTRUCTION
# =============================================================================

def reconstruct_two_layer_grid(cell_centres, nz_total=76):
    n_cells = len(cell_centres)
    nz_upper = nz_total - 1
    if n_cells % nz_total != 0:
        raise ValueError(f"Cell count {n_cells} not divisible by nz={nz_total}")
    n_columns = n_cells // nz_total
    side = int(np.round(np.sqrt(n_columns)))
    if side * side == n_columns:
        ni, nj = side, side
    else:
        found = False
        for delta in range(100):
            for s in [side + delta, side - delta]:
                if s > 0 and n_columns % s == 0:
                    ni, nj = s, n_columns // s
                    found = True
                    break
            if found:
                break
        if not found:
            raise ValueError(f"Cannot factorize {n_columns} columns")
    full = np.empty((n_columns, nz_total, 3), dtype=np.float64)
    full[:, 0, :] = cell_centres[:n_columns]
    full[:, 1:, :] = cell_centres[n_columns:].reshape(n_columns, nz_upper, 3)
    n_check = min(20, n_columns)
    mono_ok = sum(
        1 for col in range(n_check) if np.all(np.diff(full[col, :, 2]) > 0))
    if mono_ok < n_check * 0.9:
        raise ValueError(f"Z monotonicity failed: {mono_ok}/{n_check}")
    grid = full.reshape(nj, ni, nz_total, 3).transpose(1, 0, 2, 3)
    del full
    return ni, nj, nz_total, grid


def reorder_scalar(field, n_columns, nz_total):
    result = np.empty((n_columns, nz_total), dtype=field.dtype)
    result[:, 0] = field[:n_columns]
    result[:, 1:] = field[n_columns:].reshape(n_columns, nz_total - 1)
    return result


def reorder_vector(field, n_columns, nz_total):
    result = np.empty((n_columns, nz_total, 3), dtype=field.dtype)
    result[:, 0, :] = field[:n_columns]
    result[:, 1:, :] = field[n_columns:].reshape(n_columns, nz_total - 1, 3)
    return result


# =============================================================================
# CROP
# =============================================================================

def compute_crop_indices(ni, nj, nk, z_col, aoi_cell_frac=0.0835, z_max_m=500.0,
                         fixed_nk=None):
    margin = int(np.round(aoi_cell_frac * ni))
    i_start, i_end = margin, ni - margin
    j_start, j_end = margin, nj - margin
    if fixed_nk is not None:
        k_end = min(fixed_nk, nk)
    else:
        z_agl = z_col - z_col[0]
        k_end = min(np.searchsorted(z_agl, z_max_m) + 1, nk)
    return i_start, i_end, j_start, j_end, k_end


# =============================================================================
# SURFACE MAPS
# =============================================================================

def load_surface_maps(case_path, i_start, i_end, j_start, j_end):
    """
    Load DEM and roughness from maps/ NPZ files using cell-centre arrays.
    
    The mesh generator saves _cc arrays at shape (ny-1, nx-1) = (360, 360)
    which are exact cell-centre values. We crop directly by index.
    
    Falls back to vertex arrays + averaging if _cc arrays don't exist.
    Falls back to None if no NPZ files exist.
    
    Returns: (dem, roughness, x_cc_crop, y_cc_crop)
        dem, roughness: (ni_crop, nj_crop) float32 arrays or None
        x_cc_crop, y_cc_crop: (ni_crop, nj_crop) coordinate arrays or None
    """
    maps_dir = os.path.join(case_path, 'maps')
    dem = None
    roughness = None
    x_cc_crop = None
    y_cc_crop = None

    terrain_npz = os.path.join(maps_dir, 'terrain_map.npz')
    roughness_npz = os.path.join(maps_dir, 'roughness_map.npz')

    if os.path.exists(terrain_npz):
        d = np.load(terrain_npz)
        if 'elevation_cc' in d:
            # New format: cell-centre arrays, shape (ny-1, nx-1) = (j, i) order.
            # Transpose to (i, j) to match the CFD grid axis convention.
            dem_full = d['elevation_cc']
            x_full = d['x_cc']
            y_full = d['y_cc']
            dem = dem_full[j_start:j_end, i_start:i_end].T.astype(np.float32)
            x_cc_crop = x_full[j_start:j_end, i_start:i_end].T
            y_cc_crop = y_full[j_start:j_end, i_start:i_end].T
        else:
            # Old format: vertex arrays, same (j, i) order — transpose after averaging.
            Z = d['elevation']
            X = d['x']
            Y = d['y']
            Z_cc = 0.25 * (Z[:-1, :-1] + Z[:-1, 1:] + Z[1:, :-1] + Z[1:, 1:])
            X_cc = 0.25 * (X[:-1, :-1] + X[:-1, 1:] + X[1:, :-1] + X[1:, 1:])
            Y_cc = 0.25 * (Y[:-1, :-1] + Y[:-1, 1:] + Y[1:, :-1] + Y[1:, 1:])
            dem = Z_cc[j_start:j_end, i_start:i_end].T.astype(np.float32)
            x_cc_crop = X_cc[j_start:j_end, i_start:i_end].T
            y_cc_crop = Y_cc[j_start:j_end, i_start:i_end].T
        # Handle NaNs in cropped region
        if np.isnan(dem).any():
            from scipy.interpolate import griddata
            valid = ~np.isnan(dem)
            if valid.any():
                pts = np.column_stack([
                    x_cc_crop[valid].ravel(), y_cc_crop[valid].ravel()])
                vals = dem[valid].ravel()
                query = np.column_stack([
                    x_cc_crop[~valid].ravel(), y_cc_crop[~valid].ravel()])
                dem[~valid] = griddata(pts, vals, query, method='nearest').ravel()
        del d

    if os.path.exists(roughness_npz):
        d = np.load(roughness_npz)
        if 'z0_cc' in d:
            z0_full = d['z0_cc']
            roughness = z0_full[j_start:j_end, i_start:i_end].T.astype(np.float32)
        else:
            Z0 = d['z0']
            Z0_cc = 0.25 * (Z0[:-1, :-1] + Z0[:-1, 1:] + Z0[1:, :-1] + Z0[1:, 1:])
            roughness = Z0_cc[j_start:j_end, i_start:i_end].T.astype(np.float32)
        # Handle NaNs
        if roughness is not None and np.isnan(roughness).any():
            roughness = np.nan_to_num(roughness, nan=0.03)  # default z0
        del d

    return dem, roughness, x_cc_crop, y_cc_crop


# =============================================================================
# NPZ WRITER
# =============================================================================

def write_npz(case_dir, maps_data, fields_data, metadata):
    """
    Write maps.npz and fields.npz for one case.
    Returns total size in bytes.
    """
    os.makedirs(case_dir, exist_ok=True)

    meta_json = json.dumps(metadata)

    # maps.npz: dem, roughness, h_agl, metadata
    maps_dict = {
        'dem': maps_data['dem'].astype(np.float32),
        'h_agl': maps_data['h_agl'].astype(np.float32),
        'metadata': np.array(meta_json),
    }
    if maps_data.get('roughness') is not None:
        maps_dict['roughness'] = maps_data['roughness'].astype(np.float32)

    np.savez_compressed(os.path.join(case_dir, 'maps.npz'), **maps_dict)

    # fields.npz: Ux, Uy, Uz, k
    fields_dict = {
        'Ux': fields_data['Ux'].astype(np.float32),
        'Uy': fields_data['Uy'].astype(np.float32),
        'Uz': fields_data['Uz'].astype(np.float32),
        'k': fields_data['k'].astype(np.float32),
    }
    np.savez_compressed(os.path.join(case_dir, 'fields.npz'), **fields_dict)

    total_size = (
        os.path.getsize(os.path.join(case_dir, 'maps.npz')) +
        os.path.getsize(os.path.join(case_dir, 'fields.npz'))
    )
    return total_size


# =============================================================================
# METADATA
# =============================================================================

def load_pipeline_metadata(case_path):
    meta = {}
    for search in [case_path, os.path.dirname(os.path.abspath(case_path))]:
        for fname in ['pipeline_metadata.json', 'location.json']:
            fpath = os.path.join(search, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    meta[fname.replace('.json', '')] = json.load(f)
    return meta


def build_metadata(case_name, crop_info, convergence, mesh_quality, raw_meta,
                   coord_info=None):
    i_start, i_end, j_start, j_end, k_end = crop_info['indices']

    metadata = {
        'case_id': case_name,
        'grid_ni': int(i_end - i_start),
        'grid_nj': int(j_end - j_start),
        'grid_nk': int(k_end),
        'grid_ni_full': int(crop_info['ni_full']),
        'grid_nj_full': int(crop_info['nj_full']),
        'grid_nk_full': int(crop_info['nk_full']),
        'crop_i_start': int(i_start),
        'crop_i_end': int(i_end),
        'crop_j_start': int(j_start),
        'crop_j_end': int(j_end),
        'crop_k_end': int(k_end),
        'crop_z_max_m': float(crop_info['z_max_m']),
        'reference_velocity_ms': 10.0,
        'reference_height_m': 100.0,
        'stability': 'neutral',
        'solver': 'simpleFoam',
        'iterations': convergence.get('iterations', -1),
        'converged': convergence.get('converged', False),
        'scaling_note': (
            'Simulations use 10 m/s at 100 m height. '
            'Scale linearly: U_real = U_dataset * (V_ref / 10). '
            'Valid for neutral incompressible RANS.'
        ),
        'coordinate_note': (
            'X/Y not stored. Reconstruct from: '
            'utm_easting/northing (domain centre), utm_epsg, approx_grid_spacing_m, '
            'x_min/x_max/y_min/y_max. '
            'Z = dem + h_agl.'
        ),
    }

    # Per-field residuals
    for field, res in convergence.get('residuals', {}).items():
        metadata[f'residual_{field}'] = float(res)

    # Mesh quality
    for key in ['n_cells', 'max_non_orthogonality', 'avg_non_orthogonality',
                 'max_skewness', 'max_aspect_ratio', 'min_volume', 'max_volume',
                 'total_volume', 'mesh_ok', 'openfoam_build']:
        if key in mesh_quality:
            val = mesh_quality[key]
            if isinstance(val, np.integer):
                val = int(val)
            metadata[f'mesh_{key}'] = val

    # Pipeline metadata
    if 'pipeline_metadata' in raw_meta:
        pm = raw_meta['pipeline_metadata']
        results = pm.get('processing_results', {})
        configs = pm.get('configurations', {})
        cs = results.get('coordinate_system', {})
        metadata['utm_epsg'] = cs.get('crs', 'unknown')
        terrain = configs.get('terrain', {})
        metadata['rotation_deg'] = terrain.get('rotation_deg', -999)
        metadata['easting'] = terrain.get('easting', -999)
        metadata['northing'] = terrain.get('northing', -999)
        elev = results.get('elevation_statistics', {}).get('treated', {})
        metadata['terrain_elev_min'] = elev.get('min', -999)
        metadata['terrain_elev_max'] = elev.get('max', -999)
        metadata['terrain_elev_mean'] = elev.get('mean', -999)
        mesh_cfg = configs.get('mesh', {})
        metadata['domain_height_m'] = mesh_cfg.get('domain_height_m', -999)

    if 'location' in raw_meta:
        metadata['center_lat'] = raw_meta['location'].get('center_lat', -999)
        metadata['center_lon'] = raw_meta['location'].get('center_lon', -999)

    # Coordinate reconstruction info
    if coord_info:
        for key in ['approx_grid_spacing_m', 'x_min', 'x_max', 'y_min', 'y_max']:
            if key in coord_info:
                metadata[key] = coord_info[key]

    return metadata


# =============================================================================
# DIAGNOSTIC PLOT
# =============================================================================

def generate_diagnostic_plot(case_dir, output_dir, case_name, dem, roughness,
                             Ux, Uy, Uz, h_agl, metadata, k_index=10):
    """Generate 3-panel diagnostic PNG with geographic rotation applied."""
    plot_dir = os.path.join(output_dir, 'thumbnails')
    plot_path = os.path.join(plot_dir, f'{case_name}.png')
    if os.path.exists(plot_path):
        return plot_path
    os.makedirs(plot_dir, exist_ok=True)

    mpl.rcParams.update({
        'text.usetex': True,
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman'],
        'font.size': 11,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })

    try:
        ni, nj = dem.shape
        spacing_m = metadata.get('approx_grid_spacing_m', 30.0)

        # Build local grid coordinates (metres)
        x_local = np.arange(ni) * spacing_m
        y_local = np.arange(nj) * spacing_m
        XX_local, YY_local = np.meshgrid(x_local, y_local, indexing='ij')

        # Centre the grid before rotating
        cx = x_local[-1] / 2
        cy = y_local[-1] / 2
        XX_c = XX_local - cx
        YY_c = YY_local - cy

        # Rotate to geographic orientation
        # From mesh generator: geographic=True sets theta = -(rotation_deg + 180)
        # The mesh was created with inverse=True (terrain → flow-aligned),
        # so to go back (flow-aligned → geographic) we use forward: same theta.
        rot_deg = metadata.get('rotation_deg', 0)
        if rot_deg == -999:
            rot_deg = 0
        angle = np.radians(-(float(rot_deg) + 180.0))
        XX_rot = XX_c * np.cos(angle) - YY_c * np.sin(angle)
        YY_rot = XX_c * np.sin(angle) + YY_c * np.cos(angle)

        # Convert to km, shift so min is 0
        XX_km = (XX_rot - XX_rot.min()) / 1000
        YY_km = (YY_rot - YY_rot.min()) / 1000

        k_idx = min(k_index, h_agl.shape[2] - 1)
        wspd = np.sqrt(Ux[:, :, k_idx]**2 + Uy[:, :, k_idx]**2 + Uz[:, :, k_idx]**2)
        h_mean = float(np.mean(h_agl[:, :, k_idx]))

        fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.4),
                                 sharey=True, constrained_layout=True)

        fig.text(0.01, 0.99, rf'\texttt{{{case_name}}}',
                 ha='left', va='top', fontsize=8)

        # Panel (a): DEM
        im0 = axes[0].pcolormesh(XX_km, YY_km, dem, cmap='terrain',
                                 shading='auto', rasterized=True)
        axes[0].set_title(r'Elevation [m]', fontsize=10)
        cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.55, aspect=25,
                           pad=0.02, fraction=0.04)
        cb0.ax.tick_params(labelsize=7, width=0.6, length=2)
        cb0.locator = mpl.ticker.MaxNLocator(nbins=4)
        cb0.update_ticks()

        # Panel (b): Roughness
        if roughness is not None:
            z0_min = max(np.nanmin(roughness[roughness > 0])
                         if np.any(roughness > 0) else 1e-4, 1e-4)
            im1 = axes[1].pcolormesh(
                XX_km, YY_km, roughness, cmap='YlGn', shading='auto', rasterized=True,
                norm=LogNorm(vmin=z0_min, vmax=max(roughness.max(), z0_min * 10)))
            axes[1].set_title(r'Roughness $z_0$ [m]', fontsize=10)
            cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.55, aspect=25,
                               pad=0.02, fraction=0.04)
            cb1.ax.tick_params(labelsize=7, width=0.6, length=2)
        else:
            axes[1].set_title(r'Roughness $z_0$ [m]', fontsize=10)
            axes[1].text(0.5, 0.5, 'No roughness data', ha='center', va='center',
                         transform=axes[1].transAxes, fontsize=10)

        # Panel (c): Wind speed
        im2 = axes[2].pcolormesh(XX_km, YY_km, wspd, cmap='Spectral_r',
                                 shading='auto', rasterized=True)
        axes[2].contour(XX_km, YY_km, dem, levels=8, colors='k',
                        linewidths=0.3, alpha=0.4)
        axes[2].set_title(
            rf'$|U|$ at ${h_mean:.0f}$ m AGL [m\,s$^{{-1}}$]', fontsize=10)
        cb2 = fig.colorbar(im2, ax=axes[2], shrink=0.55, aspect=25,
                           pad=0.02, fraction=0.04)
        cb2.ax.tick_params(labelsize=7, width=0.6, length=2)
        cb2.locator = mpl.ticker.MaxNLocator(nbins=4)
        cb2.update_ticks()

        for i, (ax, label) in enumerate(zip(axes, ['(a)', '(b)', '(c)'])):
            ax.set_aspect('equal')
            ax.set_xlabel(r'$x$ [km]')
            if i == 0:
                ax.set_ylabel(r'$y$ [km]')
            ax.text(0.04, 0.96, label, transform=ax.transAxes,
                    ha='left', va='top', fontsize=10, fontweight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=2))

        fig.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return plot_path

    except Exception:
        plt.close('all')
        return None


# =============================================================================
# CASE DISCOVERY
# =============================================================================

def find_latest_time(case_path):
    """Return latest numeric time directory > 0, or None."""
    times = []
    for d in os.listdir(case_path):
        try:
            t = float(d)
            if t > 0 and os.path.isdir(os.path.join(case_path, d)):
                times.append((t, d))
        except ValueError:
            continue
    if not times:
        return None
    return max(times)[1]


def discover_cases(cases_dir):
    """Find valid completed cases (has Cx/Cy/Cz in a time directory > 0)."""
    cases = []
    for entry in sorted(os.listdir(cases_dir)):
        case_path = os.path.join(cases_dir, entry)
        if not os.path.isdir(case_path):
            continue
        latest = find_latest_time(case_path)
        if latest is None:
            continue
        latest_path = os.path.join(case_path, latest)
        if all(os.path.exists(os.path.join(latest_path, f))
               for f in ['Cx', 'Cy', 'Cz']):
            cases.append(case_path)
    return cases


def case_output_exists(output_dir, case_name):
    """Check if NPZ output already exists for this case."""
    case_dir = os.path.join(output_dir, 'data', case_name)
    return os.path.exists(os.path.join(case_dir, 'fields.npz'))


# =============================================================================
# SINGLE CASE PROCESSOR
# =============================================================================

def process_single_case(case_path, output_dir, nz_total=76, z_max_m=500.0,
                        aoi_cell_frac=0.0835, fixed_nk=64, logger=None):
    case_name = os.path.basename(os.path.abspath(case_path))
    case_out_dir = os.path.join(output_dir, 'data', case_name)
    t_start = time.time()

    if logger:
        logger.info(f"  Processing: {case_name}")

    # Pre-flight
    latest_time = find_latest_time(case_path)
    if not latest_time:
        return {'case_id': case_name, 'status': 'failed', 'reason': 'no_time_directories'}

    time_path = os.path.join(case_path, latest_time)

    if not os.path.exists(os.path.join(time_path, 'Cx')):
        return {'case_id': case_name, 'status': 'failed',
                'reason': f'no_cell_centres_in_{latest_time}'}

    for field in ['U', 'k']:
        if not os.path.exists(os.path.join(time_path, field)):
            return {'case_id': case_name, 'status': 'failed',
                    'reason': f'missing_field_{field}'}

    # Parse logs
    convergence = parse_log_simpleFoam(case_path)
    mesh_quality = parse_log_checkMesh(case_path)

    # Read cell centres
    cx = parse_scalar_field(os.path.join(time_path, 'Cx'))
    cy = parse_scalar_field(os.path.join(time_path, 'Cy'))
    cz = parse_scalar_field(os.path.join(time_path, 'Cz'))
    cell_centres = np.column_stack([cx, cy, cz])
    del cx, cy, cz

    # Reconstruct grid
    ni, nj, nk, grid_coords = reconstruct_two_layer_grid(cell_centres, nz_total)
    del cell_centres
    n_columns = ni * nj

    # Crop indices
    mid_i, mid_j = ni // 2, nj // 2
    z_sample = grid_coords[mid_i, mid_j, :, 2]
    i_start, i_end, j_start, j_end, k_end = compute_crop_indices(
        ni, nj, nk, z_sample, aoi_cell_frac, z_max_m, fixed_nk=fixed_nk)

    # Extract Z for vertical data (still needed from CFD cell centres)
    Z_crop = grid_coords[i_start:i_end, j_start:j_end, :k_end, 2].copy()

    del grid_coords

    # Surface maps — direct cell-centre arrays, no interpolation
    dem, roughness, x_cc, y_cc = load_surface_maps(
        case_path, i_start, i_end, j_start, j_end)

    # Compute coordinate info from map cell centres (exact UTM values)
    if x_cc is not None and y_cc is not None:
        dx_i = np.mean(np.abs(np.diff(x_cc, axis=1)))
        dx_j = np.mean(np.abs(np.diff(y_cc, axis=0)))
        coord_info = {
            'approx_grid_spacing_m': round(float(np.mean([dx_i, dx_j])), 1),
            'x_min': float(x_cc.min()),
            'x_max': float(x_cc.max()),
            'y_min': float(y_cc.min()),
            'y_max': float(y_cc.max()),
        }
    else:
        # Fallback: estimate from CFD cell centres at ground level
        X_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 0] if 'grid_coords' in dir() else None
        coord_info = {'approx_grid_spacing_m': 30.0}

    if dem is None:
        dem = Z_crop[:, :, 0].copy()
    h_agl = Z_crop - dem[:, :, np.newaxis]
    del Z_crop, x_cc, y_cc

    # Read and crop flow fields
    def read_crop_scalar(name):
        raw = parse_scalar_field(os.path.join(time_path, name))
        shaped = reorder_scalar(raw, n_columns, nk).reshape(nj, ni, nk).transpose(1, 0, 2)
        return shaped[i_start:i_end, j_start:j_end, :k_end].copy()

    def read_crop_vector_components(name):
        raw = parse_vector_field(os.path.join(time_path, name))
        shaped = reorder_vector(raw, n_columns, nk).reshape(
            nj, ni, nk, 3).transpose(1, 0, 2, 3)
        components = {}
        for c, comp in enumerate(['x', 'y', 'z']):
            components[f'{name}{comp}'] = shaped[
                i_start:i_end, j_start:j_end, :k_end, c].copy()
        return components

    U_components = read_crop_vector_components('U')
    Ux = U_components['Ux']
    Uy = U_components['Uy']
    Uz = U_components['Uz']
    k_tke = read_crop_scalar('k')

    # Build metadata
    raw_meta = load_pipeline_metadata(case_path)
    crop_info = {
        'indices': (i_start, i_end, j_start, j_end, k_end),
        'ni_full': ni, 'nj_full': nj, 'nk_full': nk,
        'z_max_m': z_max_m,
    }
    metadata = build_metadata(case_name, crop_info, convergence, mesh_quality,
                              raw_meta, coord_info=coord_info)

    # Write NPZ
    maps_data = {'dem': dem, 'h_agl': h_agl, 'roughness': roughness}
    fields_data = {'Ux': Ux, 'Uy': Uy, 'Uz': Uz, 'k': k_tke}
    file_size = write_npz(case_out_dir, maps_data, fields_data, metadata)

    # Diagnostic plot (uses already-loaded arrays)
    plot_path = generate_diagnostic_plot(
        case_out_dir, output_dir, case_name,
        dem, roughness, Ux, Uy, Uz, h_agl, metadata)

    elapsed = time.time() - t_start
    if logger:
        plot_status = "✓ plot" if plot_path else "✗ no plot"
        logger.info(
            f"    ✓ {file_size/1024**2:.1f} MB, {elapsed:.1f}s, "
            f"grid=({i_end-i_start}×{j_end-j_start}×{k_end}), "
            f"converged={convergence.get('converged', '?')}, {plot_status}")

    # Index row
    index_row = {
        'case_id': case_name,
        'status': 'success',
        'grid_ni': int(i_end - i_start),
        'grid_nj': int(j_end - j_start),
        'grid_nk': int(k_end),
        'file_size_mb': round(file_size / 1024**2, 1),
        'processing_time_s': round(elapsed, 1),
        'converged': convergence.get('converged', False),
        'iterations': convergence.get('iterations', -1),
        'max_residual': float(max(convergence.get('residuals', {0: -1}).values())),
        'center_lat': metadata.get('center_lat', -999),
        'center_lon': metadata.get('center_lon', -999),
        'rotation_deg': metadata.get('rotation_deg', -999),
        'utm_epsg': metadata.get('utm_epsg', 'unknown'),
        'terrain_elev_min': metadata.get('terrain_elev_min', -999),
        'terrain_elev_max': metadata.get('terrain_elev_max', -999),
        'terrain_elev_mean': metadata.get('terrain_elev_mean', -999),
    }
    for field, res in convergence.get('residuals', {}).items():
        index_row[f'residual_{field}'] = float(res)
    for key in ['max_non_orthogonality', 'max_skewness', 'max_aspect_ratio', 'mesh_ok']:
        if key in mesh_quality:
            index_row[f'mesh_{key}'] = mesh_quality[key]

    return index_row


# =============================================================================
# INDEX AND SUMMARY
# =============================================================================

def load_existing_index(output_dir):
    csv_path = os.path.join(output_dir, 'metadata', 'case_index.csv')
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, 'r') as f:
        return list(csv.DictReader(f))


def write_case_index(output_dir, results):
    if not results:
        return None
    csv_path = os.path.join(output_dir, 'metadata', 'case_index.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    all_keys = set()
    for r in results:
        all_keys.update(r.keys())
    priority = [
        'case_id', 'status', 'reason', 'converged', 'iterations', 'max_residual',
        'grid_ni', 'grid_nj', 'grid_nk', 'file_size_mb', 'processing_time_s',
        'center_lat', 'center_lon', 'rotation_deg', 'utm_epsg',
        'terrain_elev_min', 'terrain_elev_max', 'terrain_elev_mean',
    ]
    columns = [k for k in priority if k in all_keys]
    columns.extend(sorted(all_keys - set(columns)))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    return csv_path


def write_dataset_summary(output_dir, results):
    successful = [r for r in results if r.get('status') == 'success']
    failed = [r for r in results if r.get('status') == 'failed']

    def safe_float(r, key, default=0):
        try:
            return float(r.get(key, default))
        except (ValueError, TypeError):
            return default

    converged = [r for r in successful
                 if str(r.get('converged', '')).lower() == 'true']
    summary = {
        'generated': datetime.now().isoformat(),
        'format': 'npz (maps.npz + fields.npz per case)',
        'total_cases': len(successful),
        'failed': len(failed),
        'converged': len(converged),
        'not_converged': len(successful) - len(converged),
        'total_size_gb': round(
            sum(safe_float(r, 'file_size_mb') for r in successful) / 1024, 2),
        'grid_dimensions': {},
        'failure_reasons': {},
    }
    if successful:
        dims = set()
        for r in successful:
            try:
                dims.add((int(r['grid_ni']), int(r['grid_nj']), int(r['grid_nk'])))
            except (KeyError, ValueError):
                pass
        summary['grid_dimensions'] = {
            'unique_grids': [list(d) for d in dims],
            'uniform': len(dims) == 1,
        }
        times = [safe_float(r, 'processing_time_s') for r in successful
                 if safe_float(r, 'processing_time_s') > 0]
        if times:
            summary['avg_processing_time_s'] = round(np.mean(times), 1)
    for r in failed:
        reason = r.get('reason', 'unknown')
        summary['failure_reasons'][reason] = summary['failure_reasons'].get(reason, 0) + 1
    summary_path = os.path.join(output_dir, 'metadata', 'dataset_summary.json')
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


# =============================================================================
# BATCH RUNNER
# =============================================================================

def run_batch(cases_dir, output_dir, nz_total=76, z_max_m=500.0,
              aoi_cell_frac=0.0835, fixed_nk=64, dry_run=False):
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logging(output_dir)

    logger.info("=" * 60)
    logger.info("Batch Post-Processor: OpenFOAM → NPZ Dataset")
    logger.info("=" * 60)
    logger.info(f"Cases dir:  {cases_dir}")
    logger.info(f"Output dir: {output_dir}")
    nk_str = f"fixed_nk={fixed_nk}" if fixed_nk else f"z_max={z_max_m}m"
    logger.info(f"Settings:   nz={nz_total}, {nk_str}, aoi_frac={aoi_cell_frac}")
    logger.info(f"Output:     maps.npz + fields.npz per case (no Zarr)")

    # Load existing index
    existing_index = load_existing_index(output_dir)
    if existing_index:
        n_existing = sum(1 for r in existing_index if r.get('status') == 'success')
        logger.info(f"Index CSV:  {n_existing} successful entries found")

    # Discover cases
    all_cases = discover_cases(cases_dir)
    logger.info(f"Found:      {len(all_cases)} valid completed cases")

    # Filter to new only (check if fields.npz exists)
    new_cases = [
        c for c in all_cases
        if not case_output_exists(output_dir,
                                   os.path.basename(os.path.abspath(c)))
    ]
    already_done = len(all_cases) - len(new_cases)
    logger.info(f"Skipping:   {already_done} already processed")
    logger.info(f"New:        {len(new_cases)} to process")

    if dry_run:
        logger.info("\n--- DRY RUN ---")
        logger.info(f"Would skip:    {already_done} cases")
        logger.info(f"Would process: {len(new_cases)} cases")
        for c in new_cases:
            logger.info(f"  WOULD PROCESS: {os.path.basename(c)}")
        return

    if not new_cases:
        logger.info("\nNothing new to process.")
        all_results = list({r['case_id']: r for r in existing_index}.values())
        write_dataset_summary(output_dir, all_results)
        return

    # Process
    new_results = []
    t_start = time.time()

    for idx, case_path in enumerate(new_cases):
        logger.info(f"\n[{idx+1}/{len(new_cases)}]")
        try:
            result = process_single_case(
                case_path, output_dir,
                nz_total=nz_total, z_max_m=z_max_m,
                aoi_cell_frac=aoi_cell_frac, fixed_nk=fixed_nk,
                logger=logger)
            new_results.append(result)
        except Exception as e:
            case_name = os.path.basename(os.path.abspath(case_path))
            logger.error(f"    ✗ FAILED: {e}")
            logger.debug(traceback.format_exc())
            new_results.append({
                'case_id': case_name, 'status': 'failed',
                'reason': str(e)[:200]})

    # Merge: existing entries are base; new results update,
    # but never overwrite a previous success with a failure
    merged = {r['case_id']: r for r in existing_index}
    for r in new_results:
        existing_status = merged.get(r['case_id'], {}).get('status', '')
        if existing_status != 'success':
            merged[r['case_id']] = r
    all_results = sorted(merged.values(), key=lambda x: x.get('case_id', ''))

    # Write index + summary
    logger.info("\n" + "=" * 60)
    csv_path = write_case_index(output_dir, all_results)
    summary = write_dataset_summary(output_dir, all_results)

    elapsed = time.time() - t_start
    new_ok = sum(1 for r in new_results if r.get('status') == 'success')
    new_fail = sum(1 for r in new_results if r.get('status') == 'failed')

    logger.info("BATCH COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Time:       {elapsed/60:.1f} min")
    logger.info(f"  This run:   {new_ok} new OK, {new_fail} failed")
    logger.info(f"  Dataset:    {summary['total_cases']} cases, "
                f"{summary['total_size_gb']:.2f} GB")
    logger.info(f"  Converged:  {summary['converged']}/{summary['total_cases']}")
    if summary.get('grid_dimensions', {}).get('uniform'):
        logger.info(
            f"  Grid:       uniform {summary['grid_dimensions']['unique_grids'][0]}")
    else:
        logger.info("  Grid:       MIXED (check case_index.csv)")
    if summary.get('failure_reasons'):
        logger.info(f"  Failures:   {summary['failure_reasons']}")
    logger.info(f"\n  {csv_path}")
    logger.info(f"  {os.path.join(output_dir, 'metadata', 'dataset_summary.json')}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Batch convert OpenFOAM terrain cases to NPZ dataset')
    parser.add_argument('cases_dir', help='Directory containing OpenFOAM cases')
    parser.add_argument('--output', '-o', required=True, help='Output dataset directory')
    parser.add_argument('--z-max', type=float, default=500.0,
                        help='Max height AGL in metres (default: 500)')
    parser.add_argument('--nz', type=int, default=76,
                        help='Total vertical cells in mesh (default: 76)')
    parser.add_argument('--aoi-cell-frac', type=float, default=0.0835,
                        help='Outer grading cell fraction (default: 0.0835)')
    parser.add_argument('--fixed-nk', type=int, default=64,
                        help='Fixed vertical crop count (default: 64). '
                             'Set to 0 to use --z-max instead.')
    parser.add_argument('--dry-run', action='store_true',
                        help='List cases without processing')

    args = parser.parse_args()

    # fixed_nk=0 means use z_max instead
    fixed_nk = args.fixed_nk if args.fixed_nk > 0 else None

    run_batch(
        cases_dir=args.cases_dir,
        output_dir=args.output,
        nz_total=args.nz,
        z_max_m=args.z_max,
        aoi_cell_frac=args.aoi_cell_frac,
        fixed_nk=fixed_nk,
        dry_run=args.dry_run,
    )