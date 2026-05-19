"""
Batch Post-Processor: OpenFOAM terrain cases → Zarr dataset
=============================================================
Processes all cases in a directory, with:
  - Case discovery via Cx/Cy/Cz in latest time directory (no polyMesh needed)
  - Convergence checking from log.simpleFoam
  - Mesh quality metrics from log.checkMesh
  - Metadata consolidation from pipeline_metadata.json
  - Incremental resume: skips cases where .zarr already exists on disk
  - Safe metadata merge: never overwrites a previously successful entry
  - Dry run shows exactly what would be skipped vs processed
  - Robust error handling (skip + log failed cases)
  - case_index.csv and dataset_summary.json generation

Usage:
    python batch_process.py /path/to/openFoamCases/ --output ./dataset/
    python batch_process.py /path/to/openFoamCases/ --output ./dataset/ --dry-run
    python batch_process.py /path/to/openFoamCases/ --output ./dataset/ --z-max 500 --nz 76

Requirements:
    pip install numpy xarray zarr scipy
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
import xarray as xr
import zarr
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
            r'Final residual = ([\d.e+-]+), No Iterations (\d+)'
        )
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

def load_surface_maps(case_path, X_surf, Y_surf):
    maps_dir = os.path.join(case_path, 'maps')
    dem = None
    roughness = None
    query = np.column_stack([X_surf.ravel(), Y_surf.ravel()])

    terrain_npz = os.path.join(maps_dir, 'terrain_map.npz')
    roughness_npz = os.path.join(maps_dir, 'roughness_map.npz')

    if os.path.exists(terrain_npz):
        from scipy.interpolate import griddata
        d = np.load(terrain_npz)
        valid = ~np.isnan(d['elevation'])
        pts = np.column_stack([d['x'][valid].ravel(), d['y'][valid].ravel()])
        vals = d['elevation'][valid].ravel()
        dem = griddata(pts, vals, query, method='linear').reshape(X_surf.shape)
        if np.isnan(dem).any():
            nn = griddata(pts, vals, query, method='nearest').reshape(X_surf.shape)
            dem[np.isnan(dem)] = nn[np.isnan(dem)]
        del d, pts, vals

    if os.path.exists(roughness_npz):
        from scipy.interpolate import griddata
        d = np.load(roughness_npz)
        valid = ~np.isnan(d['z0'])
        pts = np.column_stack([d['x'][valid].ravel(), d['y'][valid].ravel()])
        vals = d['z0'][valid].ravel()
        roughness = griddata(pts, vals, query, method='nearest').reshape(X_surf.shape)
        del d, pts, vals

    return dem, roughness


# =============================================================================
# ZARR WRITER
# =============================================================================

def write_zarr(output_path, data_dict, metadata):
    data_vars = {}
    encoding = {}

    for name, arr in data_dict.items():
        dims = ['ni', 'nj', 'nk'] if arr.ndim == 3 else ['ni', 'nj']
        dtype = 'float64' if name in ('X', 'Y', 'Z') else 'float32'
        if dtype == 'float32':
            arr = arr.astype(np.float32)
        data_vars[name] = (dims, arr)
        encoding[name] = {'dtype': dtype}

    ds = xr.Dataset(data_vars=data_vars, attrs=metadata)
    ds.to_zarr(output_path, mode='w', encoding=encoding, zarr_format=2)

    total_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fns in os.walk(output_path) for f in fns)
    ds.close()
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


def build_metadata(case_name, crop_info, convergence, mesh_quality, raw_meta):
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
            'X/Y = UTM. Z = elevation MSL. '
            'h_agl = Z - dem = height above ground.'
        ),
    }

    for field, res in convergence.get('residuals', {}).items():
        metadata[f'residual_{field}'] = float(res)

    for key in ['n_cells', 'max_non_orthogonality', 'avg_non_orthogonality',
                 'max_skewness', 'max_aspect_ratio', 'min_volume', 'max_volume',
                 'total_volume', 'mesh_ok', 'openfoam_build']:
        if key in mesh_quality:
            val = mesh_quality[key]
            if isinstance(val, np.integer):
                val = int(val)
            metadata[f'mesh_{key}'] = val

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

    return metadata


# =============================================================================
# DIAGNOSTIC PLOT
# =============================================================================

def generate_diagnostic_plot(zarr_path, output_dir, case_name, k_index=10):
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
        ds = xr.open_zarr(zarr_path)
        X = ds['X'].values[:, :, 0]
        Y = ds['Y'].values[:, :, 0]
        X_km = (X - X.min()) / 1000
        Y_km = (Y - Y.min()) / 1000
        dem = ds['dem'].values
        has_roughness = 'roughness' in ds
        k_idx = min(k_index, ds.sizes['nk'] - 1)
        Ux = ds['Ux'].values[:, :, k_idx]
        Uy = ds['Uy'].values[:, :, k_idx]
        Uz = ds['Uz'].values[:, :, k_idx]
        wspd = np.sqrt(Ux**2 + Uy**2 + Uz**2)
        h_agl_mean = float(np.mean(ds['h_agl'].values[:, :, k_idx]))

        fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.4),
                                 sharey=True, constrained_layout=True)

        fig.text(0.01, 0.99, rf'\texttt{{{case_name}}}',
                 ha='left', va='top', fontsize=8)

        # Panel (a): DEM
        im0 = axes[0].pcolormesh(X_km, Y_km, dem, cmap='terrain',
                                 shading='auto', rasterized=True)
        axes[0].set_title(r'Elevation [m]', fontsize=10)
        cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.55, aspect=25,
                           pad=0.02, fraction=0.04)
        cb0.ax.tick_params(labelsize=7, width=0.6, length=2)
        cb0.locator = mpl.ticker.MaxNLocator(nbins=4)
        cb0.update_ticks()

        # Panel (b): Roughness
        if has_roughness:
            z0 = ds['roughness'].values
            z0_min = max(np.nanmin(z0[z0 > 0]) if np.any(z0 > 0) else 1e-4, 1e-4)
            im1 = axes[1].pcolormesh(
                X_km, Y_km, z0, cmap='YlGn', shading='auto', rasterized=True,
                norm=LogNorm(vmin=z0_min, vmax=max(z0.max(), z0_min * 10)))
            axes[1].set_title(r'Roughness $z_0$ [m]', fontsize=10)
            cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.55, aspect=25,
                               pad=0.02, fraction=0.04)
            cb1.ax.tick_params(labelsize=7, width=0.6, length=2)
        else:
            axes[1].set_title(r'Roughness $z_0$ [m]', fontsize=10)
            axes[1].text(0.5, 0.5, 'No roughness data', ha='center', va='center',
                         transform=axes[1].transAxes, fontsize=10)

        # Panel (c): Wind speed
        im2 = axes[2].pcolormesh(X_km, Y_km, wspd, cmap='Spectral_r',
                                 shading='auto', rasterized=True)
        axes[2].contour(X_km, Y_km, dem, levels=8, colors='k',
                        linewidths=0.3, alpha=0.4)
        axes[2].set_title(
            rf'$|U|$ at ${h_agl_mean:.0f}$ m AGL [m\,s$^{{-1}}$]', fontsize=10)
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
        ds.close()
        return plot_path

    except Exception as e:
        plt.close('all')
        return None


# =============================================================================
# CASE DISCOVERY
# =============================================================================

def find_latest_time(case_path):
    """Return the name of the latest numeric time directory, or None."""
    times = []
    for d in os.listdir(case_path):
        try:
            t = float(d)
            if os.path.isdir(os.path.join(case_path, d)):
                times.append((t, d))
        except ValueError:
            continue
    if not times:
        return None
    return max(times)[1]


def discover_cases(cases_dir):
    """
    Discover valid OpenFOAM cases by checking for Cx/Cy/Cz in the latest
    time directory. Does NOT require constant/polyMesh (mesh may be deleted).
    """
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


def zarr_exists(output_dir, case_name):
    """Check if a zarr store already exists for this case."""
    return os.path.exists(os.path.join(output_dir, 'data', f'{case_name}.zarr'))


# =============================================================================
# SINGLE CASE PROCESSOR
# =============================================================================

def process_single_case(case_path, output_dir, nz_total=76, z_max_m=500.0,
                        aoi_cell_frac=0.0835, fixed_nk=None, logger=None):
    case_name = os.path.basename(os.path.abspath(case_path))
    zarr_path = os.path.join(output_dir, 'data', f'{case_name}.zarr')
    t_start = time.time()

    if logger:
        logger.info(f"  Processing: {case_name}")

    latest_time = find_latest_time(case_path)
    if not latest_time:
        return {'case_id': case_name, 'status': 'failed', 'reason': 'no_time_directories'}

    time_path = os.path.join(case_path, latest_time)

    if not os.path.exists(os.path.join(time_path, 'Cx')):
        return {'case_id': case_name, 'status': 'failed',
                'reason': f'no_cell_centres_in_{latest_time}'}

    for field in ['p', 'U', 'k']:
        if not os.path.exists(os.path.join(time_path, field)):
            return {'case_id': case_name, 'status': 'failed',
                    'reason': f'missing_field_{field}'}

    convergence = parse_log_simpleFoam(case_path)
    mesh_quality = parse_log_checkMesh(case_path)

    cx = parse_scalar_field(os.path.join(time_path, 'Cx'))
    cy = parse_scalar_field(os.path.join(time_path, 'Cy'))
    cz = parse_scalar_field(os.path.join(time_path, 'Cz'))
    cell_centres = np.column_stack([cx, cy, cz])
    del cx, cy, cz

    ni, nj, nk, grid_coords = reconstruct_two_layer_grid(cell_centres, nz_total)
    del cell_centres
    n_columns = ni * nj

    mid_i, mid_j = ni // 2, nj // 2
    z_sample = grid_coords[mid_i, mid_j, :, 2]
    i_start, i_end, j_start, j_end, k_end = compute_crop_indices(
        ni, nj, nk, z_sample, aoi_cell_frac, z_max_m, fixed_nk=fixed_nk)

    X = grid_coords[i_start:i_end, j_start:j_end, :k_end, 0].copy()
    Y = grid_coords[i_start:i_end, j_start:j_end, :k_end, 1].copy()
    Z = grid_coords[i_start:i_end, j_start:j_end, :k_end, 2].copy()
    X_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 0].copy()
    Y_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 1].copy()
    del grid_coords

    dem, roughness = load_surface_maps(case_path, X_surf, Y_surf)
    if dem is None:
        dem = Z[:, :, 0].copy()
    h_agl = Z - dem[:, :, np.newaxis]
    del X_surf, Y_surf

    data_dict = {'X': X, 'Y': Y, 'Z': Z, 'dem': dem, 'h_agl': h_agl}
    if roughness is not None:
        data_dict['roughness'] = roughness
    del X, Y, Z, dem, h_agl, roughness

    def read_crop_scalar(name):
        raw = parse_scalar_field(os.path.join(time_path, name))
        shaped = reorder_scalar(raw, n_columns, nk).reshape(nj, ni, nk).transpose(1, 0, 2)
        return shaped[i_start:i_end, j_start:j_end, :k_end].copy()

    def read_crop_vector(name):
        raw = parse_vector_field(os.path.join(time_path, name))
        shaped = reorder_vector(raw, n_columns, nk).reshape(
            nj, ni, nk, 3).transpose(1, 0, 2, 3)
        for c, comp in enumerate(['x', 'y', 'z']):
            data_dict[f'{name}{comp}'] = shaped[
                i_start:i_end, j_start:j_end, :k_end, c].copy()

    data_dict['p'] = read_crop_scalar('p')
    read_crop_vector('U')
    data_dict['k'] = read_crop_scalar('k')

    for turb in ['epsilon', 'omega']:
        if os.path.exists(os.path.join(time_path, turb)):
            data_dict[turb] = read_crop_scalar(turb)
            break

    raw_meta = load_pipeline_metadata(case_path)
    crop_info = {
        'indices': (i_start, i_end, j_start, j_end, k_end),
        'ni_full': ni, 'nj_full': nj, 'nk_full': nk,
        'z_max_m': z_max_m,
    }
    metadata = build_metadata(case_name, crop_info, convergence, mesh_quality, raw_meta)

    os.makedirs(os.path.dirname(zarr_path), exist_ok=True)
    file_size = write_zarr(zarr_path, data_dict, metadata)

    plot_path = generate_diagnostic_plot(zarr_path, output_dir, case_name)

    elapsed = time.time() - t_start
    if logger:
        plot_status = "✓ plot" if plot_path else "✗ no plot"
        logger.info(
            f"    ✓ {file_size/1024**2:.1f} MB, {elapsed:.1f}s, "
            f"grid=({i_end-i_start}×{j_end-j_start}×{k_end}), "
            f"converged={convergence.get('converged', '?')}, {plot_status}")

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
              aoi_cell_frac=0.0835, fixed_nk=None, dry_run=False):
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logging(output_dir)

    logger.info("=" * 60)
    logger.info("Batch Post-Processor: OpenFOAM → Zarr Dataset")
    logger.info("=" * 60)
    logger.info(f"Cases dir:  {cases_dir}")
    logger.info(f"Output dir: {output_dir}")
    nk_str = f"fixed_nk={fixed_nk}" if fixed_nk else f"z_max={z_max_m}m"
    logger.info(f"Settings:   nz={nz_total}, {nk_str}, aoi_frac={aoi_cell_frac}")

    # Load existing CSV index — used only for metadata merging, NOT for skip logic
    existing_index = load_existing_index(output_dir)
    if existing_index:
        n_existing_csv = sum(1 for r in existing_index if r.get('status') == 'success')
        logger.info(f"Index CSV:  {n_existing_csv} successful entries found")

    # Discover all valid cases
    all_cases = discover_cases(cases_dir)
    logger.info(f"Found:      {len(all_cases)} valid cases in input directory")

    # Skip cases where .zarr already exists on disk — source of truth for resume
    new_cases = [
        c for c in all_cases
        if not zarr_exists(output_dir, os.path.basename(os.path.abspath(c)))
    ]
    already_done = len(all_cases) - len(new_cases)
    logger.info(f"Skipping:   {already_done} already processed (zarr exists)")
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
        # Still rewrite summary in case it was stale
        all_results = list({r['case_id']: r for r in existing_index}.values())
        write_dataset_summary(output_dir, all_results)
        return

    # Process new cases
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

    # Merge: existing CSV entries are base; new results update on top,
    # but NEVER overwrite a previously successful entry with a failure.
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
        description='Batch convert OpenFOAM terrain cases to Zarr dataset')
    parser.add_argument('cases_dir', help='Directory containing OpenFOAM cases')
    parser.add_argument('--output', '-o', required=True, help='Output dataset directory')
    parser.add_argument('--z-max', type=float, default=500.0,
                        help='Max height AGL in metres (default: 500)')
    parser.add_argument('--nz', type=int, default=76,
                        help='Total vertical cells (default: 76)')
    parser.add_argument('--aoi-cell-frac', type=float, default=0.0835,
                        help='Outer grading cell fraction (default: 0.0835)')
    parser.add_argument('--fixed-nk', type=int, default=None,
                        help='Force fixed vertical crop count. Overrides --z-max.')
    parser.add_argument('--dry-run', action='store_true',
                        help='List cases without processing')

    args = parser.parse_args()

    run_batch(
        cases_dir=args.cases_dir,
        output_dir=args.output,
        nz_total=args.nz,
        z_max_m=args.z_max,
        aoi_cell_frac=args.aoi_cell_frac,
        fixed_nk=args.fixed_nk,
        dry_run=args.dry_run,
    )