"""
Batch Post-Processor: OpenFOAM terrain cases → Zarr dataset
=============================================================
Processes all cases in a directory, with:
  - Convergence checking from log.simpleFoam
  - Metadata consolidation from pipeline_metadata.json
  - Robust error handling (skip + log failed cases)
  - case_index.csv generation
  - Per-case and summary reporting

Usage:
    # Process all cases in a directory
    python batch_process.py /path/to/openFoamCases/ --output ./dataset/

    # Dry run (check which cases would be processed)
    python batch_process.py /path/to/openFoamCases/ --dry-run

    # Process with custom settings
    python batch_process.py /path/to/openFoamCases/ --output ./dataset/ --z-max 500 --nz 76

Requirements:
    pip install numpy xarray zarr scipy
"""

import os
import sys
import re
import json
import time
import csv
import traceback
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
import zarr


# =============================================================================
# LOGGING SETUP
# =============================================================================

def setup_logging(output_dir):
    """Configure logging to both console and file."""
    log_path = os.path.join(output_dir, 'batch_processing.log')
    
    logger = logging.getLogger('batch')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    # File handler (detailed)
    fh = logging.FileHandler(log_path, mode='a')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    # Console handler (concise)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)
    
    return logger


# =============================================================================
# CONVERGENCE CHECKER
# =============================================================================

def parse_log_simpleFoam(case_path):
    """
    Parse log.simpleFoam for final residuals and iteration count.
    
    Returns dict with:
        iterations: int
        converged: bool
        residuals: dict of {field: final_residual}
        solver_time_s: float (wall clock time if available)
    """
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
        
        # Find last iteration's residuals for each field
        # Pattern: "Solving for Ux, Initial residual = X, Final residual = Y, No Iterations Z"
        residual_pattern = re.compile(
            r'Solving for (\w+), Initial residual = [\d.e+-]+, '
            r'Final residual = ([\d.e+-]+), No Iterations (\d+)'
        )
        
        # Get ALL matches, then take the last occurrence per field
        last_residuals = {}
        for match in residual_pattern.finditer(content):
            field = match.group(1)
            final_res = float(match.group(2))
            last_residuals[field] = final_res
        
        result['residuals'] = last_residuals
        
        # Find iteration count from "Time = XXXX" lines
        time_pattern = re.compile(r'^Time = (\d+)', re.MULTILINE)
        time_matches = list(time_pattern.finditer(content))
        if time_matches:
            result['iterations'] = int(time_matches[-1].group(1))
        
        # Check for "SIMPLE solution converged" or end-of-run
        if 'solution converged' in content.lower():
            result['converged'] = True
        elif result['residuals']:
            # Consider converged if all residuals < 1e-3
            max_res = max(result['residuals'].values())
            result['converged'] = max_res < 1e-3
        
        # Wall clock time
        time_match = re.search(r'ExecutionTime\s*=\s*([\d.]+)\s*s', content)
        if time_match:
            result['solver_time_s'] = float(time_match.group(1))
        
    except Exception as e:
        result['parse_error'] = str(e)
    
    return result


# =============================================================================
# FIELD PARSERS (from prototype_v2)
# =============================================================================

def parse_scalar_field(filepath):
    """Parse OpenFOAM ASCII scalar field → 1D numpy array."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    match = re.search(
        r'internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\n\(',
        content
    )
    if not match:
        raise ValueError(f"Cannot find nonuniform scalar internalField in {filepath}")
    
    n_cells = int(match.group(1))
    start = match.end()
    end = content.index('\n)', start)
    
    data_block = content[start:end]
    values = np.fromstring(data_block, dtype=np.float64, sep='\n')
    
    del content, data_block
    
    if len(values) != n_cells:
        raise ValueError(f"Expected {n_cells} values, got {len(values)} in {filepath}")
    return values


def parse_vector_field(filepath):
    """Parse OpenFOAM ASCII vector field → (N, 3) numpy array."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    match = re.search(
        r'internalField\s+nonuniform\s+List<vector>\s*\n(\d+)\s*\n\(',
        content
    )
    if not match:
        raise ValueError(f"Cannot find nonuniform vector internalField in {filepath}")
    
    n_cells = int(match.group(1))
    start = match.end()
    end = content.index('\n)', start)
    
    data_block = content[start:end]
    data_clean = data_block.replace('(', ' ').replace(')', ' ')
    values = np.fromstring(data_clean, dtype=np.float64, sep=' ')
    values = values.reshape(n_cells, 3)
    
    del content, data_block, data_clean
    return values


# =============================================================================
# STRUCTURE RECONSTRUCTION
# =============================================================================

def reconstruct_two_layer_grid(cell_centres, nz_total=76):
    """Reconstruct (ni, nj, nk) from cell centres with 2-block-layer mesh."""
    n_cells = len(cell_centres)
    nz_upper = nz_total - 1
    
    if n_cells % nz_total != 0:
        raise ValueError(
            f"Cell count {n_cells} not divisible by nz_total={nz_total}")
    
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
    
    # Split and assemble
    ground = cell_centres[:n_columns]
    upper = cell_centres[n_columns:].reshape(n_columns, nz_upper, 3)
    
    full_3d = np.empty((n_columns, nz_total, 3), dtype=np.float64)
    full_3d[:, 0, :] = ground
    full_3d[:, 1:, :] = upper
    
    del ground, upper
    
    # Verify Z monotonicity
    n_check = min(20, n_columns)
    mono_ok = sum(
        1 for col in range(n_check)
        if np.all(np.diff(full_3d[col, :, 2]) > 0)
    )
    if mono_ok < n_check * 0.9:
        raise ValueError(
            f"Z monotonicity check failed: {mono_ok}/{n_check} columns OK")
    
    # Reshape to (ni, nj, nk, 3)
    grid_3d = full_3d.reshape(nj, ni, nz_total, 3).transpose(1, 0, 2, 3)
    del full_3d
    
    return ni, nj, nz_total, grid_3d


def reorder_scalar(field_flat, n_columns, nz_total):
    """Reorder scalar from 2-block-layer to (n_columns, nz)."""
    nz_upper = nz_total - 1
    result = np.empty((n_columns, nz_total), dtype=field_flat.dtype)
    result[:, 0] = field_flat[:n_columns]
    result[:, 1:] = field_flat[n_columns:].reshape(n_columns, nz_upper)
    return result


def reorder_vector(field_flat, n_columns, nz_total):
    """Reorder vector from 2-block-layer to (n_columns, nz, 3)."""
    nz_upper = nz_total - 1
    result = np.empty((n_columns, nz_total, 3), dtype=field_flat.dtype)
    result[:, 0, :] = field_flat[:n_columns]
    result[:, 1:, :] = field_flat[n_columns:].reshape(n_columns, nz_upper, 3)
    return result


# =============================================================================
# CROP INDICES
# =============================================================================

def compute_crop_indices(ni, nj, nk, z_col, aoi_cell_frac=0.0835, z_max_m=500.0):
    """Compute crop index ranges."""
    margin = int(np.round(aoi_cell_frac * ni))
    i_start, i_end = margin, ni - margin
    j_start, j_end = margin, nj - margin
    
    z_ground = z_col[0]
    z_agl = z_col - z_ground
    k_end = min(np.searchsorted(z_agl, z_max_m) + 1, nk)
    
    return i_start, i_end, j_start, j_end, k_end


# =============================================================================
# SURFACE MAP LOADING
# =============================================================================

def load_surface_maps(case_path, X_surf, Y_surf):
    """Load DEM and roughness from maps/ NPZ files, interpolated to cell centres."""
    maps_dir = os.path.join(case_path, 'maps')
    dem = None
    roughness = None
    
    query_points = np.column_stack([X_surf.ravel(), Y_surf.ravel()])
    
    terrain_npz = os.path.join(maps_dir, 'terrain_map.npz')
    roughness_npz = os.path.join(maps_dir, 'roughness_map.npz')
    
    if os.path.exists(terrain_npz):
        from scipy.interpolate import griddata
        tdata = np.load(terrain_npz)
        valid = ~np.isnan(tdata['elevation'])
        pts = np.column_stack([tdata['x'][valid].ravel(), tdata['y'][valid].ravel()])
        vals = tdata['elevation'][valid].ravel()
        
        dem = griddata(pts, vals, query_points, method='linear').reshape(X_surf.shape)
        
        if np.isnan(dem).any():
            dem_nn = griddata(pts, vals, query_points, method='nearest').reshape(X_surf.shape)
            dem[np.isnan(dem)] = dem_nn[np.isnan(dem)]
        
        del tdata, pts, vals
    
    if os.path.exists(roughness_npz):
        from scipy.interpolate import griddata
        rdata = np.load(roughness_npz)
        valid = ~np.isnan(rdata['z0'])
        pts = np.column_stack([rdata['x'][valid].ravel(), rdata['y'][valid].ravel()])
        vals = rdata['z0'][valid].ravel()
        
        roughness = griddata(pts, vals, query_points, method='nearest').reshape(X_surf.shape)
        del rdata, pts, vals
    
    return dem, roughness


# =============================================================================
# ZARR WRITER
# =============================================================================

def write_zarr(output_path, data_dict, metadata):
    """Write cropped data to Zarr via xarray."""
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
    
    # Compute size
    total_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fns in os.walk(output_path) for f in fns
    )
    ds.close()
    return total_size


# =============================================================================
# METADATA LOADING
# =============================================================================

def load_pipeline_metadata(case_path):
    """Load pipeline_metadata.json and location.json."""
    meta = {}
    for search in [case_path, os.path.dirname(os.path.abspath(case_path))]:
        for fname in ['pipeline_metadata.json', 'location.json']:
            fpath = os.path.join(search, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    meta[fname.replace('.json', '')] = json.load(f)
    return meta


def build_metadata(case_path, case_name, crop_info, convergence, raw_meta):
    """Build standardized metadata dict for Zarr .zattrs."""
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
    
    # Add per-field residuals
    for field, res in convergence.get('residuals', {}).items():
        metadata[f'residual_{field}'] = float(res)
    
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
    
    if 'location' in raw_meta:
        metadata['center_lat'] = raw_meta['location'].get('center_lat', -999)
        metadata['center_lon'] = raw_meta['location'].get('center_lon', -999)
    
    return metadata


# =============================================================================
# SINGLE CASE PROCESSOR
# =============================================================================

def process_single_case(case_path, output_dir, nz_total=76, z_max_m=500.0,
                        aoi_cell_frac=0.0835, logger=None):
    """
    Process one OpenFOAM case to cropped Zarr.
    
    Returns a dict with case info for case_index.csv, or None on failure.
    """
    case_name = os.path.basename(os.path.abspath(case_path))
    zarr_path = os.path.join(output_dir, 'data', f'{case_name}.zarr')
    t_start = time.time()
    
    # Skip if already processed
    if os.path.exists(zarr_path):
        if logger:
            logger.info(f"  SKIP (already exists): {case_name}")
        return {'case_id': case_name, 'status': 'skipped', 'reason': 'already_exists'}
    
    if logger:
        logger.info(f"  Processing: {case_name}")
    
    # --- Find latest time ---
    time_dirs = []
    for d in os.listdir(case_path):
        try:
            t = float(d)
            if os.path.isdir(os.path.join(case_path, d)):
                time_dirs.append((t, d))
        except ValueError:
            continue
    
    if not time_dirs:
        return {'case_id': case_name, 'status': 'failed', 'reason': 'no_time_directories'}
    
    time_dirs.sort()
    latest_time = time_dirs[-1][1]
    time_path = os.path.join(case_path, latest_time)
    
    # --- Check cell centres exist ---
    if not os.path.exists(os.path.join(time_path, 'Cx')):
        return {'case_id': case_name, 'status': 'failed',
                'reason': f'no_cell_centres_in_{latest_time}'}
    
    # --- Check required fields exist ---
    for field in ['p', 'U', 'k']:
        if not os.path.exists(os.path.join(time_path, field)):
            return {'case_id': case_name, 'status': 'failed',
                    'reason': f'missing_field_{field}'}
    
    # --- Convergence check ---
    convergence = parse_log_simpleFoam(case_path)
    
    # --- Read cell centres ---
    cx = parse_scalar_field(os.path.join(time_path, 'Cx'))
    cy = parse_scalar_field(os.path.join(time_path, 'Cy'))
    cz = parse_scalar_field(os.path.join(time_path, 'Cz'))
    cell_centres = np.column_stack([cx, cy, cz])
    del cx, cy, cz
    
    # --- Reconstruct structure ---
    ni, nj, nk, grid_coords = reconstruct_two_layer_grid(cell_centres, nz_total)
    del cell_centres
    n_columns = ni * nj
    
    # --- Crop indices ---
    mid_i, mid_j = ni // 2, nj // 2
    z_sample = grid_coords[mid_i, mid_j, :, 2]
    i_start, i_end, j_start, j_end, k_end = compute_crop_indices(
        ni, nj, nk, z_sample, aoi_cell_frac, z_max_m
    )
    
    # --- Crop coordinates ---
    X = grid_coords[i_start:i_end, j_start:j_end, :k_end, 0].copy()
    Y = grid_coords[i_start:i_end, j_start:j_end, :k_end, 1].copy()
    Z = grid_coords[i_start:i_end, j_start:j_end, :k_end, 2].copy()
    X_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 0].copy()
    Y_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 1].copy()
    del grid_coords
    
    # --- Surface maps ---
    dem, roughness = load_surface_maps(case_path, X_surf, Y_surf)
    if dem is None:
        dem = Z[:, :, 0].copy()
    
    h_agl = Z - dem[:, :, np.newaxis]
    del X_surf, Y_surf
    
    # --- Build data dict ---
    data_dict = {'X': X, 'Y': Y, 'Z': Z, 'dem': dem, 'h_agl': h_agl}
    if roughness is not None:
        data_dict['roughness'] = roughness
    del X, Y, Z, dem, h_agl, roughness
    
    # --- Read and crop fields ---
    def read_crop_scalar(name):
        raw = parse_scalar_field(os.path.join(time_path, name))
        reordered = reorder_scalar(raw, n_columns, nk)
        shaped = reordered.reshape(nj, ni, nk).transpose(1, 0, 2)
        return shaped[i_start:i_end, j_start:j_end, :k_end].copy()
    
    def read_crop_vector(name):
        raw = parse_vector_field(os.path.join(time_path, name))
        reordered = reorder_vector(raw, n_columns, nk)
        shaped = reordered.reshape(nj, ni, nk, 3).transpose(1, 0, 2, 3)
        for i, comp in enumerate(['x', 'y', 'z']):
            data_dict[f'{name}{comp}'] = shaped[i_start:i_end, j_start:j_end, :k_end, i].copy()
    
    data_dict['p'] = read_crop_scalar('p')
    read_crop_vector('U')
    data_dict['k'] = read_crop_scalar('k')
    
    for turb in ['epsilon', 'omega']:
        if os.path.exists(os.path.join(time_path, turb)):
            data_dict[turb] = read_crop_scalar(turb)
            break
    
    # --- Metadata ---
    raw_meta = load_pipeline_metadata(case_path)
    crop_info = {
        'indices': (i_start, i_end, j_start, j_end, k_end),
        'ni_full': ni, 'nj_full': nj, 'nk_full': nk,
        'z_max_m': z_max_m,
    }
    metadata = build_metadata(case_path, case_name, crop_info, convergence, raw_meta)
    
    # --- Write Zarr ---
    os.makedirs(os.path.dirname(zarr_path), exist_ok=True)
    file_size = write_zarr(zarr_path, data_dict, metadata)
    
    elapsed = time.time() - t_start
    
    if logger:
        logger.info(f"    ✓ {file_size/1024**2:.1f} MB, {elapsed:.1f}s, "
                     f"grid=({i_end-i_start}×{j_end-j_start}×{k_end}), "
                     f"converged={convergence.get('converged', '?')}")
    
    # --- Return index row ---
    index_row = {
        'case_id': case_name,
        'status': 'success',
        'grid_ni': i_end - i_start,
        'grid_nj': j_end - j_start,
        'grid_nk': k_end,
        'file_size_mb': round(file_size / 1024**2, 1),
        'processing_time_s': round(elapsed, 1),
        'converged': convergence.get('converged', False),
        'iterations': convergence.get('iterations', -1),
        'max_residual': max(convergence.get('residuals', {0: -1}).values()),
        'center_lat': metadata.get('center_lat', -999),
        'center_lon': metadata.get('center_lon', -999),
        'rotation_deg': metadata.get('rotation_deg', -999),
        'utm_epsg': metadata.get('utm_epsg', 'unknown'),
        'terrain_elev_min': metadata.get('terrain_elev_min', -999),
        'terrain_elev_max': metadata.get('terrain_elev_max', -999),
        'terrain_elev_mean': metadata.get('terrain_elev_mean', -999),
    }
    
    # Add per-field residuals
    for field, res in convergence.get('residuals', {}).items():
        index_row[f'residual_{field}'] = res
    
    return index_row


# =============================================================================
# CASE DISCOVERY
# =============================================================================

def discover_cases(cases_dir):
    """
    Find all valid OpenFOAM cases in a flat directory.
    A valid case has: constant/polyMesh/ and at least one numeric time directory.
    """
    cases = []
    for entry in sorted(os.listdir(cases_dir)):
        case_path = os.path.join(cases_dir, entry)
        if not os.path.isdir(case_path):
            continue
        
        # Check for polyMesh
        polymesh = os.path.join(case_path, 'constant', 'polyMesh')
        if not os.path.isdir(polymesh):
            continue
        
        # Check for at least one time directory
        has_time = False
        for sub in os.listdir(case_path):
            try:
                float(sub)
                if os.path.isdir(os.path.join(case_path, sub)):
                    has_time = True
                    break
            except ValueError:
                continue
        
        if has_time:
            cases.append(case_path)
    
    return cases


# =============================================================================
# CASE INDEX CSV WRITER
# =============================================================================

def write_case_index(output_dir, results):
    """Write case_index.csv from processing results."""
    if not results:
        return
    
    csv_path = os.path.join(output_dir, 'metadata', 'case_index.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    # Collect all possible columns
    all_keys = set()
    for r in results:
        all_keys.update(r.keys())
    
    # Order columns sensibly
    priority = [
        'case_id', 'status', 'reason', 'converged', 'iterations', 'max_residual',
        'grid_ni', 'grid_nj', 'grid_nk', 'file_size_mb', 'processing_time_s',
        'center_lat', 'center_lon', 'rotation_deg', 'utm_epsg',
        'terrain_elev_min', 'terrain_elev_max', 'terrain_elev_mean',
    ]
    columns = [k for k in priority if k in all_keys]
    remaining = sorted(all_keys - set(columns))
    columns.extend(remaining)
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    
    return csv_path


def write_dataset_summary(output_dir, results):
    """Write dataset_summary.json with aggregate statistics."""
    successful = [r for r in results if r.get('status') == 'success']
    failed = [r for r in results if r.get('status') == 'failed']
    skipped = [r for r in results if r.get('status') == 'skipped']
    
    converged = [r for r in successful if r.get('converged')]
    
    summary = {
        'generated': datetime.now().isoformat(),
        'total_cases_found': len(results),
        'successful': len(successful),
        'failed': len(failed),
        'skipped': len(skipped),
        'converged': len(converged),
        'not_converged': len(successful) - len(converged),
        'total_size_gb': round(sum(r.get('file_size_mb', 0) for r in successful) / 1024, 2),
        'grid_dimensions': {},
        'failure_reasons': {},
    }
    
    if successful:
        dims = set((int(r['grid_ni']), int(r['grid_nj']), int(r['grid_nk'])) for r in successful)
        summary['grid_dimensions'] = {
            'unique_grids': [list(d) for d in dims],
            'uniform': len(dims) == 1,
        }
        summary['avg_processing_time_s'] = round(
            np.mean([r['processing_time_s'] for r in successful]), 1
        )
    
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
              aoi_cell_frac=0.0835, dry_run=False):
    """
    Process all OpenFOAM cases in cases_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logging(output_dir)
    
    logger.info("=" * 60)
    logger.info("Batch Post-Processor: OpenFOAM → Zarr Dataset")
    logger.info("=" * 60)
    logger.info(f"Cases directory: {cases_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Settings: nz={nz_total}, z_max={z_max_m}m, aoi_frac={aoi_cell_frac}")
    
    # --- Discover cases ---
    cases = discover_cases(cases_dir)
    logger.info(f"\nFound {len(cases)} cases")
    
    if dry_run:
        logger.info("\n--- DRY RUN ---")
        for c in cases:
            name = os.path.basename(c)
            zarr_exists = os.path.exists(
                os.path.join(output_dir, 'data', f'{name}.zarr'))
            status = "SKIP (exists)" if zarr_exists else "WOULD PROCESS"
            logger.info(f"  {status}: {name}")
        
        to_process = sum(
            1 for c in cases
            if not os.path.exists(
                os.path.join(output_dir, 'data',
                             f'{os.path.basename(c)}.zarr'))
        )
        logger.info(f"\n{to_process} cases to process, "
                     f"{len(cases) - to_process} already done")
        return
    
    # --- Process cases ---
    results = []
    t_batch_start = time.time()
    
    for idx, case_path in enumerate(cases):
        logger.info(f"\n[{idx+1}/{len(cases)}]")
        
        try:
            result = process_single_case(
                case_path, output_dir,
                nz_total=nz_total, z_max_m=z_max_m,
                aoi_cell_frac=aoi_cell_frac, logger=logger
            )
            results.append(result)
            
        except Exception as e:
            case_name = os.path.basename(case_path)
            logger.error(f"    ✗ FAILED: {e}")
            logger.debug(traceback.format_exc())
            results.append({
                'case_id': case_name,
                'status': 'failed',
                'reason': str(e)[:200],
            })
    
    # --- Write index and summary ---
    logger.info("\n" + "=" * 60)
    logger.info("Writing case index and summary...")
    
    csv_path = write_case_index(output_dir, results)
    summary = write_dataset_summary(output_dir, results)
    
    elapsed_total = time.time() - t_batch_start
    
    logger.info(f"\n{'=' * 60}")
    logger.info(f"BATCH COMPLETE")
    logger.info(f"{'=' * 60}")
    logger.info(f"  Total time: {elapsed_total/60:.1f} minutes")
    logger.info(f"  Successful: {summary['successful']}")
    logger.info(f"  Failed:     {summary['failed']}")
    logger.info(f"  Skipped:    {summary['skipped']}")
    logger.info(f"  Converged:  {summary['converged']}")
    logger.info(f"  Total size: {summary['total_size_gb']:.2f} GB")
    if summary.get('grid_dimensions', {}).get('uniform'):
        logger.info(f"  Grid:       uniform {summary['grid_dimensions']['unique_grids'][0]}")
    else:
        logger.info(f"  Grid:       MIXED dimensions (check case_index.csv)")
    if summary.get('failure_reasons'):
        logger.info(f"  Failures:   {summary['failure_reasons']}")
    logger.info(f"\n  case_index.csv: {csv_path}")
    logger.info(f"  dataset_summary.json: {os.path.join(output_dir, 'metadata', 'dataset_summary.json')}")
    logger.info(f"  Log: {os.path.join(output_dir, 'batch_processing.log')}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Batch convert OpenFOAM terrain cases to Zarr dataset'
    )
    parser.add_argument('cases_dir',
                        help='Directory containing OpenFOAM cases')
    parser.add_argument('--output', '-o', required=True,
                        help='Output dataset directory')
    parser.add_argument('--z-max', type=float, default=500.0,
                        help='Max height AGL (default: 500m)')
    parser.add_argument('--nz', type=int, default=76,
                        help='Total vertical cells (default: 76)')
    parser.add_argument('--aoi-cell-frac', type=float, default=0.0835,
                        help='Outer grading cell fraction (default: 0.0835)')
    parser.add_argument('--dry-run', action='store_true',
                        help='List cases without processing')
    
    args = parser.parse_args()
    
    run_batch(
        cases_dir=args.cases_dir,
        output_dir=args.output,
        nz_total=args.nz,
        z_max_m=args.z_max,
        aoi_cell_frac=args.aoi_cell_frac,
        dry_run=args.dry_run,
    )