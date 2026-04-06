"""
Phase 1 Prototype v2: OpenFOAM → Zarr converter
=================================================
Fixed for terrain-following mesh with 2 block layers:
  - Layer 1: terrain-normal ground cells (1 cell thick, 128164 blocks)
  - Layer 2: upper cells (75 cells thick, 128164 blocks)

Cell ordering in OpenFOAM after blockMesh:
  Cells are ordered block-by-block. Since blocks are listed as:
  - First all 128,164 ground-layer blocks (each 1×1×1)
  - Then all 128,164 upper-layer blocks (each 1×1×75)
  
  The flat cell array is:
  [ground_col0, ground_col1, ..., ground_col128163,
   upper_col0_k0, upper_col0_k1, ..., upper_col0_k74,
   upper_col1_k0, ..., upper_col128163_k74]

Requirements:
    pip install numpy xarray zarr numcodecs

Usage:
    python prototype_v2.py /path/to/case
    python prototype_v2.py /path/to/case --output ./processed/ --z-max 500
"""

import os
import sys
import re
import json
import time
import numpy as np
import xarray as xr
import zarr


# =============================================================================
# 1. ASCII FIELD PARSERS
# =============================================================================

def parse_scalar_field(filepath):
    """Parse OpenFOAM ASCII scalar field → 1D numpy array."""
    print(f"  Reading scalar: {filepath}")
    t0 = time.time()
    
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
    
    assert len(values) == n_cells, f"Expected {n_cells}, got {len(values)}"
    print(f"    → {n_cells:,} cells, {time.time()-t0:.1f}s")
    return values


def parse_vector_field(filepath):
    """Parse OpenFOAM ASCII vector field → (N, 3) numpy array."""
    print(f"  Reading vector: {filepath}")
    t0 = time.time()
    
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
    
    # Remove parentheses: "(vx vy vz)" → "vx vy vz"
    data_clean = data_block.replace('(', ' ').replace(')', ' ')
    
    # Parse all numbers at once
    values = np.fromstring(data_clean, dtype=np.float64, sep=' ')
    values = values.reshape(n_cells, 3)
    
    del content, data_block, data_clean
    
    print(f"    → {n_cells:,} cells × 3, {time.time()-t0:.1f}s")
    return values


# =============================================================================
# 2. STRUCTURE RECONSTRUCTION FOR 2-BLOCK-LAYER MESH
# =============================================================================

def reconstruct_two_layer_grid(cell_centres, nz_total=76):
    """
    Reconstruct (ni, nj, nk) structure from cell centres, knowing that:
    - The mesh has 2 vertical block layers
    - Layer 1: ground cells, 1 cell per column (n_columns blocks of 1×1×1)
    - Layer 2: upper cells, (nz_total-1) cells per column (n_columns blocks of 1×1×(nz-1))
    
    Cell ordering in the flat array:
    [ground_0, ground_1, ..., ground_{n-1},
     upper_0_k0, upper_0_k1, ..., upper_0_k{nz-2},
     upper_1_k0, ..., upper_{n-1}_k{nz-2}]
    
    Returns: ni, nj, nk, and the reordered cell centres as (ni, nj, nk, 3)
    """
    n_cells = len(cell_centres)
    nz_upper = nz_total - 1  # cells in upper block layer per column
    
    # n_cells = n_columns * 1 + n_columns * nz_upper = n_columns * nz_total
    assert n_cells % nz_total == 0, \
        f"Cell count {n_cells} not divisible by nz_total={nz_total}"
    
    n_columns = n_cells // nz_total
    
    # Determine ni, nj from n_columns
    side = int(np.round(np.sqrt(n_columns)))
    if side * side == n_columns:
        ni, nj = side, side
    else:
        # Try nearby factors
        found = False
        for delta in range(100):
            for s in [side + delta, side - delta]:
                if s > 0 and n_columns % s == 0:
                    ni = s
                    nj = n_columns // s
                    found = True
                    break
            if found:
                break
        if not found:
            raise ValueError(f"Cannot factorize {n_columns} columns")
    
    print(f"  Grid dimensions: {ni} × {nj} × {nz_total}")
    print(f"  Columns: {n_columns}")
    print(f"  Ground layer: {n_columns} cells (indices 0..{n_columns-1})")
    print(f"  Upper layer: {n_columns} columns × {nz_upper} cells "
          f"(indices {n_columns}..{n_cells-1})")
    
    # --- Split into ground and upper layers ---
    ground_centres = cell_centres[:n_columns]          # (n_columns, 3)
    upper_centres = cell_centres[n_columns:]            # (n_columns * nz_upper, 3)
    
    # --- Verify ground layer ---
    # Ground cells should have the lowest Z in each column
    print(f"\n  Ground layer Z range: {ground_centres[:,2].min():.1f} "
          f"to {ground_centres[:,2].max():.1f} m")
    
    # --- Verify upper layer ordering ---
    # Upper cells should be in column-major order: all k for col 0, then col 1, etc.
    upper_reshaped = upper_centres.reshape(n_columns, nz_upper, 3)
    
    # Check Z monotonicity in first few columns
    n_check = min(20, n_columns)
    mono_ok = 0
    for col in range(n_check):
        z_col = upper_reshaped[col, :, 2]
        if np.all(np.diff(z_col) > 0):
            mono_ok += 1
    
    print(f"  Upper layer Z monotonicity: {mono_ok}/{n_check} columns OK")
    
    if mono_ok < n_check * 0.9:
        print("  WARNING: Upper layer Z is not monotonically increasing!")
        print("  The block ordering may be different than expected.")
    
    # --- Assemble full 3D array ---
    # Combine ground (k=0) with upper (k=1..nz-1) per column
    # ground: (n_columns, 3) → insert as k=0
    # upper: (n_columns, nz_upper, 3)
    
    full_3d = np.empty((n_columns, nz_total, 3), dtype=np.float64)
    full_3d[:, 0, :] = ground_centres
    full_3d[:, 1:, :] = upper_reshaped
    
    del ground_centres, upper_centres, upper_reshaped
    
    # --- Verify Z ordering after assembly ---
    n_check = min(20, n_columns)
    mono_ok = 0
    for col in range(n_check):
        z_col = full_3d[col, :, 2]
        if np.all(np.diff(z_col) > 0):
            mono_ok += 1
    
    print(f"\n  Full column Z monotonicity (after assembly): {mono_ok}/{n_check} columns OK")
    
    # Print sample column
    print(f"\n  Sample column 0 Z values (first 5, last 3):")
    z_sample = full_3d[0, :, 2]
    print(f"    k=0: {z_sample[0]:.2f}")
    print(f"    k=1: {z_sample[1]:.2f}")
    print(f"    k=2: {z_sample[2]:.2f}")
    print(f"    k=3: {z_sample[3]:.2f}")
    print(f"    k=4: {z_sample[4]:.2f}")
    print(f"    ...")
    print(f"    k={nz_total-3}: {z_sample[-3]:.2f}")
    print(f"    k={nz_total-2}: {z_sample[-2]:.2f}")
    print(f"    k={nz_total-1}: {z_sample[-1]:.2f}")
    print(f"    Height AGL at top: {z_sample[-1] - z_sample[0]:.1f} m")
    
    # --- Determine i,j ordering from ground layer ---
    # Columns are stored in block order. For blockMesh with 1-cell blocks,
    # the order follows how blocks are listed in blockMeshDict.
    # Typically this is i-major (x varies fastest).
    
    ground_x = full_3d[:, 0, 0]  # x-coords of all columns at ground
    ground_y = full_3d[:, 0, 1]  # y-coords of all columns at ground
    
    # Check: does x vary fastest between consecutive columns?
    dx = np.abs(np.diff(ground_x[:5]))
    dy = np.abs(np.diff(ground_y[:5]))
    print(f"\n  Column ordering check (first 5 consecutive):")
    print(f"    Δx: {dx}")
    print(f"    Δy: {dy}")
    
    # Also check every ni-th column (should be the OTHER direction varying)
    dx_ni = np.abs(np.diff(ground_x[:ni*3:ni]))
    dy_ni = np.abs(np.diff(ground_y[:ni*3:ni]))
    print(f"    Every {ni}-th column Δx: {dx_ni[:3]}")
    print(f"    Every {ni}-th column Δy: {dy_ni[:3]}")
    
    # Reshape to (ni, nj, nk, 3)
    # Assuming i varies fastest (standard for blockMesh):
    grid_3d = full_3d.reshape(nj, ni, nz_total, 3)
    # Transpose so that index order is (i, j, k, component)
    grid_3d = grid_3d.transpose(1, 0, 2, 3)
    
    del full_3d
    
    return ni, nj, nz_total, grid_3d


def reorder_scalar(field_flat, n_columns, nz_total):
    """
    Reorder a flat scalar field from 2-block-layer ordering to (n_columns, nz) ordering.
    
    Input ordering:  [ground_0..ground_n, upper_0_k0..upper_0_k74, upper_1_k0..., ...]
    Output ordering: (n_columns, nz_total) with k=0 being ground
    """
    nz_upper = nz_total - 1
    
    ground = field_flat[:n_columns]                           # (n_columns,)
    upper = field_flat[n_columns:].reshape(n_columns, nz_upper)  # (n_columns, nz_upper)
    
    result = np.empty((n_columns, nz_total), dtype=field_flat.dtype)
    result[:, 0] = ground
    result[:, 1:] = upper
    
    return result


def reorder_vector(field_flat, n_columns, nz_total):
    """
    Reorder a flat vector field (N, 3) from 2-block-layer ordering.
    Returns (n_columns, nz_total, 3).
    """
    nz_upper = nz_total - 1
    
    ground = field_flat[:n_columns]                                      # (n_columns, 3)
    upper = field_flat[n_columns:].reshape(n_columns, nz_upper, 3)       # (n_columns, nz_upper, 3)
    
    result = np.empty((n_columns, nz_total, 3), dtype=field_flat.dtype)
    result[:, 0, :] = ground
    result[:, 1:, :] = upper
    
    return result


# =============================================================================
# 3. CROP TO AOI
# =============================================================================

def compute_crop_indices(ni, nj, nk, z_col_sample, aoi_cell_frac=0.0835, z_max_m=500.0):
    """
    Compute crop indices.
    
    Horizontal: skip the outer grading cells (aoi_cell_frac of cells on each side).
    Vertical: find k where height AGL ≈ z_max_m.
    """
    margin = int(np.round(aoi_cell_frac * ni))
    i_start, i_end = margin, ni - margin
    j_start, j_end = margin, nj - margin
    
    # Vertical: z_col_sample is Z values for one column, shape (nk,)
    z_ground = z_col_sample[0]
    z_agl = z_col_sample - z_ground
    
    k_end = np.searchsorted(z_agl, z_max_m)
    k_end = min(k_end + 1, nk)  # include the cell crossing z_max
    
    ni_crop = i_end - i_start
    nj_crop = j_end - j_start
    nk_crop = k_end
    
    print(f"  Horizontal crop: i=[{i_start}:{i_end}], j=[{j_start}:{j_end}]")
    print(f"  → {ni_crop} × {nj_crop} cells ({ni_crop * 30:.0f}m × {nj_crop * 30:.0f}m approx)")
    print(f"  Vertical crop: k=[0:{k_end}] → {z_agl[k_end-1]:.1f}m AGL "
          f"({z_col_sample[k_end-1]:.1f}m MSL)")
    print(f"  Cropped grid: {ni_crop} × {nj_crop} × {nk_crop}")
    
    total_orig = ni * nj * nk
    total_crop = ni_crop * nj_crop * nk_crop
    print(f"  Cells: {total_crop:,} / {total_orig:,} ({100*total_crop/total_orig:.1f}%)")
    
    return i_start, i_end, j_start, j_end, k_end


# =============================================================================
# 4. ZARR WRITER
# =============================================================================

def write_zarr(output_path, data_dict, metadata):
    """
    Write cropped data to Zarr via xarray.
    
    data_dict keys: 'X', 'Y', 'Z' (3D coords), 'Ux', 'Uy', 'Uz', 'p', 'k', 
                    'epsilon'/'omega' (3D fields), 'dem' (2D)
    """
    print(f"\n  Writing Zarr: {output_path}")
    
    data_vars = {}
    encoding = {}
    
    for name, arr in data_dict.items():
        if arr.ndim == 3:
            dims = ['ni', 'nj', 'nk']
        elif arr.ndim == 2:
            dims = ['ni', 'nj']
        else:
            raise ValueError(f"Unexpected ndim={arr.ndim} for {name}")
        
        # Coords as float64, fields as float32
        if name in ('X', 'Y', 'Z'):
            dtype = 'float64'
        else:
            dtype = 'float32'
            arr = arr.astype(np.float32)
        
        data_vars[name] = (dims, arr)
        encoding[name] = {'dtype': dtype}
    
    ds = xr.Dataset(data_vars=data_vars, attrs=metadata)
    ds.to_zarr(output_path, mode='w', encoding=encoding, zarr_format=2)
    
    # Verify
    ds_check = xr.open_zarr(output_path)
    print(f"  ✓ Dims: {dict(ds_check.dims)}")
    print(f"  ✓ Variables: {list(ds_check.data_vars)}")
    
    total_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fns in os.walk(output_path)
        for f in fns
    )
    print(f"  ✓ Size: {total_size / 1024**2:.1f} MB")
    
    ds_check.close()
    return ds


# =============================================================================
# 5. MAIN PIPELINE
# =============================================================================

def find_latest_time(case_path):
    """Find the latest numerical time directory."""
    times = []
    for d in os.listdir(case_path):
        try:
            t = float(d)
            if os.path.isdir(os.path.join(case_path, d)):
                times.append((t, d))
        except ValueError:
            continue
    if not times:
        raise FileNotFoundError(f"No time directories in {case_path}")
    times.sort()
    return times[-1][1]


def load_pipeline_metadata(case_path):
    """Load metadata from pipeline_metadata.json and location.json."""
    meta = {}
    for search in [case_path, os.path.dirname(os.path.abspath(case_path)),
                   os.path.join(os.path.dirname(os.path.abspath(case_path)), '..')]:
        for fname in ['pipeline_metadata.json', 'location.json']:
            fpath = os.path.join(search, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    meta[fname.replace('.json', '')] = json.load(f)
    return meta


def run_pipeline(case_path, output_dir=None, z_max_m=500.0, nz_total=76,
                 aoi_cell_frac=0.0835):
    """
    Main pipeline: OpenFOAM case → cropped Zarr.
    """
    print("=" * 60)
    print("OpenFOAM → Zarr Post-Processing Pipeline (v2)")
    print("=" * 60)
    print(f"Case: {os.path.abspath(case_path)}")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(case_path)), 'processed')
    os.makedirs(output_dir, exist_ok=True)
    
    latest_time = find_latest_time(case_path)
    time_path = os.path.join(case_path, latest_time)
    print(f"Time: {latest_time}")
    
    # ------------------------------------------------------------------
    # STEP 1: Read cell centres
    # ------------------------------------------------------------------
    print("\n[1/6] Reading cell centres...")
    
    cx_path = os.path.join(time_path, 'Cx')
    if not os.path.exists(cx_path):
        print(f"  ✗ Cell centres not found at {cx_path}")
        print(f"  Run: postProcess -func writeCellCentres -time {latest_time}")
        sys.exit(1)
    
    cx = parse_scalar_field(os.path.join(time_path, 'Cx'))
    cy = parse_scalar_field(os.path.join(time_path, 'Cy'))
    cz = parse_scalar_field(os.path.join(time_path, 'Cz'))
    
    cell_centres = np.column_stack([cx, cy, cz])
    del cx, cy, cz
    
    n_cells = len(cell_centres)
    print(f"  Total cells: {n_cells:,}")
    
    # ------------------------------------------------------------------
    # STEP 2: Reconstruct 3D structure
    # ------------------------------------------------------------------
    print("\n[2/6] Reconstructing 3D structure...")
    
    ni, nj, nk, grid_coords = reconstruct_two_layer_grid(cell_centres, nz_total)
    # grid_coords shape: (ni, nj, nk, 3)
    
    del cell_centres  # free ~225 MB
    
    n_columns = ni * nj
    
    # ------------------------------------------------------------------
    # STEP 3: Compute crop indices
    # ------------------------------------------------------------------
    print("\n[3/6] Computing crop indices...")
    
    # Use central column for vertical height reference
    mid_i, mid_j = ni // 2, nj // 2
    z_sample = grid_coords[mid_i, mid_j, :, 2]
    
    i_start, i_end, j_start, j_end, k_end = compute_crop_indices(
        ni, nj, nk, z_sample, aoi_cell_frac, z_max_m
    )
    
    # ------------------------------------------------------------------
    # STEP 4: Crop coordinates and load surface maps
    # ------------------------------------------------------------------
    print("\n[4/6] Cropping coordinates + loading surface maps...")
    
    X = grid_coords[i_start:i_end, j_start:j_end, :k_end, 0].copy()
    Y = grid_coords[i_start:i_end, j_start:j_end, :k_end, 1].copy()
    Z = grid_coords[i_start:i_end, j_start:j_end, :k_end, 2].copy()
    
    # Surface cell centre positions (for interpolating maps onto)
    X_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 0].copy()
    Y_surf = grid_coords[i_start:i_end, j_start:j_end, 0, 1].copy()
    
    del grid_coords  # free the big array
    
    # --- Load DEM and roughness from maps/ NPZ files ---
    maps_dir = os.path.join(case_path, 'maps')
    
    dem = None
    roughness = None
    
    terrain_npz = os.path.join(maps_dir, 'terrain_map.npz')
    roughness_npz = os.path.join(maps_dir, 'roughness_map.npz')
    
    if os.path.exists(terrain_npz) or os.path.exists(roughness_npz):
        from scipy.interpolate import RegularGridInterpolator
    
    if os.path.exists(terrain_npz):
        print(f"  Loading DEM from {terrain_npz}")
        tdata = np.load(terrain_npz)
        map_x = tdata['x']   # (361, 361)
        map_y = tdata['y']
        map_elev = tdata['elevation']
        
        # Build interpolator from the map grid to the CFD cell centres
        # Map x,y are on a regular rotated grid; extract unique axes
        # Since the map is on a rotated grid (not axis-aligned), use scattered interpolation
        from scipy.interpolate import griddata
        
        # Flatten map points (skip NaNs)
        valid = ~np.isnan(map_elev)
        map_points = np.column_stack([map_x[valid].ravel(), map_y[valid].ravel()])
        map_values = map_elev[valid].ravel()
        
        # Interpolate to cropped cell centres
        query_points = np.column_stack([X_surf.ravel(), Y_surf.ravel()])
        dem_interp = griddata(map_points, map_values, query_points, method='linear')
        dem = dem_interp.reshape(X_surf.shape)
        
        n_nan = np.isnan(dem).sum()
        if n_nan > 0:
            print(f"    WARNING: {n_nan} NaN values in interpolated DEM (edge cells)")
            # Fill NaNs with nearest
            dem_nearest = griddata(map_points, map_values, query_points, method='nearest')
            dem[np.isnan(dem)] = dem_nearest.reshape(X_surf.shape)[np.isnan(dem)]
        
        print(f"    DEM range: {dem.min():.1f} to {dem.max():.1f} m")
        del tdata, map_x, map_y, map_elev, map_points, map_values
    
    if os.path.exists(roughness_npz):
        print(f"  Loading roughness from {roughness_npz}")
        rdata = np.load(roughness_npz)
        map_x = rdata['x']
        map_y = rdata['y']
        map_z0 = rdata['z0']
        
        from scipy.interpolate import griddata
        
        valid = ~np.isnan(map_z0)
        map_points = np.column_stack([map_x[valid].ravel(), map_y[valid].ravel()])
        map_values = map_z0[valid].ravel()
        
        query_points = np.column_stack([X_surf.ravel(), Y_surf.ravel()])
        z0_interp = griddata(map_points, map_values, query_points, method='nearest')
        roughness = z0_interp.reshape(X_surf.shape)
        
        print(f"    Roughness z0 range: {roughness.min():.4f} to {roughness.max():.4f} m")
        del rdata, map_x, map_y, map_z0, map_points, map_values
    
    # Fallback: if no terrain_map.npz, use CFD ground layer
    if dem is None:
        print("  No terrain_map.npz found, using CFD ground cell centres as DEM")
        dem = Z[:, :, 0].copy()
    
    # Height above ground
    h_agl = Z - dem[:, :, np.newaxis]
    
    del X_surf, Y_surf
    
    print(f"  X range: {X.min():.1f} to {X.max():.1f}")
    print(f"  Y range: {Y.min():.1f} to {Y.max():.1f}")
    print(f"  Z range: {Z.min():.1f} to {Z.max():.1f}")
    print(f"  DEM range: {dem.min():.1f} to {dem.max():.1f}")
    print(f"  h_AGL range: {h_agl.min():.1f} to {h_agl.max():.1f}")
    
    # ------------------------------------------------------------------
    # STEP 5: Read and crop flow fields
    # ------------------------------------------------------------------
    print("\n[5/6] Reading and cropping flow fields...")
    
    data_dict = {
        'X': X, 'Y': Y, 'Z': Z,
        'dem': dem, 'h_agl': h_agl,
    }
    if roughness is not None:
        data_dict['roughness'] = roughness
    
    del X, Y, Z, dem, h_agl
    if roughness is not None:
        del roughness
    
    # Helper: read scalar, reorder, reshape to (ni,nj,nk), crop
    def read_crop_scalar(name):
        raw = parse_scalar_field(os.path.join(time_path, name))
        reordered = reorder_scalar(raw, n_columns, nk)      # (n_columns, nk)
        shaped = reordered.reshape(nj, ni, nk).transpose(1, 0, 2)  # (ni, nj, nk)
        cropped = shaped[i_start:i_end, j_start:j_end, :k_end].copy()
        del raw, reordered, shaped
        return cropped
    
    def read_crop_vector(name):
        raw = parse_vector_field(os.path.join(time_path, name))
        reordered = reorder_vector(raw, n_columns, nk)       # (n_columns, nk, 3)
        shaped = reordered.reshape(nj, ni, nk, 3).transpose(1, 0, 2, 3)  # (ni, nj, nk, 3)
        del raw, reordered
        # Split into components and crop
        for i, comp in enumerate(['x', 'y', 'z']):
            var_name = f"{name}{comp}"
            data_dict[var_name] = shaped[i_start:i_end, j_start:j_end, :k_end, i].copy()
        del shaped
    
    # Pressure
    data_dict['p'] = read_crop_scalar('p')
    
    # Velocity (splits into Ux, Uy, Uz)
    read_crop_vector('U')
    
    # TKE
    data_dict['k'] = read_crop_scalar('k')
    
    # Dissipation
    for turb in ['epsilon', 'omega']:
        if os.path.exists(os.path.join(time_path, turb)):
            data_dict[turb] = read_crop_scalar(turb)
            break
    
    # Print summary
    print("\n  Cropped fields:")
    for name, arr in data_dict.items():
        print(f"    {name:12s} {str(arr.shape):20s} "
              f"min={arr.min():.4f}  max={arr.max():.4f}")
    
    # ------------------------------------------------------------------
    # STEP 6: Write Zarr
    # ------------------------------------------------------------------
    print("\n[6/6] Writing Zarr...")
    
    # Metadata
    raw_meta = load_pipeline_metadata(case_path)
    case_name = os.path.basename(os.path.abspath(case_path))
    
    metadata = {
        'case_id': case_name,
        'grid_ni': int(i_end - i_start),
        'grid_nj': int(j_end - j_start),
        'grid_nk': int(k_end),
        'grid_ni_full': int(ni),
        'grid_nj_full': int(nj),
        'grid_nk_full': int(nk),
        'crop_i_start': int(i_start),
        'crop_i_end': int(i_end),
        'crop_j_start': int(j_start),
        'crop_j_end': int(j_end),
        'crop_k_end': int(k_end),
        'crop_z_max_m': float(z_max_m),
        'aoi_cell_fraction': float(aoi_cell_frac),
        'reference_velocity_ms': 10.0,
        'reference_height_m': 100.0,
        'stability': 'neutral',
        'solver': 'simpleFoam',
        'scaling_note': (
            'Simulations use 10 m/s at 100 m reference height. '
            'For other velocities: U_real = U_dataset * (V_ref / 10). '
            'Valid for neutral, incompressible RANS.'
        ),
        'coordinate_note': (
            'X/Y are UTM coordinates. Z is elevation above MSL. '
            'h_agl = height above ground level = Z[i,j,k] - dem[i,j]. '
            'Also stored as the h_agl variable.'
        ),
    }
    
    # Add pipeline metadata if found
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
    
    zarr_path = os.path.join(output_dir, f"{case_name}.zarr")
    ds = write_zarr(zarr_path, data_dict, metadata)
    
    print(f"\n{'=' * 60}")
    print(f"✓ Done! Output: {zarr_path}")
    print(f"{'=' * 60}")
    
    return ds


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert OpenFOAM terrain case to cropped Zarr (v2)'
    )
    parser.add_argument('case_path', help='Path to reconstructed OpenFOAM case')
    parser.add_argument('--output', '-o', default=None,
                        help='Output directory (default: ../processed/)')
    parser.add_argument('--z-max', type=float, default=500.0,
                        help='Max height AGL in meters (default: 500)')
    parser.add_argument('--nz', type=int, default=76,
                        help='Total vertical cells (default: 76)')
    parser.add_argument('--aoi-cell-frac', type=float, default=0.0835,
                        help='Fraction of cells that are outer grading (default: 0.0835)')
    
    args = parser.parse_args()
    
    run_pipeline(
        case_path=args.case_path,
        output_dir=args.output,
        z_max_m=args.z_max,
        nz_total=args.nz,
        aoi_cell_frac=args.aoi_cell_frac,
    )