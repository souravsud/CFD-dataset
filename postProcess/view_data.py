"""
Dataset Viewer: Inspect cropped Zarr wind-terrain data
=======================================================
Generates diagnostic plots for verifying the post-processed data.

Usage:
    python view_dataset.py /path/to/case.zarr
    python view_dataset.py /path/to/case.zarr --output ./plots/
    python view_dataset.py /path/to/case.zarr --k-index 10  # 10th cell above ground
"""

import os
import sys
import argparse
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable


def load_dataset(zarr_path):
    """Load Zarr dataset and print summary."""
    ds = xr.open_zarr(zarr_path)
    
    print(f"Dataset: {zarr_path}")
    print(f"  Grid: {ds.sizes['ni']} × {ds.sizes['nj']} × {ds.sizes['nk']}")
    print(f"  Variables: {list(ds.data_vars)}")
    
    if 'case_id' in ds.attrs:
        print(f"  Case: {ds.attrs['case_id']}")
    if 'utm_epsg' in ds.attrs:
        print(f"  CRS: {ds.attrs['utm_epsg']}")
    if 'rotation_deg' in ds.attrs:
        print(f"  Wind direction: {ds.attrs['rotation_deg']}°")
    
    return ds


def add_colorbar(fig, ax, im, label=''):
    """Add a nicely sized colorbar to an axis."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.08)
    fig.colorbar(im, cax=cax, label=label)


def plot_terrain(ds, output_dir=None):
    """Plot terrain elevation (DEM) overview."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    X = ds['X'].values[:, :, 0]
    Y = ds['Y'].values[:, :, 0]
    dem = ds['dem'].values
    
    # Convert to km for readability
    X_km = (X - X.min()) / 1000
    Y_km = (Y - Y.min()) / 1000
    
    # Terrain elevation
    im0 = axes[0].pcolormesh(X_km, Y_km, dem, cmap='terrain', shading='auto')
    axes[0].set_aspect('equal')
    axes[0].set_xlabel('Easting (km)')
    axes[0].set_ylabel('Northing (km)')
    axes[0].set_title('Terrain Elevation (m MSL)')
    add_colorbar(fig, axes[0], im0, 'm')
    
    # Roughness z0
    if 'roughness' in ds:
        z0 = ds['roughness'].values
    else:
        z0 = None
    
    if z0 is not None:
        from matplotlib.colors import LogNorm
        im1 = axes[1].pcolormesh(X_km, Y_km, z0, cmap='YlGn', shading='auto',
                                  norm=LogNorm(vmin=max(z0[z0>0].min(), 1e-4), vmax=z0.max()))
        axes[1].set_title('Aerodynamic Roughness z₀ (m)')
        add_colorbar(fig, axes[1], im1, 'm')
    else:
        axes[1].text(0.5, 0.5, 'No roughness variable\nin this dataset',
                     ha='center', va='center', transform=axes[1].transAxes, fontsize=12)
        axes[1].set_title('Roughness (not available)')
    
    axes[1].set_aspect('equal')
    axes[1].set_xlabel('Easting (km)')
    axes[1].set_ylabel('Northing (km)')
    
    fig.tight_layout()
    _save_or_show(fig, output_dir, 'terrain_overview')


def plot_horizontal_slice(ds, k_index=10, output_dir=None):
    """
    Plot horizontal slice at a given k-index (cell layer above ground).
    Shows wind speed, wind direction, TKE, and pressure.
    """
    Ux = ds['Ux'].values[:, :, k_index]
    Uy = ds['Uy'].values[:, :, k_index]
    Uz = ds['Uz'].values[:, :, k_index]
    p = ds['p'].values[:, :, k_index]
    k_tke = ds['k'].values[:, :, k_index]
    
    X = ds['X'].values[:, :, k_index]
    Y = ds['Y'].values[:, :, k_index]
    h_agl = ds['h_agl'].values[:, :, k_index]
    
    X_km = (X - X.min()) / 1000
    Y_km = (Y - Y.min()) / 1000
    
    wspd = np.sqrt(Ux**2 + Uy**2 + Uz**2)
    wspd_h = np.sqrt(Ux**2 + Uy**2)
    
    mean_h = np.mean(h_agl)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f'Horizontal slice at k={k_index} (~{mean_h:.0f}m AGL)', 
                 fontsize=13, fontweight='bold')
    
    # Wind speed
    im0 = axes[0, 0].pcolormesh(X_km, Y_km, wspd, cmap='RdYlBu_r', shading='auto')
    axes[0, 0].set_title(f'Wind Speed (m/s)')
    add_colorbar(fig, axes[0, 0], im0, 'm/s')
    
    # Wind speed with wind vectors
    skip = max(1, len(X_km) // 25)
    im1 = axes[0, 1].pcolormesh(X_km, Y_km, wspd_h, cmap='RdYlBu_r', shading='auto',
                                  alpha=0.6)
    axes[0, 1].quiver(X_km[::skip, ::skip], Y_km[::skip, ::skip],
                       Ux[::skip, ::skip], Uy[::skip, ::skip],
                       color='k', scale=None, width=0.002, headwidth=4, alpha=0.7)
    axes[0, 1].set_title('Horizontal Wind + Vectors')
    add_colorbar(fig, axes[0, 1], im1, 'm/s')
    
    # TKE
    im2 = axes[1, 0].pcolormesh(X_km, Y_km, k_tke, cmap='hot_r', shading='auto',
                                  vmin=0, vmax=np.percentile(k_tke, 98))
    axes[1, 0].set_title('Turbulent Kinetic Energy (m²/s²)')
    add_colorbar(fig, axes[1, 0], im2, 'm²/s²')
    
    # Pressure perturbation
    p_mean = np.mean(p)
    p_pert = p - p_mean
    vlim = np.percentile(np.abs(p_pert), 95)
    im3 = axes[1, 1].pcolormesh(X_km, Y_km, p_pert, cmap='RdBu_r', shading='auto',
                                  vmin=-vlim, vmax=vlim)
    axes[1, 1].set_title(f'Pressure Perturbation (m²/s²)')
    add_colorbar(fig, axes[1, 1], im3, 'm²/s²')
    
    for ax in axes.flat:
        ax.set_aspect('equal')
        ax.set_xlabel('Easting (km)')
        ax.set_ylabel('Northing (km)')
    
    fig.tight_layout()
    _save_or_show(fig, output_dir, f'horizontal_k{k_index}')


def plot_vertical_slices(ds, output_dir=None):
    """
    Plot vertical cross-sections through the domain centre (i and j midplanes).
    """
    ni, nj, nk = ds.sizes['ni'], ds.sizes['nj'], ds.sizes['nk']
    mid_i = ni // 2
    mid_j = nj // 2
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle('Vertical Cross-Sections (domain centre)', fontsize=13, fontweight='bold')
    
    for col, (slice_idx, slice_dim, label) in enumerate([
        (mid_j, 'j', f'j={mid_j} (E-W section)'),
        (mid_i, 'i', f'i={mid_i} (N-S section)'),
    ]):
        if slice_dim == 'j':
            X_sec = ds['X'].values[:, slice_idx, :]  # (ni, nk)
            Y_sec = ds['Y'].values[:, slice_idx, :]
            Z_sec = ds['Z'].values[:, slice_idx, :]
            h_sec = ds['h_agl'].values[:, slice_idx, :]
            Ux_sec = ds['Ux'].values[:, slice_idx, :]
            Uy_sec = ds['Uy'].values[:, slice_idx, :]
            Uz_sec = ds['Uz'].values[:, slice_idx, :]
            k_sec = ds['k'].values[:, slice_idx, :]
            dem_sec = ds['dem'].values[:, slice_idx]
            horiz = (X_sec[:, 0] - X_sec[0, 0]) / 1000  # km along section
        else:
            X_sec = ds['X'].values[slice_idx, :, :]  # (nj, nk)
            Y_sec = ds['Y'].values[slice_idx, :, :]
            Z_sec = ds['Z'].values[slice_idx, :, :]
            h_sec = ds['h_agl'].values[slice_idx, :, :]
            Ux_sec = ds['Ux'].values[slice_idx, :, :]
            Uy_sec = ds['Uy'].values[slice_idx, :, :]
            Uz_sec = ds['Uz'].values[slice_idx, :, :]
            k_sec = ds['k'].values[slice_idx, :, :]
            dem_sec = ds['dem'].values[slice_idx, :]
            horiz = (Y_sec[:, 0] - Y_sec[0, 0]) / 1000
        
        wspd = np.sqrt(Ux_sec**2 + Uy_sec**2 + Uz_sec**2)
        
        # Wind speed cross-section
        im0 = axes[0, col].pcolormesh(
            np.broadcast_to(horiz[:, None], h_sec.shape),
            h_sec,
            wspd,
            cmap='RdYlBu_r', shading='auto'
        )
        # Terrain profile
        axes[0, col].fill_between(horiz, 0, dem_sec - dem_sec.min(),
                                   color='saddlebrown', alpha=0.7)
        axes[0, col].set_title(f'Wind Speed — {label}')
        axes[0, col].set_ylabel('Height AGL (m)')
        axes[0, col].set_ylim(0, min(500, h_sec.max()))
        add_colorbar(fig, axes[0, col], im0, 'm/s')
        
        # TKE cross-section
        im1 = axes[1, col].pcolormesh(
            np.broadcast_to(horiz[:, None], h_sec.shape),
            h_sec,
            k_sec,
            cmap='hot_r', shading='auto',
            vmin=0, vmax=np.percentile(k_sec, 98)
        )
        axes[1, col].fill_between(horiz, 0, dem_sec - dem_sec.min(),
                                   color='saddlebrown', alpha=0.7)
        axes[1, col].set_title(f'TKE — {label}')
        axes[1, col].set_xlabel('Distance (km)')
        axes[1, col].set_ylabel('Height AGL (m)')
        axes[1, col].set_ylim(0, min(500, h_sec.max()))
        add_colorbar(fig, axes[1, col], im1, 'm²/s²')
    
    fig.tight_layout()
    _save_or_show(fig, output_dir, 'vertical_slices')


def plot_profiles(ds, output_dir=None):
    """
    Plot vertical profiles at selected points (centre, and 4 off-centre locations).
    Shows wind speed and TKE vs height AGL.
    """
    ni, nj, nk = ds.sizes['ni'], ds.sizes['nj'], ds.sizes['nk']
    
    # Sample locations: centre + 4 quadrants
    locations = {
        'Centre':      (ni//2, nj//2),
        'NW quadrant': (ni//4, 3*nj//4),
        'NE quadrant': (3*ni//4, 3*nj//4),
        'SW quadrant': (ni//4, nj//4),
        'SE quadrant': (3*ni//4, nj//4),
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 0.5, len(locations)))
    
    for (label, (i, j)), color in zip(locations.items(), colors):
        h = ds['h_agl'].values[i, j, :]
        Ux = ds['Ux'].values[i, j, :]
        Uy = ds['Uy'].values[i, j, :]
        Uz = ds['Uz'].values[i, j, :]
        wspd = np.sqrt(Ux**2 + Uy**2 + Uz**2)
        k_tke = ds['k'].values[i, j, :]
        elev = ds['dem'].values[i, j]
        
        axes[0].plot(wspd, h, color=color, label=f'{label} ({elev:.0f}m MSL)')
        axes[1].plot(k_tke, h, color=color, label=label)
        
        # TI = sqrt(2k/3) / wspd
        ti = np.sqrt(2 * k_tke / 3) / np.maximum(wspd, 0.1) * 100
        axes[2].plot(ti, h, color=color, label=label)
    
    axes[0].set_xlabel('Wind Speed (m/s)')
    axes[0].set_ylabel('Height AGL (m)')
    axes[0].set_title('Wind Speed Profiles')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 500)
    
    axes[1].set_xlabel('TKE (m²/s²)')
    axes[1].set_ylabel('Height AGL (m)')
    axes[1].set_title('TKE Profiles')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 500)
    
    axes[2].set_xlabel('Turbulence Intensity (%)')
    axes[2].set_ylabel('Height AGL (m)')
    axes[2].set_title('TI Profiles (derived)')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 500)
    axes[2].set_xlim(0, min(50, axes[2].get_xlim()[1]))
    
    fig.suptitle('Vertical Profiles at Selected Locations', fontsize=13, fontweight='bold')
    fig.tight_layout()
    _save_or_show(fig, output_dir, 'vertical_profiles')


def plot_speedup(ds, k_index=10, output_dir=None):
    """
    Plot wind speed-up ratio: local wind speed / domain-mean wind speed at same height.
    This is the quantity most wind resource assessment users care about.
    """
    Ux = ds['Ux'].values[:, :, k_index]
    Uy = ds['Uy'].values[:, :, k_index]
    wspd = np.sqrt(Ux**2 + Uy**2)
    
    mean_wspd = np.mean(wspd)
    speedup = wspd / mean_wspd
    
    X = ds['X'].values[:, :, k_index]
    Y = ds['Y'].values[:, :, k_index]
    X_km = (X - X.min()) / 1000
    Y_km = (Y - Y.min()) / 1000
    h_agl = np.mean(ds['h_agl'].values[:, :, k_index])
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    vlim = max(abs(speedup.min() - 1), abs(speedup.max() - 1))
    im = ax.pcolormesh(X_km, Y_km, speedup, cmap='RdBu_r', shading='auto',
                        vmin=1-vlim, vmax=1+vlim)
    ax.set_aspect('equal')
    ax.set_xlabel('Easting (km)')
    ax.set_ylabel('Northing (km)')
    ax.set_title(f'Speed-Up Ratio at ~{h_agl:.0f}m AGL (k={k_index})\n'
                 f'Mean wind speed: {mean_wspd:.2f} m/s')
    
    # Overlay terrain contours
    dem = ds['dem'].values
    ax.contour(X_km, Y_km, dem, levels=10, colors='k', linewidths=0.4, alpha=0.5)
    
    add_colorbar(fig, ax, im, 'Speed-up ratio')
    
    fig.tight_layout()
    _save_or_show(fig, output_dir, f'speedup_k{k_index}')


def _save_or_show(fig, output_dir, name):
    """Save figure to file or show interactively."""
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f'{name}.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {path}")
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize wind-terrain Zarr dataset')
    parser.add_argument('zarr_path', help='Path to .zarr store')
    parser.add_argument('--output', '-o', default=None,
                        help='Output directory for plots (default: show interactively)')
    parser.add_argument('--k-index', type=int, default=10,
                        help='Vertical cell index for horizontal slices (default: 10)')
    
    args = parser.parse_args()
    
    ds = load_dataset(args.zarr_path)
    
    print(f"\nGenerating plots (k_index={args.k_index})...\n")
    
    plot_terrain(ds, args.output)
    plot_horizontal_slice(ds, args.k_index, args.output)
    plot_vertical_slices(ds, args.output)
    plot_speedup(ds, args.k_index, args.output)
    
    print("\nDone!")


if __name__ == '__main__':
    main()