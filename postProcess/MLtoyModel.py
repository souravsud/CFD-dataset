"""
PyTorch DataLoader + Toy ML Model for Wind-Terrain Dataset
============================================================
Demonstrates the full loop:
  1. Download cases from Hugging Face
  2. Load into PyTorch tensors
  3. Train a simple model: (DEM, roughness, wind_dir) → wind speed at height k

Usage:
    # Train on local Zarr files
    python train_toy_model.py --data-dir ./dataset/data/

    # Download from HF and train
    python train_toy_model.py --hf-repo souravsud/wind-terrain-cfd

Requirements:
    pip install torch xarray zarr numpy huggingface_hub
"""

import os
import glob
import argparse
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# 1. DATASET CLASS
# =============================================================================

class WindTerrainDataset(Dataset):
    """
    PyTorch Dataset for wind-terrain CFD data.
    
    Each sample returns:
        inputs: (C_in, H, W) tensor
            - Channel 0: DEM (normalized)
            - Channel 1: roughness z0 (log-normalized)
            - Channel 2: sin(wind_direction)
            - Channel 3: cos(wind_direction)
        
        targets: (C_out, H, W) tensor — wind field at a specific height level
            - Channel 0: Ux
            - Channel 1: Uy
            - Channel 2: Uz
            - Channel 3: wind speed magnitude
            - Channel 4: TKE (k)
    """
    
    def __init__(self, zarr_paths, k_index=10, normalize=True):
        """
        Args:
            zarr_paths: list of paths to .zarr stores
            k_index: vertical level to predict (default: 10, ~40m AGL)
            normalize: whether to normalize inputs/outputs
        """
        self.zarr_paths = zarr_paths
        self.k_index = k_index
        self.normalize = normalize
        
        # Pre-scan to get grid dimensions and compute normalization stats
        self._scan_dataset()
    
    def _scan_dataset(self):
        """Quick scan of first case to get dimensions and metadata."""
        ds = xr.open_zarr(self.zarr_paths[0])
        self.ni = ds.sizes['ni']
        self.nj = ds.sizes['nj']
        self.nk = ds.sizes['nk']
        
        # Collect DEM stats across all cases for normalization
        dem_min, dem_max = [], []
        for path in self.zarr_paths:
            ds = xr.open_zarr(path)
            dem = ds['dem'].values
            dem_min.append(np.nanmin(dem))
            dem_max.append(np.nanmax(dem))
            ds.close()
        
        self.dem_range = (min(dem_min), max(dem_max))
        
        print(f"Dataset: {len(self.zarr_paths)} cases, "
              f"grid=({self.ni}×{self.nj}×{self.nk}), "
              f"predict at k={self.k_index}")
        print(f"  DEM range: {self.dem_range[0]:.0f} to {self.dem_range[1]:.0f} m")
    
    def __len__(self):
        return len(self.zarr_paths)
    
    def __getitem__(self, idx):
        ds = xr.open_zarr(self.zarr_paths[idx])
        
        k = self.k_index
        
        # --- Inputs ---
        dem = ds['dem'].values.astype(np.float32)           # (ni, nj)
        
        # Roughness (may not exist in all cases)
        if 'roughness' in ds:
            z0 = ds['roughness'].values.astype(np.float32)
        else:
            z0 = np.full_like(dem, 0.03)  # default roughness
        
        # Wind direction from metadata
        wind_dir_deg = ds.attrs.get('rotation_deg', 0)
        if wind_dir_deg == -999:
            wind_dir_deg = 0
        wind_dir_rad = np.radians(float(wind_dir_deg))
        
        # Normalize inputs
        if self.normalize:
            dem_norm = (dem - self.dem_range[0]) / max(self.dem_range[1] - self.dem_range[0], 1.0)
            z0_norm = (np.log10(np.clip(z0, 1e-4, 10)) + 4) / 5  # log-scale, mapped to ~[0,1]
        else:
            dem_norm = dem
            z0_norm = z0
        
        # Wind direction as sin/cos channels (constant spatial fields)
        sin_dir = np.full_like(dem, np.sin(wind_dir_rad))
        cos_dir = np.full_like(dem, np.cos(wind_dir_rad))
        
        inputs = np.stack([dem_norm, z0_norm, sin_dir, cos_dir], axis=0)  # (4, ni, nj)
        
        # --- Targets ---
        Ux = ds['Ux'].values[:, :, k].astype(np.float32)
        Uy = ds['Uy'].values[:, :, k].astype(np.float32)
        Uz = ds['Uz'].values[:, :, k].astype(np.float32)
        wspd = np.sqrt(Ux**2 + Uy**2 + Uz**2)
        k_tke = ds['k'].values[:, :, k].astype(np.float32)
        
        # Normalize targets (simple: divide by reference velocity)
        ref_vel = 10.0  # m/s
        if self.normalize:
            Ux = Ux / ref_vel
            Uy = Uy / ref_vel
            Uz = Uz / ref_vel
            wspd = wspd / ref_vel
            k_tke = k_tke / (ref_vel ** 2)
        
        targets = np.stack([Ux, Uy, Uz, wspd, k_tke], axis=0)  # (5, ni, nj)
        
        ds.close()
        
        return torch.from_numpy(inputs), torch.from_numpy(targets)


# =============================================================================
# 2. SIMPLE U-NET MODEL
# =============================================================================

class DoubleConv(nn.Module):
    """Two conv layers with BatchNorm and ReLU."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    """
    Minimal U-Net for terrain → wind field prediction.
    
    Input:  (B, 4, H, W)  — DEM, z0, sin(dir), cos(dir)
    Output: (B, 5, H, W)  — Ux, Uy, Uz, wspd, TKE
    """
    def __init__(self, in_channels=4, out_channels=5, base_features=32):
        super().__init__()
        f = base_features
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = DoubleConv(f, f * 2)
        self.enc3 = DoubleConv(f * 2, f * 4)
        
        # Bottleneck
        self.bottleneck = DoubleConv(f * 4, f * 8)
        
        # Decoder
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, 2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4)
        
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2)
        
        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = DoubleConv(f * 2, f)
        
        self.final = nn.Conv2d(f, out_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        # Pad to nearest multiple of 8 for clean downsampling
        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3))
        
        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        out = self.final(d1)
        
        # Remove padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        
        return out


# =============================================================================
# 3. TRAINING LOOP
# =============================================================================

def train(model, train_loader, val_loader, epochs=50, lr=1e-3, device='cpu'):
    """Simple training loop with validation."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            pred = model(inputs)
            loss = F.mse_loss(pred, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # --- Validate ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                pred = model(inputs)
                val_loss += F.mse_loss(pred, targets).item()
        
        val_loss /= max(len(val_loader), 1)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            marker = " ← best"
        else:
            marker = ""
        
        print(f"  Epoch {epoch+1:3d}/{epochs}: "
              f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}{marker}")
    
    return best_val_loss


# =============================================================================
# 4. DOWNLOAD FROM HF
# =============================================================================

def download_from_hf(repo_id, local_dir='./hf_cache/', max_cases=None):
    """Download Zarr cases from Hugging Face."""
    from huggingface_hub import snapshot_download
    
    print(f"Downloading from HF: {repo_id}")
    
    local_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=["data/*.zarr/**", "metadata/*"],
    )
    
    # Find all zarr stores
    zarr_paths = sorted(glob.glob(os.path.join(local_path, 'data', '*.zarr')))
    
    if max_cases and len(zarr_paths) > max_cases:
        zarr_paths = zarr_paths[:max_cases]
    
    print(f"  Downloaded {len(zarr_paths)} cases to {local_path}")
    return zarr_paths


# =============================================================================
# 5. MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train toy wind prediction model on terrain CFD dataset'
    )
    
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data-dir', help='Local directory with .zarr files')
    source.add_argument('--hf-repo', help='Hugging Face repo ID')
    
    parser.add_argument('--k-index', type=int, default=10,
                        help='Vertical level to predict (default: 10)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Training epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size (default: 1, increase if enough RAM)')
    parser.add_argument('--max-cases', type=int, default=None,
                        help='Limit number of cases (for testing)')
    
    args = parser.parse_args()
    
    # --- Get data paths ---
    if args.data_dir:
        zarr_paths = sorted(glob.glob(os.path.join(args.data_dir, '*.zarr')))
        if not zarr_paths:
            print(f"No .zarr files found in {args.data_dir}")
            return
    else:
        zarr_paths = download_from_hf(args.hf_repo, max_cases=args.max_cases)
    
    if args.max_cases:
        zarr_paths = zarr_paths[:args.max_cases]
    
    print(f"\nFound {len(zarr_paths)} cases")
    
    # --- Split train/val ---
    n = len(zarr_paths)
    if n < 2:
        print(f"\nOnly {n} case(s) — using same data for train and val (just a sanity test)")
        train_paths = zarr_paths
        val_paths = zarr_paths
    else:
        split = max(1, int(0.8 * n))
        train_paths = zarr_paths[:split]
        val_paths = zarr_paths[split:]
    
    print(f"  Train: {len(train_paths)}, Val: {len(val_paths)}")
    
    # --- Create datasets ---
    print("\nLoading dataset...")
    train_ds = WindTerrainDataset(train_paths, k_index=args.k_index)
    val_ds = WindTerrainDataset(val_paths, k_index=args.k_index)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    
    # --- Create model ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    model = TinyUNet(in_channels=4, out_channels=5, base_features=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TinyUNet ({n_params:,} parameters)")
    
    # --- Quick test ---
    print("\nSanity check: loading one sample...")
    inputs, targets = train_ds[0]
    print(f"  Input shape:  {inputs.shape}")   # (4, ni, nj)
    print(f"  Target shape: {targets.shape}")   # (5, ni, nj)
    print(f"  Input channels: DEM, z0, sin(dir), cos(dir)")
    print(f"  Target channels: Ux, Uy, Uz, wspd, TKE")
    
    # Forward pass test
    with torch.no_grad():
        pred = model(inputs.unsqueeze(0).to(device))
    print(f"  Prediction shape: {pred.shape}")
    
    # --- Train ---
    print(f"\nTraining for {args.epochs} epochs...")
    best_loss = train(model, train_loader, val_loader,
                      epochs=args.epochs, lr=args.lr, device=device)
    
    print(f"\nBest validation loss: {best_loss:.6f}")
    print(f"\nNote: With only {n} case(s), this is just a sanity test.")
    print("For meaningful results, use the full dataset (1000+ cases).")


if __name__ == '__main__':
    main()