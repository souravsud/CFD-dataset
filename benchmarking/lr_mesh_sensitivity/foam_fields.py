"""Load reconstructed OpenFOAM ASCII fields of a terrain_mesh case as structured arrays.

terrain_mesh writes one hex block per surface cell: first all terrain-normal
first-layer blocks (j outer, i inner), then all upper blocks, each (1 1 nz-1).
blockMesh numbers cells block by block, so the fields reshape directly.
"""
import re
from pathlib import Path

import numpy as np


def latest_time(case: Path) -> str:
    times = [d.name for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.]+", d.name)]
    return max(times, key=float)


def read_internal_field(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    start = raw.index(b"internalField")
    head = raw[start:start + 200]
    m = re.search(rb"nonuniform List<(\w+)>\s*(\d+)\s*\(", head)
    is_vector, n = m.group(1) == b"vector", int(m.group(2))
    begin = start + m.end()
    end = raw.index(b"\n)\n", begin)
    body = raw[begin:end].translate(None, b"()")
    data = np.array(body.split(), dtype=np.float64)
    return data.reshape(n, 3) if is_vector else data


def to_structured(flat: np.ndarray, ny: int, nx: int, nz: int) -> np.ndarray:
    """(ncells[, 3]) -> (ny, nx, nz[, 3]) with k = 0 the terrain-normal layer."""
    ncol = ny * nx
    tail = flat.shape[1:]
    first = flat[:ncol].reshape(ny, nx, 1, *tail)
    upper = flat[ncol:].reshape(ny, nx, nz - 1, *tail)
    return np.concatenate([first, upper], axis=2)


def load_case(case: Path, nz: int, cache: bool = True) -> dict:
    """Return structured fields plus ground elevation for one case."""
    case = Path(case)
    time = latest_time(case)
    cache_file = case / f"structured_{time}.npz"
    if cache and cache_file.exists():
        return dict(np.load(cache_file))

    terrain = np.load(case / "maps" / "terrain_map.npz")
    ny, nx = terrain["elevation_cc"].shape
    tdir = case / time
    c_file = tdir / "C" if (tdir / "C").exists() else case / "0" / "C"
    out = {
        "time": np.array(float(time)),
        "ground": terrain["elevation_cc"],
        "C": to_structured(read_internal_field(c_file), ny, nx, nz),
        "U": to_structured(read_internal_field(tdir / "U"), ny, nx, nz),
        "k": to_structured(read_internal_field(tdir / "k"), ny, nx, nz),
        "epsilon": to_structured(read_internal_field(tdir / "epsilon"), ny, nx, nz),
    }
    # Guard the block-ordering assumption (C is written with 6 significant
    # digits, i.e. ~10 m in UTM northing, hence the loose tolerance).
    assert np.abs(out["C"][:, :, 0, 0] - terrain["x_cc"]).max() < 15.0
    assert np.abs(out["C"][:, :, 0, 1] - terrain["y_cc"]).max() < 15.0
    assert (np.diff(out["C"][..., 2], axis=2) > 0).all()
    out["agl"] = out["C"][..., 2] - out["ground"][:, :, None]
    if cache:
        np.savez(cache_file, **out)
    return out


def at_agl(field: np.ndarray, agl: np.ndarray, height: float) -> np.ndarray:
    """Linear interpolation of field(ny, nx, nz) to a constant height above ground."""
    k = np.clip((agl < height).sum(axis=2), 1, agl.shape[2] - 1)[..., None]
    z0 = np.take_along_axis(agl, k - 1, axis=2)
    z1 = np.take_along_axis(agl, k, axis=2)
    f0 = np.take_along_axis(field, k - 1, axis=2)
    f1 = np.take_along_axis(field, k, axis=2)
    w = (height - z0) / (z1 - z0)
    return (f0 + w * (f1 - f0))[..., 0]
