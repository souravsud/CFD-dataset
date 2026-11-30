# Overnight report — LR terrain sampling + LR pipeline (2026-10-16/17)

## 1. PASS/FAIL summary

| item | result | note |
|---|---|---|
| **Phase 1 decision: B2 with σ=1.2** | **FAIL** | B2σ−A1σ exceeds the A1_fromA3−A1 noise floor in 11/12 band×height cells (all points and attached; only upstream @50 m is within noise). The big miss is the ridges band at 100–150 m: 8.0–8.5 % vs noise 6.5–6.7 % (attached 5.2–5.8 vs 3.4–3.8). Upstream and lee are at or better than the point-sampled B2 you accepted in Group B (which itself also fails the strict rule); entrance is within 0.3 % of it. Details: Phase 1 → Results. |
| Phase 1 meshes A1σ / B2σ | PASS | checkMesh OK; non-ortho 64.5 / 64.4 (was 67.4 / 67.3), skewness 1.045 (was 1.202) |
| Phase 1 runs converge | PASS | A1σ 8989 it, 2.02 h; B2σ 4098 it, 0.72 h (12 ranks, residualControl 1e-5) |
| Phase 2 LR pipeline | DONE | locally tested; nothing copied to or submitted on the cluster |
| Phase 3 (a) case_00104 normal | SKIPPED (per you) | input-side checks PASS locally: geometry, first layer, rotation, AoI alignment (corr 0.9989, shift 0) |
| Phase 3 (b) case_01270 doubled | SKIPPED (per you) | input-side checks PASS locally (H 10652.094 reproduced, corr 1.0000) |
| Phase 3 (c) case_01350 coastal C | SKIPPED (per you) | input-side checks PASS locally (non-ortho 62.6 vs HR 83.6, corr 0.9999) |

No cluster jobs were submitted. Nothing under the HR repo, the HR Data tree or `/projects/F202511947CPCAA2/1_CFD_Dataset` was modified. There were no "Permission denied" errors.

## 2. Blockers and what I did instead
- **Phase 1 failed the brief's pass rule**, so production is NOT ready to launch as configured. The configs in CFD-dataset-4x currently implement B2σ.
  You need to choose one of three options (section 3):
  - **A1σ:** HR's 76-level vertical. Locally it took 2.8× B2σ's wall time (2.2× the iterations, 1.25× the cells).
  - **B2σ accepted anyway:** a known ~1.5–2 % ridge-top speed deficit aloft on this case.
  - **Another vertical variant:** needs a new local test.
  I did not switch the config myself because this is a resolution/cost decision.
- The brief's rounded grid fractions (0.17391 + 0.65217 + 0.17391 = 0.99999) fail terrain_mesh's sum-to-1 check. I used the exact 20/115, 75/115, 1/11.4 values instead (same cells).
- **inletFaceInfo:** writing only `first_cell_height`, with the config z_grading unchanged, misplaces the inlet profile levels by ~4.5 m, because blockMesh grades the remaining layers differently.
  The lr-patches version also writes the remaining-layer grading (`z_grading=`) and keeps the config one as `z_grading_config=`. Inlet z then matches the real mesh to 0.005 m.
- **Phase 1 kept the A/B-test inlet (no first_cell_height),** so it stays comparable with the A/B noise floor. Production does write first_cell_height.
- `features.csv`'s "doubled" flag is wrong for 189 coastal tiles (min elevation < 0). The run list recomputes it from the metadata: 379 doubled.
- 394 HR cases were meshed with terrain_mesh 1.0.0, which has the old boundary treatment. LR uses 1.1.0, so for those cases the buffer terrain and the AoI edges differ from HR's. The run list column `hr_tm_version` records it.
- **Inlet z0_eff/u\*:** without pinning, LR's u\* differs from its HR partner by −8 … +8 % (30-case survey; +12 % on case_00104). `--pin-z0-hr` fixes this. It is recommended, but you need to decide.
- **Heredoc slip while writing this report:** a few report lines ran as shell commands. The only effect was an empty directory `/mnt/d/CFD_dataset_LR/hr_npz_smoke`. No rsync ran and nothing was copied.

## 3. Production launch command (NOT run; NOT cleared, because Phase 1 failed)
After you choose the vertical grid, and preferably after the Phase 3 smoke test at the end of this report:
```bash
cd ~/1_CFD_Dataset/CFD-dataset-4x
PY=~/miniconda3/envs/cfd_dataset/bin/python
. /usr/lib/openfoam/openfoam2512/etc/bashrc; export HWLOC_COMPONENTS=-opencl,-gl,-rsmi,-levelzero,-cuda,-nvml
ssh deucalion mkdir -p /projects/F202511947CPCAA2/2_CFD_Dataset_LR
# if pinning z0 (recommended) and the 3 unpinned smoke inputs still exist, delete them first (LR tree only):
#   rm -rf /mnt/d/CFD_dataset_LR/Data/terrain_0052_N50_018_E011_141 /mnt/d/CFD_dataset_LR/Data/terrain_0634_N37_116_E097_350 /mnt/d/CFD_dataset_LR/Data/terrain_0678_N42_428_E140_971
$PY generateInputs_lr.py --all --workers 6 --pin-z0-hr 2>&1 | tee state/generateInputs_lr.log
$PY orchestrator_lr.py 2>&1 | tee -a state/orchestrator_lr.log          # after generation finished
# when cases are fetched:
$PY postProcess/batch_process_npz_lr.py /mnt/d/CFD_dataset_LR/openFoamCases -o /mnt/d/CFD_dataset_LR/dataset
```
If you choose **A1σ** instead of B2σ, make three changes first:
- In `configs/terrain_config_lr.yaml` mesh: set `total_z_cells: 76` and `z_grading: [[0.04, 0.658, 1.0], [0.96, 0.342, 180.0]]` (the HR vertical).
- Post-process with `--nz 76 --fixed-nk 64`, which gives the same column as HR, top cell centre 539.6 m.
- Consider raising the walltime in `configs/taskmanager_config_lr.yaml`. Locally, A1σ took 2.8× B2σ's wall time.

---

## Scope / decisions taken at start
- Phase 3 (cluster smoke test) SKIPPED per user instruction; exact commands are given at the end instead. No cluster jobs submitted.
- Streamwise bands were "attached in brackets" in the brief but not present; used the Group B bands from the
  LR study: AoI rows 0-15 entrance, 15-30 upstream, 30-48 ridges, 48-75 lee (row = streamwise index, 120 m cells).
- Sigmas are in raster pixels as specified (1.2 DEM px, 4.0 roughness px). Perdigão tifs are 26.64 m (DEM) and
  7.99 m (roughness) px, so the physical Gaussian sigma here is 32.0 m / 32.0 m (box-equivalent ~111 m, not 120 m).
  Note for production: pixel-based sigma means the physical smoothing scale varies with each tile's pixel size.

## Phase 1 — A1σ / B2σ (Perdigão, terrain_0001, rot 225)

### Setup (started 2026-10-16)
- `make_variants.py` gained variants `A1sig` (A1 grid, 76 levels) and `B2sig` (A1 grid, 61 levels = 1 + 34 bottom @1.0205 + 26 top,
  continuous top expansion), both with `smoothing_sigma: 1.2`, `roughness_smoothing_sigma: 4.0`. N_PROCS default 4 -> 12 (matches what A/B actually ran on).
- Same as A/B tests otherwise: inlet z0_eff pinned to 0.117857, residualControl 1e-5, endTime 15000, writeInterval 5000, no fieldAverage.
- **Discrepancy with brief:** the A/B test cases did NOT have `first_cell_height` in inletFaceInfo.txt (only domain_height,
  avg_inlet_height, z0_eff, z_grading). To keep A1σ−A1 and B2σ−A1σ like-for-like with the A/B noise floor, Phase 1 keeps that
  (no first_cell_height). The Phase 2 LR pipeline does write it (as specified). (Smaller-change option.)
- Side finding: the σ=4 roughness raises the mesh-derived inlet z0_eff from 0.1136 to 0.1675 (geo-mean of smoothed z0 is higher,
  smoothing is arithmetic). Pinned here, but in production LR the inlet u* would differ from the HR partner unless z0_eff is
  pinned to the HR value. See Phase 2 notes.

### checkMesh
| variant | cells | non-ortho max (avg) | max skewness | status |
|---|---|---|---|---|
| A1 (point-sampled) | 1,005,100 | 67.38 (7.24) | 1.202 | OK |
| B2 (point-sampled) | 806,725 | 67.27 (7.09) | 1.202 | OK |
| **A1σ** | 1,005,100 | 64.50 (6.91) | 1.045 | OK |
| **B2σ** | 806,725 | 64.37 (6.77) | 1.045 | OK |

Runs launched sequentially (A1σ then B2σ, 12 ranks, `run_serial.sh`, log `serial_sig.log`).

### Results (runs finished 2026-10-16 03:08; full tables in `benchmarking/lr_mesh_sensitivity/runs/sigma_flow.md`, `runs/sigma_terrain.md`)

**Runs (12 ranks, local)**

| variant | cells | iterations | converged (residualControl 1e-5) | s/iter | wall |
|---|---|---|---|---|---|
| A1 (point-sampled) | 1,005,100 | 9413 | yes | 0.76 | 2.00 h |
| **A1σ** | 1,005,100 | 8989 | yes | 0.81 | 2.02 h |
| B2 (point-sampled) | 806,725 | 4156 | yes | 0.64 | 0.73 h |
| **B2σ** | 806,725 | 4098 | yes | 0.63 | 0.72 h |

**Decision: B2σ − A1σ vs the noise floor A1_fromA3 − A1** (|U| difference RMS, % of 10 m/s; cell = B2σ−A1σ / noise / accepted point-sampled B2−A1;
✓ = within noise, otherwise the quadrature excess √(d²−noise²))

All points:

| height | entrance 0-15 | upstream 15-30 | ridges 30-48 | lee 48-75 |
|---|---|---|---|---|
| 50 m | 1.86 / 1.59 / 1.58 (+0.96) | 1.97 / 2.59 / 3.10 ✓ | 6.25 / 6.22 / 6.66 (+0.58) | 5.11 / 4.44 / 5.24 (+2.52) |
| 100 m | 1.05 / 0.87 / 0.83 (+0.58) | 1.47 / 1.41 / 1.67 (+0.43) | **7.98** / 6.49 / 6.80 (+4.65) | 5.74 / 5.02 / 5.74 (+2.79) |
| 150 m | 0.65 / 0.60 / 0.56 (+0.26) | 1.14 / 0.88 / 0.94 (+0.74) | **8.46** / 6.68 / 7.40 (+5.18) | 6.54 / 5.85 / 6.65 (+2.92) |

Attached points (reference |U| ≥ 0.7 × inlet log law):

| height | entrance 0-15 | upstream 15-30 | ridges 30-48 | lee 48-75 |
|---|---|---|---|---|
| 50 m | 1.65 / 1.48 / 1.44 (+0.73) | 1.90 / 2.31 / 2.56 ✓ | 5.26 / 5.22 / 4.70 (+0.63) | 3.17 / 2.85 / 3.62 (+1.39) |
| 100 m | 0.98 / 0.86 / 0.80 (+0.47) | 1.38 / 1.30 / 1.58 (+0.44) | **5.22** / 3.79 / 3.50 (+3.59) | 2.89 / 2.56 / 3.61 (+1.34) |
| 150 m | 0.65 / 0.60 / 0.55 (+0.26) | 1.11 / 0.87 / 0.91 (+0.69) | **5.79** / 3.42 / 3.40 (+4.67) | 3.19 / 2.29 / 3.46 (+2.22) |

- **Strict rule from the brief (every band ≤ noise floor): FAIL.** Only upstream @50 m is within noise.
- For context: the point-sampled B2 you accepted in Group B also fails the strict rule (e.g. upstream 50 m 3.10 vs 2.59, lee 100 m 5.74 vs 5.02).
  So I also checked a relative rule (B2σ−A1σ no worse than the accepted B2−A1 + 0.25 %): **also FAIL**, because of one band.
  Upstream and lee are as good as or better than point-sampled B2, entrance within 0.3 % (lee attached clearly better: 2.9–3.2 vs 3.5–3.6).
  **The ridges band at 100–150 m is the failure:** 8.0–8.5 % vs 6.8–7.4 % (all), 5.2–5.8 % vs 3.4–3.5 % (attached).
  Ridges @50 m is about at noise (6.25 vs 6.22).
- Diagnosis: B2σ has a systematic speed-up deficit over the ridges aloft compared with A1σ. Mean |U| in the ridges band at 150 m is
  A1σ 8.13, B2σ 7.95 m/s (−0.18 m/s, −1.8 %), whereas point-sampled B2 vs A1 was +0.04 m/s. At 100 m it is 6.64 vs 6.49.
  The low-speed fraction (|U| < 0.7 × inlet) also diverges: ridges 150 m 32.0 % (A1σ) vs 34.4 % (B2σ); lee 150 m 66.2 % vs 62.5 %.
  So with smoothed terrain, the coarser B2 vertical grid changes the ridge-top/lee flow topology more than it did with point-sampled terrain.
  This is one case (Perdigão, 225°) and one noise-floor estimate.

**Terrain effect A1σ − A1 (informational)**: larger than the noise floor everywhere. All points: ridges 7.9 / 10.0 / 11.3 % at 50/100/150 m,
lee 6.3 / 7.7 / 9.4 %. Attached points: ridges 5.2 / 3.8 / 4.0 %, lee 3.1 / 3.3 / 3.1 %, upstream 3.1 / 2.5 / 2.3 %.
So the σ=1.2 / σ=4 sampling moves the LR flow by more than the mesh-resolution noise does, mostly in separated/low-speed regions.
Mean ridge-band |U| rises by +0.04 / +0.28 / +0.39 m/s at 50/100/150 m.

**Terrain** (LR surface interpolated bilinearly to every HR 30 m vertex in the AoI):

| metric | A1 (point-sampled) | A1σ (σ=1.2 px) |
|---|---|---|
| RMS LR−HR | 5.06 m | 5.56 m |
| max \|LR−HR\| | 27.8 m | 27.4 m |
| p99 \|LR−HR\| | 15.7 m | 16.6 m |
| AoI max elevation (HR 543.8) | 539.7 m | 532.2 m |
| area with slope > 0.3 (HR 30.4 %) | 15.9 % | 14.3 % |

Crest lowering vs the 5 m DEM (A1 → A1σ):
- −2 km section: ridge 1 −6.7 → −7.3 m; ridge 2 −18.9 → −22.0 m
- 0 km section: ridge 1 −12.0 → −13.2 m; ridge 2 −12.1 → −15.2 m
- +2 km section: ridge 1 −1.3 → −5.3 m; ridge 2 −12.6 → −15.5 m

The HR mesh is within 0.9 m of the DEM on every section/ridge. So σ=1.2 adds 0.6–4.0 m of crest lowering on top of the point-sampled lowering.

## Phase 2 — LR pipeline

### Findings while collecting HR metadata (read-only rsync of census CSVs + 1349 pipeline_metadata.json to /mnt/d/CFD_dataset_LR/hr_cluster_meta)
- census.csv: 1349 cases, has_fields==1: 1342, converged==1: 754.
- **HR cluster cases were NOT all generated with the same terrain_mesh:** 955 with v1.1.0 (smooth-step, clamp_target, [west,east])
  and **394 with v1.0.0** (old `blend_target`/kernel smoothing, [east,west]). All: nx=361, 76 z-cells, smoothing_sigma 0.
  LR uses v1.1.0 (+ patches) for all cases, as decided for the LR study and as in the synced HR terrain_config.yaml.
  Consequence: for the 394 v1.0.0 partners the LR buffer terrain differs from HR, and the AoI near its edges too (Perdigão
  old-vs-1.1.0 comparison: buffer up to 96 m, AoI up to 4.5 m). Reproducing them exactly would need the e379ca5-era generator; NOT done
  (bigger change). The run list carries `hr_tm_version` so these can be filtered/flagged in training. **Decision needed from you.**
- HR cluster cases show latest_time/last_iter 20000 for non-converged cases (e.g. case_00001), i.e. HR was continued past 15000
  for some cases. LR keeps the fixed endTime 15000 cap as instructed.

### terrain_mesh patch (Phase 2.2) — DONE
- Branch `lr-patches` (commit d8c97dd), checked out as a **separate git worktree** at
  `~/1_CFD_Dataset/terrain_following_mesh_generator_lr`. The main checkout (branch refactor/boundary-treatment-smooth-step,
  editable-installed in `cfd_dataset`, with your uncommitted visualizer.py change) is untouched, so HR tooling is unaffected.
  LR code puts the worktree first on `sys.path` (smaller change than switching the installed package).
- New keys: `mesh.domain_height_override` (exact ceiling), `mesh.first_cell_height` (exact terrain-normal first layer).
- Per-call deep copy of all configs in `pipeline.run()` (double-add can no longer happen); `results['domain_height']` returned.
- `write_metadata`: easting/northing swap fixed; records roughness_smoothing_sigma + new mesh keys.
- **inletFaceInfo deviation from the brief (deliberate):** writing only `first_cell_height` makes the inlet profile WORSE, because
  abl_bc_generator then spreads the *config* z_grading over the remaining N−1 cells. Measured on a blockMesh'd B2σ case
  (H=6000, 61 levels), max |z_abl − z_mesh| over the inlet column:
  | inletFaceInfo content | max error |
  |---|---|
  | as in A/B tests (no first_cell_height) | 0.31 m |
  | first_cell_height + config z_grading (literal brief) | **4.53 m** (~1 cell) |
  | first_cell_height + remaining-layer grading (implemented) | **0.005 m** |
  So with `first_cell_height` set, `z_grading=` holds the remaining-layer grading actually given to blockMesh and the config
  grading is kept as `z_grading_config=` (abl_bc_generator is the only reader). Without the key, the file is byte-identical to before.
- Backward compatibility test (A1 config, Perdigão, rot 225 then 45, one shared config object): rot 225 blockMeshDict and
  inletFaceInfo **bit-identical** to the main checkout; rot 45 differs only in the ceiling (main 5142 m double-added, patched 5071 m).

### Phase 2 deliverables (all in CFD-dataset-4x, NOT committed — commit when you've reviewed)
| step | file(s) | status |
|---|---|---|
| 2.1 sync | coords.csv, configs/abl_bc_config.yaml, configs/terrain_config.yaml, postProcess/batch_process_npz.py, orchestrator.py copied verbatim from CFD-dataset (working tree). state/pipeline.db not copied. | done |
| 2.2 terrain_mesh | branch `lr-patches` d8c97dd (worktree `~/1_CFD_Dataset/terrain_following_mesh_generator_lr`) | done, tested |
| 2.3 run list | `build_lr_runlist.py` → `state/lr_runlist.csv` (1342 rows, has_fields==1, paired on (terrain_id, rotation), HR case number kept, rotation/H from cluster metadata) | done |
| 2.4 inputs | `generateInputs_lr.py` → `/mnt/d/CFD_dataset_LR/Data/terrain_<id>/rotatedTerrain_<rot>_deg/` (atomic .tmp→rename, skip existing, `--workers`, records `lr_inputs.json`); config `configs/terrain_config_lr.yaml` | done, 3 cases built |
| 2.5 cluster | `configs/taskmanager_config_lr.yaml` (128 ranks, 02:00:00, LR paths), `configs/orchestrator_config_lr.yaml` (300 s), `orchestrator_lr.py` (cluster path /projects/F202511947CPCAA2/2_CFD_Dataset_LR, cases /mnt/d/CFD_dataset_LR/openFoamCases, registry state/pipeline_lr.db) | done, local setup+mesh tested |
| 2.6 postProcess | `postProcess/batch_process_npz_lr.py` (defaults nz 61, aoi 0.17391, **fixed_nk 48**) | done, tested on B2 run |
| 2.7 gate + metadata | non-ortho gate in `orchestrator_lr.LRCaseGenerator.mesh_case` (>75 flag, >85 FAILED; recorded in case_status.json); npz metadata gets converged_residualControl, last_iteration, logf_* (all log_features fields incl. p/k/Uz/cont medlog/slope/spread; `postProcess/log_features.py` = verbatim copy of convcheck_20261015/log_features.py), nonortho, hr_case, z0/u* | done, tested |

Design: `orchestrator.py` and `batch_process_npz.py` stay byte-identical to HR; the `_lr` wrappers patch paths/configs/case
numbering/gate/metadata, so future HR fixes can be re-synced by copying.

Notes and deviations:
- **Grid fractions:** the brief's rounded 0.17391/0.65217 sum to 0.99999 and fail terrain_mesh's validation; the config uses the exact
  values A1 used (20/115, 75/115, 1/11.4). Same grid as A1/A1σ (verified identical to the A1sig config).
- **fixed_nk:** HR fixed_nk=64 tops out at a cell centre of 539.6 m (5000 m column). LR fixed_nk=47 → 493.9 m (too low), **48 → 561.6 m**
  (top face 598.6 m vs HR 577.0 m). Both scale with the column height H−z_ground, so the match holds for every case. Chosen 48.
- `converged` in the npz metadata keeps HR's lenient meaning (`batch_process_npz`: residualControl message OR all final residuals < 1e-3) so
  HR and LR keys mean the same; the strict flag is the new `converged_residualControl`.
- `features.csv` `doubled` is wrong for 189 tiles with min_elev < 0 (flags H=5000 as doubled). Run list recomputes it: excess = H − (5000 + max(min_elev,0)); **379** of the 1342 are doubled.
- 4 HR cases had no roughness map (`roughness_filename: null`, terrain 0394 ×2, 0412 ×2) → LR also runs them without one.
- With the easting/northing fix, LR pRefPoint and towerProfiles sit at the true domain centre (HR's were swapped, i.e. outside the domain).
  pRefPoint is unused (p is fixedValue at the outlet). The tower line still ends at z=5000 m (template), as in HR.
- `lr_inputs.json` records the 4x git rev (38df4de), but the LR code is uncommitted; commit before production.
- Input generation: ~43 s/case on 1 worker (with plots) → 1342 cases ≈ 16 h, ≈ 3 h with `--workers 6`.

### Local pipeline test on the 3 Phase-3 candidates (inputs + local mesh only; nothing copied/submitted)
Candidates: (a) `case_00104_terrain_0052_N50_018_E011_141_285deg` (HR converged at 7637, not doubled, elev std 88 m);
(b) `case_01270_terrain_0634_N37_116_E097_350_326deg` (worst double-add: H 10652.094 m vs 7827 intended, ratio 1.36);
(c) `case_01350_terrain_0678_N42_428_E140_971_251deg` (the restart test's own class-C "oscillating wake" case; coastal, min elev −5.8 m, 5 % water, HR non-ortho 83.6°).
Inputs were built into the production LR tree (deterministic, reusable); test cases were set up/meshed in a scratch dir.

| case | checkMesh | non-ortho LR (HR) | geometry | rotation | AoI vs HR (every 4th HR vertex) |
|---|---|---|---|---|---|
| a 00104 | OK, 806,725 cells | 56.1 (68.6) | PASS H 5237.690, f 4.2757 | PASS | xy 0.000 m, dz RMS 1.76 m, max 8.5 m, corr 0.9989, shift (0,0) |
| b 01270 | OK | 18.1 (30.5) | PASS H 10652.094, f 8.6956 | PASS | xy 0.000 m, dz RMS 0.53 m, max 8.0 m, corr 1.0000, shift (0,0) |
| c 01350 | OK | 62.6 (83.6) | PASS H 5000.000, f 4.0816 | PASS | xy 0.000 m, dz RMS 2.58 m, max 14.0 m, corr 0.9999, shift (0,0) |

Rendered case files checked: endTime 15000, writeInterval 5000, numberOfSubdomains 128, `#SBATCH --time=02:00:00`, checkMesh zmax == H.
Gate unit-tested (70° → ok, 80° → flag/DONE, 88° → FAILED). (`verify_lr_pairs.py` does these checks; its npz/run checks need Phase 3.)

### Inlet z0_eff / u* mismatch between LR and HR partners — DECISION NEEDED before production
abl_bc_generator sets u* from the inlet's geometric-mean z0 (`z0_eff_atInlet`), computed from the roughness sampled at the inlet faces.
LR samples it at 115 coarse inlet faces from the σ=4 roughness; HR at 360 faces from σ=1.25. Survey of 30 random run-list cases
(inputs built in scratch with `generateInputs_lr.py`, which records both values in `lr_inputs.json`):
- z0_eff LR/HR ratio: min 0.65, median 1.11, max 1.50 → u* change −8.1 % … +7.7 % (median +1.6 %); 10/30 cases > ±3 %.
- Smoke candidate (a) case_00104: 0.1235 vs 0.0557 (×2.2) → u* +12 %.
So by default the LR inflow profile differs from its HR partner by up to ~±10 % in u*, a systematic HR-vs-LR difference unrelated to resolution.
`generateInputs_lr.py --pin-z0-hr` replaces LR's z0_eff with the HR partner's value (read from the HR Data tree's inletFaceInfo, read-only),
as was done in all A/B/σ tests (pinned to 0.117857). **Recommendation: use `--pin-z0-hr` for production.** Not made the default because the brief
says "everything else as HR" and pinning is a new decision. Note the 3 inputs already in /mnt/d/CFD_dataset_LR/Data are UNPINNED: delete
them (LR tree only) and rebuild if you choose pinning (commands below).

## Phase 3 — SKIPPED (per your instruction). Exact commands

Run from `~/1_CFD_Dataset/CFD-dataset-4x`, env `cfd_dataset`, OpenFOAM sourced. Submits exactly 3 jobs (only the 3 candidate inputs exist in the LR tree).
```bash
cd ~/1_CFD_Dataset/CFD-dataset-4x
PY=~/miniconda3/envs/cfd_dataset/bin/python
. /usr/lib/openfoam/openfoam2512/etc/bashrc; export HWLOC_COMPONENTS=-opencl,-gl,-rsmi,-levelzero,-cuda,-nvml
A=case_00104_terrain_0052_N50_018_E011_141_285deg   # (a) normal, HR converged 7637
B=case_01270_terrain_0634_N37_116_E097_350_326deg   # (b) doubled, H 10652.094
C=case_01350_terrain_0678_N42_428_E140_971_251deg   # (c) coastal, restart-test class C

# 0. ONLY if you choose z0 pinning (recommended): rebuild the 3 inputs pinned (LR tree only)
rm -rf /mnt/d/CFD_dataset_LR/Data/terrain_0052_N50_018_E011_141 /mnt/d/CFD_dataset_LR/Data/terrain_0634_N37_116_E097_350 /mnt/d/CFD_dataset_LR/Data/terrain_0678_N42_428_E140_971
$PY generateInputs_lr.py --pin-z0-hr --cases $A $B $C
#    (without pinning the inputs already exist; generateInputs_lr.py just reports "exists")

# 1. LR cluster root (rsync only creates the last path component)
ssh deucalion mkdir -p /projects/F202511947CPCAA2/2_CFD_Dataset_LR

# 2. Dry run, then the real run: sets up the 3 cases (HR numbers), meshes locally (non-ortho gate),
#    copies + submits 3 jobs, and exits once all are submitted ("All local work done").
timeout 120 $PY orchestrator_lr.py --dry-run
$PY orchestrator_lr.py 2>&1 | tee state/orchestrator_lr_smoke.log

# 3. Wait (<= 2 h walltime each)
ssh deucalion 'squeue --me'          # or: $PY orchestrator_lr.py --audit-only

# 4. Fetch logs + last time step (incl. Cx/Cy/Cz from writeCellCentres) + slurm output
$PY -c '
import orchestrator_lr as lr; o = lr.orch
g = lr.LRCaseGenerator(template_path=str(o.TEMPLATE_PATH), input_dir=str(o.INPUT_DATA_DIR), output_dir=str(o.CASES_DIR),
                       cluster_path=o.CLUSTER_PATH, config_path=str(o.CONFIG_PATH))
g.fetch_multiple_results(sorted(o.CASES_DIR.glob("case_*")), extra_files=["slurm-*.out"])
'

# 5. Post-process LR to npz (nz 61, aoi 0.17391, fixed_nk 48 are the defaults)
$PY postProcess/batch_process_npz_lr.py /mnt/d/CFD_dataset_LR/openFoamCases -o /mnt/d/CFD_dataset_LR/dataset_smoke

# 6. HR partners' npz (read-only copy of 3 small dirs)
mkdir -p /mnt/d/CFD_dataset_LR/hr_npz_smoke
for c in $A $B $C; do rsync -a deucalion:/projects/F202511947CPCAA2/dataset/data/$c /mnt/d/CFD_dataset_LR/hr_npz_smoke/; done

# 7. All Phase 3 checks (geometry, first layer, rotation, AoI alignment at every 4th HR vertex, npz shapes + crops,
#    converged/iterations/wall/core-h + extrapolation to 1342)
$PY verify_lr_pairs.py /mnt/d/CFD_dataset_LR/openFoamCases/case_* \
    --lr-npz /mnt/d/CFD_dataset_LR/dataset_smoke/data --hr-npz /mnt/d/CFD_dataset_LR/hr_npz_smoke
```
Notes:
- Step 6 must run in the same shell as the A/B/C assignments: with them unset, the loop runs zero times (checked), but don't
  "fix" it into a bare rsync of `dataset/data/`, which would copy the whole HR npz dataset.
- The HR npz on the cluster were written 2026-06-10 by `/projects/F202511947CPCAA2/4_postProcess/batch_process_npz.py`. Check that this copy
  has the terrain_map transpose fix before comparing maps (the verifier only uses shapes and crop indices from them).

Cost estimate (NOT measured on the cluster): HR ran at ~1.5 s/iteration on 128 ranks (case_00104: 7637 it in 3.3 h; 01270 / 01350:
15000 it in 6.3 / 5.6 h; HR walltime 10 h). With 12x fewer cells and the same per-cell cost, LR would run at ~0.12 s/it, so the
15000-it cap ≈ 0.5 h ≈ 64 core-h worst case per job. But 128 ranks on 0.8 M cells (6.3 k cells/rank) will scale worse: expect
0.15–0.3 s/it. The 2 h walltime holds up to 0.48 s/it at the cap. Locally (12 cores) B2 ran 0.64 s/it. Rough total:
1342 × 20–65 core-h ≈ 30–90 k core-h (HR ≈ 1342 × 600–800 core-h). Step 7 replaces this with measured numbers.

## Addendum — comparison plots (point-sampled vs σ=1.2 sampling), added on request
Script `benchmarking/lr_mesh_sensitivity/sigma_plots.py`, plus `sections.py --ref A1 A1 A1sig B2sig` (station table in `runs/sigma_sections.md`). Figures in `benchmarking/lr_mesh_sensitivity/report/`:
- `sigma_terrain_sections.png`: DEM / HR / A1 / A1σ along the −2/0/+2 km sections, with a ridge zoom.
- `sigma_terrain_maps.png`: elevation error vs HR for A1 and A1σ, A1σ−A1, slope maps.
- `sigma_flow_maps.png`: |U| at 50/100/150 m AGL for HR, A1, A1σ, B2σ.
- `sigma_flow_diff_maps.png`: A1σ−A1, B2σ−A1σ, noise floor, A1−HR, A1σ−HR.
- `sec{-2,+0,+2}km_refA1_contours.png` / `_profiles.png`: vertical sections and station profiles.

New finding: σ sampling does not move LR closer to HR on this case. |U| RMS vs HR (HR 4×4 block-averaged, % of 10 m/s) at 50 / 100 / 150 m AGL:

| case | 50 m | 100 m | 150 m |
|---|---|---|---|
| A1 | 11.1 (bias +1.4) | 10.9 (+0.9) | 11.3 (+1.2) |
| A1σ | 12.0 (+2.2) | 12.4 (+2.6) | 13.5 (+3.4) |
| B2σ | 11.1 (+2.3) | 11.1 (+2.3) | 11.6 (+2.8) |

Most of the A1σ−A1 change is in the ridge-top / lee wake region (x ≈ 3–5 km, rows 3.8–9 km), where A1σ's wake is shallower and faster.

## Round 2 — your decisions (2026-10-16): B2σ accepted, z0 pin check, old-boundary ordering
No new simulations, no cluster access, no production. Overnight safety rules still apply.

### 1. B2σ and A1σ vs HR, from the existing Phase 1 runs (`benchmarking/lr_mesh_sensitivity/runs/sigma_vs_hr.md`)
HR reference: `Validation/baseline_Z0map`, converged by residualControl at iteration 9314. It is 4×4 block-averaged onto the LR AoI cells.
It was meshed with the old boundary treatment (commit e379ca5), so these are context numbers, not a like-for-like noise test.

|U| difference RMS vs HR, % of 10 m/s, all points:

| pair | height | entrance 0-15 | upstream 15-30 | ridges 30-48 | lee 48-75 | AoI |
|---|---|---|---|---|---|---|
| A1σ − HR | 50 m | 7.04 | 10.27 | 15.52 | 12.39 | 12.00 |
| A1σ − HR | 100 m | 4.07 | 6.54 | 17.80 | 13.40 | 12.35 |
| A1σ − HR | 150 m | 2.14 | 3.60 | 19.45 | 15.56 | 13.47 |
| **B2σ − HR** | 50 m | 6.46 | 10.01 | 14.38 | 11.08 | 11.06 |
| **B2σ − HR** | 100 m | 3.92 | 6.02 | 15.63 | 12.35 | 11.13 |
| **B2σ − HR** | 150 m | 2.18 | 3.28 | 15.79 | 14.10 | 11.60 |
| A1 − HR (point-sampled) | 50 m | 6.71 | 9.30 | 14.23 | 11.67 | 11.13 |
| A1 − HR (point-sampled) | 100 m | 3.95 | 5.79 | 14.85 | 12.39 | 10.87 |
| A1 − HR (point-sampled) | 150 m | 2.41 | 3.70 | 15.40 | 13.59 | 11.28 |
| B2 − HR (point-sampled) | 50 m | 6.40 | 8.31 | 15.02 | 13.04 | 11.72 |
| B2 − HR (point-sampled) | 100 m | 3.86 | 5.33 | 15.94 | 13.84 | 11.78 |
| B2 − HR (point-sampled) | 150 m | 2.43 | 3.70 | 16.78 | 14.88 | 12.30 |

Attached points (HR |U| ≥ 70 % of the inlet law):

| pair | height | entrance 0-15 | upstream 15-30 | ridges 30-48 | lee 48-75 | AoI |
|---|---|---|---|---|---|---|
| A1σ − HR | 50 m | 4.19 | 7.30 | 10.48 | 12.80 | 8.98 |
| A1σ − HR | 100 m | 2.36 | 4.10 | 7.42 | 13.92 | 7.70 |
| A1σ − HR | 150 m | 1.83 | 2.84 | 6.81 | 13.56 | 7.07 |
| **B2σ − HR** | 50 m | 3.98 | 6.91 | 10.22 | 11.35 | 8.25 |
| **B2σ − HR** | 100 m | 2.30 | 3.82 | 7.15 | 12.86 | 7.19 |
| **B2σ − HR** | 150 m | 1.90 | 2.72 | 6.48 | 12.90 | 6.74 |
| A1 − HR (point-sampled) | 50 m | 4.41 | 6.65 | 10.25 | 13.61 | 9.22 |
| A1 − HR (point-sampled) | 100 m | 2.68 | 4.06 | 7.49 | 15.09 | 8.21 |
| A1 − HR (point-sampled) | 150 m | 2.26 | 3.45 | 7.40 | 14.80 | 7.78 |
| B2 − HR (point-sampled) | 50 m | 4.19 | 6.30 | 10.52 | 13.82 | 9.28 |
| B2 − HR (point-sampled) | 100 m | 2.73 | 4.01 | 8.32 | 15.06 | 8.36 |
| B2 − HR (point-sampled) | 150 m | 2.30 | 3.48 | 7.98 | 14.52 | 7.80 |

B2σ − HR whole-AoI RMS per height, the same numbers as the panels in `report/sigma_flow_diff_maps.png` (a B2σ − HR column was added there):
- 50 m: 11.06 % (bias +2.30)
- 100 m: 11.13 % (+2.26)
- 150 m: 11.60 % (+2.80)

On this case, B2σ is closer to HR than A1σ in every band × height except entrance at 150 m (all points 2.18 vs 2.14, attached 1.90 vs 1.83). With attached points only, B2σ is the closest of all four LR runs to HR over the whole AoI (6.7–8.3 %).

Convergence:

| run | stopped by | final iteration | last field above 1e-5 |
|---|---|---|---|
| A1 | residualControl ("SIMPLE solution converged") | 9413 | k (it 9412) |
| A1σ | residualControl | 8989 | k (it 8988) |
| B2 | residualControl | 4156 | k (it 4155) |
| B2σ | residualControl | 4098 | k (it 4097) |

**A1σ stopped through residualControl, not on a plateau.** Its k residual was still falling steadily when it crossed 1e-5. Median k residual by window:
- iterations −2000…−1000: 6.1e-5
- −1000…−500: 2.6e-5
- last 200: 1.1e-5

U, p and epsilon had been below 1e-5 since iterations 7623–8244 (epsilon 6714) and were still decreasing (final 2.6e-6 to 4.0e-6). This says nothing about a field-level drift after the stop; the A/B non-uniqueness result still applies.

### 2. `--pin-z0-hr`: pins only the inlet profile. The wall z0 field is untouched. OK to use.
Checked in the code and by building case_00104 both ways in scratch, then diffing the files:
- **What the flag changes:** only the `z0_eff_atInlet=` line of `0/include/inletFaceInfo.txt` (0.123542 → HR 0.055743).
- **What follows from that line:** abl_bc_generator derives u\* from it (0.5972 → 0.5339 m/s) and the inlet U, k and epsilon profiles from u\* and that z0 (`inletU`, `inletK`, `inletEpsilon` all differ).
- **What stays the same:** the wall roughness. `0/include/z0Values` (the σ=4 smoothed map used by the nut/epsilon wall functions through `z0 #include "include/z0Values"`) is byte-identical between the two builds, and so is `0/nut`.

So it does exactly what you specified, and production should use `--pin-z0-hr`.

### 3. Old-boundary-treatment cases last
- **Run list reordered:** `state/lr_runlist.csv` is now sorted by `old_boundary`, then HR case number. There is a new column `old_boundary` (1 = HR partner meshed with terrain_mesh 1.0.0).
  - 950 new-treatment cases first, 392 old-treatment cases last. 394 HR cases were meshed with 1.0.0, but 2 of them have no fields and are not in the run list (case_00561, case_00698).
  - Values are unchanged; I checked row by row. The previous order is kept in `state/lr_runlist_by_casenum.csv`.
- **⚠ The orchestrator does not follow this order yet:**
  - `generateInputs_lr.py --all` builds inputs in CSV order.
  - But `orchestrator_lr.setup_pending_cases` sorts pending cases by case number (`pending.sort(key=lambda i: i["case_num"])`). As written it would still set up old-treatment cases first.
  - The fix is one line: sort by run-list position instead of case number. Per "no code changes for this yet" I haven't made it. Say if you want it.
  - Re-running `build_lr_runlist.py` would also regenerate the CSV in case-number order without the new column.
- **Old vs new treatment on one case:** `case_00001_terrain_0001_S30_735_E023_866_105deg`, HR grid 361×361, HR config, meshed in scratch with both versions.
  - **Versions used:** 1.0.0 = commit 73d5bce (via `git archive` into scratch, nothing changed in the repo); 1.1.0 = the installed main checkout.
  - **Reproduction check:** 1.0.0 reproduces the HR Data tree's `terrain_map.npz` for this case bit for bit (max |Δz| 0.0 m), so the comparison is against what HR actually ran.
  - **Inside the AoI** (vertices 30–330):
    - Overall: max |Δz| 9.64 m, RMS 0.17 m. 1116 of 90601 vertices differ by more than 1 cm.
    - Almost all of it is on the AoI's outermost vertex ring (rows/columns 30 and 330): max 9.6 m, RMS 1.44 m.
    - One vertex (30 m) inside the ring: max 0.13 m, 19 isolated vertices, RMS 0.001 m. The interior is otherwise identical.
  - **Where they start to differ:**
    - Differences start at the domain edge itself: 6.2 m at the inlet row, 2.3 m at the outlet row.
    - They continue through the whole buffer, up to 54 m (whole-domain RMS 3.0 m). In the streamwise direction, the largest row values are 7–8.5 km from the inlet edge (up to 48 m) and about 4 km downstream of the AoI (25 m).
    - They stop one vertex inside the AoI edge, i.e. 10.53 km in from each 30 km domain edge.
    - Both the streamwise and cross-stream buffers differ.
  - **Implication for LR:** LR AoI vertices are every 4th HR vertex, so the LR AoI boundary ring (LR vertices 20 and 95) sits exactly on the HR ring that differs.
    - Inside the AoI, the LR terrain of an old-treatment pair matches HR's to ≤ 0.13 m apart from that ring.
    - The flow, however, sees up to ~50 m different upstream buffer terrain, so these pairs carry an inflow difference unrelated to resolution.
    - Ordering them last, with the flag, lets you drop or treat them separately.

## Round 2 — Phase 2 + Phase 3 PASS/FAIL and cost per case

| item | result | note |
|---|---|---|
| Phase 1 decision | **B2σ accepted by you** | it failed the strict noise rule (ridges 100–150 m); vs HR it is closer than A1σ (above) |
| 2.1 sync from HR repo | PASS | 5 files verbatim; no pipeline.db copied |
| 2.2 terrain_mesh patch (`lr-patches` d8c97dd) | PASS | bit-identical HR behaviour without the new keys; inlet z matches blockMesh to 0.005 m |
| 2.3 run list from cluster metadata | PASS | 1342 cases, H/rotation from HR metadata; now ordered with `old_boundary` last |
| 2.4 separate LR tree / cluster path / registry / HR case numbers | PASS | |
| 2.5 cluster settings (1 case/job, 128 ranks, 02:00:00, 300 s) | PASS | rendered files checked |
| 2.6 post-processing (aoi 0.17391, nz 61, fixed_nk 48) | PASS (local) | LR top cell 561.6 m vs HR 539.6 m; run on real LR output only in Phase 3 |
| 2.7 non-ortho gate + converged/log_features in metadata | PASS (unit / local) | |
| `--pin-z0-hr` | PASS | pins only the inlet profile; wall z0 untouched |
| Phase 3 (a) case_00104 | SKIPPED (cluster) | input-side local checks PASS |
| Phase 3 (b) case_01270 doubled | SKIPPED (cluster) | input-side local checks PASS |
| Phase 3 (c) case_01350 coastal | SKIPPED (cluster) | input-side local checks PASS |
| orchestrator follows the new run-list order | **NOT YET** | one-line change, pending your OK |

**Cost per case. Not measured on the cluster; Phase 3 step 7 measures it.**
- **Measured locally (B2σ, Perdigão, 806,725 cells, 12 ranks):**
  - 0.63 s/iteration = 7.6 core-s/iteration.
  - Converged at 4098 iterations: 0.72 h wall, 8.6 core-h.
  - At the 15000-iteration cap: 31.5 core-h.
- **Extrapolated to the cluster (128 ranks, ~6.3 k cells/rank, worse scaling):**
  - Expect 0.15–0.3 s/iteration, i.e. 20–65 core-h per case (4–15 k iterations).
  - 1342 cases ≈ 30–90 k core-h (HR ≈ 600–800 core-h per case).
  - Walltime 02:00:00 covers the 15000 cap up to 0.48 s/iteration.

## Round 3 (2026-10-16): run-list order, z0 smoothing space, legacy boundary, Phase 3 commands
No production, no cluster access, no jobs submitted.

### 1. orchestrator_lr.py follows state/lr_runlist.csv order — DONE
- `setup_pending_cases` now sorts by run-list position instead of HR case number. HR case numbers are still used for the names.
- `LRCaseGenerator.list_cases_by_status` re-sorts the base class's name-sorted lists by run-list position, so meshing and submission follow the same order. Unit-checked: case_00005 → case_00104 → case_00001 → case_00002 (the last two are old_boundary).

### 2. Roughness smoothing and inlet z0 — how it works
- **Smoothing is linear in z0.** `terrain_processor.extract_rotated_rmap` runs `smooth_terrain_for_cfd`: a Gaussian with σ in raster px on z0 itself, NaNs nearest-filled first. That is an arithmetic local mean.
- **Inlet z0 (`z0_eff_atInlet`, from `blockmesh_generator.save_inlet_face_info`):**
  - One sample per inlet ground face, taken at the face's first corner vertex (`points[j,i]` of the inlet row), not at the face centre.
  - Each sample is a bilinear interpolation of the smoothed raster, floored at 0.0002 m.
  - z0_eff is the **geometric mean** over the inlet faces: 360 for HR, 115 for LR.
  - u\* = U_ref·κ / ln(1 + z_ref/z0_eff) in abl_bc_generator.
- **Wall z0 (`0/include/z0Values`):** bilinear on the same smoothed raster at every ground-face centre, floored at 0.0002.
- **New option on lr-patches (commit 30317a5):** `terrain.roughness_smoothing_space: linear | log`.
  - `log` computes exp(Gaussian(ln max(z0, 0.0002))), i.e. a local geometric mean.
  - The default is `linear`, so HR is unchanged: the default build is bit-identical to installed 1.1.0 (checked on case_00001: blockMeshDict, z0Values, inletFaceInfo, terrain and roughness maps).
  - LR config `configs/terrain_config_lr.yaml` now sets `roughness_smoothing_space: log`.

case_00104 (HR partner z0_eff 0.055743, unchanged in every row below). Inlet z0_eff is the geometric mean over inlet faces; AoI log-mean is the geometric mean of z0 at the AoI ground cell centres (HR 300×300, LR 75×75):

| variant | inlet faces | inlet z0_eff | inlet faces with z0 > 0.5 m | AoI log-mean z0 | AoI arithmetic mean z0 |
|---|---|---|---|---|---|
| HR raw (σ=0) | 360 | 0.0420 | 15 % | 0.497 | 1.184 |
| **HR as run (σ=1.25, linear)** | 360 | **0.0557** | 16 % | **0.522** | 1.184 |
| HR σ=1.25, log | 360 | 0.0415 | 13 % | 0.461 | 1.127 |
| LR raw (σ=0) | 115 | 0.0557 | 18 % | 0.679 | 1.184 |
| **LR σ=4, linear (old LR)** | 115 | **0.1235** | 21 % | **0.747** | 1.185 |
| **LR σ=4, log (new LR)** | 115 | **0.0577** | 13 % | **0.537** | 0.976 |

**Why 0.1235 vs 0.0557.** The z0 map at this inlet is strongly bimodal: forest at 2–3 m, fields and grass at 0.03–0.1 m, a little water at 0.0002 m. The geometric mean is set by the low values.
- Linear smoothing at σ=4 px (~34 m) blends forest edges into the neighbouring fields. Low z0 values near forest rise by an order of magnitude, while the arithmetic mean is conserved (1.18 in every linear row).
- That raises the LR geometric mean ×2.2 (0.0557 → 0.1235). HR's σ=1.25 raises it only ×1.33 (0.0420 → 0.0557).
- The coarser LR inlet sampling (115 points instead of 360) also adds ×1.33 for this case (raw: 0.0420 → 0.0557). That is sampling noise of a bimodal field and can go either way case by case.
- With log smoothing, LR's own inlet z0 is 0.0577 vs HR 0.0557: u\* +0.5 % unpinned, vs +12 % with linear smoothing.
- In the AoI, the wall z0 log-mean goes from 1.43× HR (linear) to 1.03× HR (log).
- Production still uses `--pin-z0-hr`, which makes the inlet exact. Log smoothing matters mainly for the wall z0 field, which pinning does not touch.

### 3. boundary_treatment: legacy on lr-patches (commit 30317a5)
- `boundary.boundary_treatment: smooth_step` (default, 1.1.0) or `legacy`.
  - `legacy` loads the 1.0.0 boundary keys into `LegacyBoundaryConfig` (the verbatim 1.0.0 dataclass).
  - It runs `terrain_mesh/boundary_treatment_legacy.py`, a verbatim copy of 1.0.0's `boundary_treatment.py` (commit 73d5bce) with only the config import changed.
  - All LR patches (domain-height override, first cell, log z0, config copies) still apply.
  - Metadata records `boundary_treatment: legacy` and the 1.0.0 keys.
- **Verified on case_00001 (HR config with `boundary_treatment: legacy`):**
  - terrain_map.npz (all arrays) is identical to the 1.0.0 output and to the HR Data tree's file (max |Δ| 0.0).
  - blockMeshDict, z0Values, inletFaceInfo.txt and roughness_map.npz are byte- or array-identical to the 1.0.0 output.
- **LR use:**
  - `generateInputs_lr.py` gives rows with `old_boundary == 1` a `boundary_treatment: legacy` block filled from the HR partner's own cluster metadata (all 394 share one set of settings).
  - `lr_inputs.json` records `boundary_treatment` and `roughness_smoothing_space`.
- **LR case_00001 vs its HR partner's treated terrain** (HR-config legacy run on the LR grid with σ_DEM=0, which equals HR at every 4th AoI vertex exactly):

  | | buffer RMS | buffer max | AoI RMS | AoI max |
  |---|---|---|---|---|
  | LR legacy | 0.59 m | 5.8 m | 1.40 m | 11.7 m |
  | LR smooth_step | 6.12 m | 52.8 m | 1.40 m | 11.7 m |

  The remaining legacy difference is the σ=1.2 DEM sampling, the same in the AoI for both.

### LR smoke inputs rebuilt
The 3 Phase 3 inputs in `/mnt/d/CFD_dataset_LR/Data` were deleted and rebuilt (LR tree only) with `--pin-z0-hr`, log z0 and terrain_mesh 30317a5. All three are new-treatment partners. `verify_lr_pairs.py` input-side checks pass:

| case | geometry | rotation | AoI |
|---|---|---|---|
| a 00104 | PASS | PASS | PASS (corr 0.9989) |
| b 01270 | PASS (H 10652.094) | PASS | PASS (corr 1.0000) |
| c 01350 | PASS | PASS | PASS (corr 0.9999) |

z0 used (HR) / LR own: 0.0557 / 0.0577; 0.0104 / 0.0114; 0.0002 / 0.0002. `/mnt/d/CFD_dataset_LR/openFoamCases` and `state/pipeline_lr.db` do not exist yet.

### 4. Phase 3 smoke test — exact commands (this supersedes the earlier Phase 3 block; step 0 is no longer needed)
Everything runs on your **local WSL machine** (the orchestrator talks to Deucalion over ssh) except the lines marked **[deucalion]**. The orchestrator can submit at most 3 jobs: only these 3 inputs exist in the LR tree, and `--job-threshold 3` caps it further.
```bash
cd ~/1_CFD_Dataset/CFD-dataset-4x
PY=~/miniconda3/envs/cfd_dataset/bin/python
. /usr/lib/openfoam/openfoam2512/etc/bashrc; export HWLOC_COMPONENTS=-opencl,-gl,-rsmi,-levelzero,-cuda,-nvml
A=case_00104_terrain_0052_N50_018_E011_141_285deg   # (a) normal
B=case_01270_terrain_0634_N37_116_E097_350_326deg   # (b) domain-height doubled, H 10652.094
C=case_01350_terrain_0678_N42_428_E140_971_251deg   # (c) coastal, class C

# 1. LR cluster root (rsync creates only the last path component)
ssh deucalion mkdir -p /projects/F202511947CPCAA2/2_CFD_Dataset_LR

# 2. Dry run (no changes; it does ssh to count your jobs), then the real run.
#    Real run: sets up the 3 cases with HR numbers, meshes them locally (blockMesh + checkMesh + non-ortho gate),
#    then ~5 min later copies and submits 3 jobs and exits with "All local work done. 3 job(s) still on cluster."
timeout 120 $PY orchestrator_lr.py --dry-run --job-threshold 3
$PY orchestrator_lr.py --job-threshold 3 2>&1 | tee state/orchestrator_lr_smoke.log
grep -h '"job_id"' /mnt/d/CFD_dataset_LR/openFoamCases/case_*/case_status.json     # note the 3 job IDs

# 3. Wait (walltime 2 h each)
ssh deucalion 'squeue --me'

# 4. When all 3 have finished: fetch logs, last time step (incl. Cx/Cy/Cz), slurm output
$PY -c '
import orchestrator_lr as lr; o = lr.orch
g = lr.LRCaseGenerator(template_path=str(o.TEMPLATE_PATH), input_dir=str(o.INPUT_DATA_DIR), output_dir=str(o.CASES_DIR),
                       cluster_path=o.CLUSTER_PATH, config_path=str(o.CONFIG_PATH))
g.fetch_multiple_results(sorted(o.CASES_DIR.glob("case_*")), extra_files=["slurm-*.out"])
'

# 5. Post-process LR to npz (nz 61, aoi 0.17391, fixed_nk 48 are the defaults)
$PY postProcess/batch_process_npz_lr.py /mnt/d/CFD_dataset_LR/openFoamCases -o /mnt/d/CFD_dataset_LR/dataset_smoke

# 6. HR partners' npz (read-only copy of 3 small dirs; same shell, so A/B/C are set)
for c in $A $B $C; do rsync -a deucalion:/projects/F202511947CPCAA2/dataset/data/$c /mnt/d/CFD_dataset_LR/hr_npz_smoke/; done

# 7. All Phase 3 checks + cost extrapolation
$PY verify_lr_pairs.py /mnt/d/CFD_dataset_LR/openFoamCases/case_* \
    --lr-npz /mnt/d/CFD_dataset_LR/dataset_smoke/data --hr-npz /mnt/d/CFD_dataset_LR/hr_npz_smoke

# 8. [deucalion] billed wall time and core-hours (replace the IDs with the 3 from step 2)
sacct -X -j JOB1,JOB2,JOB3 --format=JobID,JobName%45,State,Elapsed,AllocCPUS,CPUTimeRAW,AllocTRES%50
```

**Reading wall time and core-hours:**
- **Billed, whole job** (step 8):
  - `Elapsed` is the job's wall time: decomposePar + simpleFoam + reconstructPar + writeCellCentres.
  - **core-h = CPUTimeRAW / 3600**, which equals Elapsed × AllocCPUS.
  - AllocCPUS is what Slurm reserved; on an exclusive node it can exceed the 128 ranks. `AllocTRES` shows `billing=`, which is what the project is charged.
  - `State` should be COMPLETED. TIMEOUT means it hit the 2 h walltime.
- **Solver only** (step 7, `run` line per case):
  - Wall time is the last `ClockTime` in `log.simpleFoam`. Core-h = ClockTime × 128 / 3600.
  - The line also shows `converged True/False` (residualControl) and the last iteration.
  - The last line extrapolates the mean to 1342 cases.
  - By hand: `grep -E "^Time =|ClockTime|SIMPLE solution converged" log.simpleFoam | tail -3`.
- **Production estimate:** use the sacct (billed) numbers. If step 8 shows Elapsed ≫ ClockTime, the overhead is decompose/reconstruct.

## Phase 3 smoke test — RESULTS (run by you 2026-10-16, jobs 2082901–2082903)

| check | (a) case_00104 normal | (b) case_01270 doubled | (c) case_01350 coastal C |
|---|---|---|---|
| geometry: H == HR (0.1 m), first layer 0.04H/49, checkMesh zmax | PASS (5237.690) | PASS (10652.094) | PASS (5000.000) |
| rotation | PASS 285 | PASS 326 | PASS 251 |
| AoI alignment vs HR (every 4th HR vertex) | PASS: xy 0.000 m, dz RMS 1.76 m, corr 0.9989, shift 0 | PASS: 0.000 m, 0.53 m, 1.0000, 0 | PASS: 0.000 m, 2.58 m, 0.9999, 0 |
| npz shape / crop / corners | PASS: LR 75×75×48 vs HR 300×300×64, crops 20:95 / 30:330 | PASS (LR only: no HR npz yet) | PASS (LR only: no HR npz yet) |
| non-ortho gate | ok 56.1° | ok 18.1° | ok 62.6° |
| converged (residualControl 1e-5) | **yes, 3744 it** (HR 7637) | **yes, 3046 it** (HR: 15000 cap) | no, 15000 cap (HR: 15000 cap) |
| solver wall (ClockTime) | 8.9 min | 8.0 min | 32.7 min |
| job Elapsed / billed core-h (sacct, 128 cpus, billing=128) | 10:27 / **22.3** | 9:45 / **20.8** | 34:25 / **73.4** |

- **npz files:** all 3 are complete and NaN-free. Metadata carries `converged_residualControl` (False for c, while HR's lenient `converged` says True), `last_iteration`, `nonortho_*`, `logf_*`, `hr_case` and the z0/u\* inputs.
- **Caveat for (a):** the HR npz used came from the pre-transpose-fix script. Only shapes and crop indices are compared, which that bug doesn't affect.
- **HR npz for (b) and (c)** were never produced. They will come from your `dataset_v2` re-run (old script lacked the transpose fix; 256 npz were stale and 557 missing).
- **Speed:** 0.13–0.16 s/iteration on 128 ranks, about 10× faster per iteration than HR. Decompose, reconstruct and writeCellCentres add ~1.5 min per job.

**Cost per case and extrapolation** (billed sacct core-h):
- Converged cases ≈ 21 core-h. Cases hitting the 15000 cap ≈ 73 core-h.
- Smoke mean: 38.8 core-h/case → ~52 k core-h for 1342 cases.
- Weighted by HR's own classes (754 converged, 588 capped): ≈ **60 k core-h**. This is conservative, because LR converged where HR did not (case b).
- Range: ~28 k (all converge) to ~98 k (all capped).
- HR for comparison: ≈ 600–800 core-h per case.
- **Walltime:** the worst case (15000 iterations) took 34 min of the 2 h limit. A 01:00:00 limit would still leave ~75 % margin and might queue faster. Not changed.

## Round 4 (2026-10-16): loop tuning, disk, cluster npz, per-case endTime, parallel inputs
No new cluster jobs; the cluster npz test ran on the login node (3 cases, 8 s). Production NOT launched.

1. **Loop tuning:**
   - `configs/orchestrator_config_lr.yaml`: job_threshold 25, setup_batch 25, mesh_batch 25, low_water_mark 10, check_interval_seconds 120.
   - taskmanager: mesh_workers 6, walltime 01:00:00.
   - Measured meshing: 10 cases in 51 s with 6 workers, i.e. 5.1 s/case. All gates ok (36–73°).
   - Local prep (mesh + upload) ≈ 12 s/case vs the cluster's ~70 cases/h at 25 slots, so the local side keeps up.
2. **Disk:**
   - `LRCaseGenerator.copy_and_submit` deletes the local `constant/polyMesh` once sbatch has returned a job id. Deletions are guarded to the LR cases dir and logged to `state/polymesh_deletions.log`.
   - Tested with a mocked sbatch: success → mesh deleted and logged; sbatch failure → mesh kept; path outside the LR tree → refused.
   - Applied to the 3 smoke cases: openFoamCases is 400 MB total, which still includes the earlier full fetch of their final time step.
   - Completion tracking still works: `--audit-only` moved the jobs from PENDING to COMPLETED and `--status` shows complete=3.
   - New `fetch_lr_logs.py` fetches only `log.*`, `slurm-*.out` and the cluster `case_status.json`. No time steps and no postProcessing are fetched.
     - The cluster `case_status.json` is saved as `case_status.remote.json`. It is the pre-sbatch copy, and overwriting the local one with it would make the orchestrator re-submit the case.
     - It refreshes job states first and by default fetches only finished jobs.
3. **`postProcess/lr_npz_cluster.sbatch`:**
   - Runs `batch_process_npz_lr.py` over `/projects/F202511947CPCAA2/2_CFD_Dataset_LR` → `…/2_CFD_Dataset_LR/dataset/data` and skips cases that already have `fields.npz`.
   - The scripts are already copied to `…/2_CFD_Dataset_LR/postProcess/`.
   - Login-node test vs the local smoke npz: **all arrays bit-identical** (Ux, Uy, Uz, k, dem, h_agl, roughness). The metadata is identical except for last-digit floating-point differences (~1e-17) in some `logf_*` statistics.
   - Two fixes were needed for this:
     - `job_id` now falls back to the `slurm-<id>.out` name, because the cluster `case_status.json` predates sbatch.
     - Without LaTeX (Deucalion), the thumbnail drops usetex and Computer Modern. Thumbnails are produced, with no font-warning flood, and the npz are unaffected.
   - Re-running into the same output skipped all 3.
4. **endTime per case = the HR partner's** (read from each HR `system/controlDict` on the cluster, stored in the new run-list column `hr_end_time`):
   - **1337 cases use 15000 and 5 use 20000**: cases 1, 2, 3, 4, 10, all old-boundary.
   - `LRCaseGenerator.setup_case` renders that endTime. Tested: case_00001/00002 → 20000, the others → 15000, and the default is restored.
   - A 20000-iteration LR case ≈ 0.13 s/iteration × 20000 + 1.5 min ≈ 45 min, within the 1 h walltime.
   - Note: re-running `build_lr_runlist.py` would drop the hand-made columns and the ordering (old_boundary, hr_end_time, front-loaded cases 1 and 2).
5. **`generateInputs_lr.py` on 10 cases** (the first 10 of the run list, including 2 legacy ones):
   - 1 worker: 159 s. 6 workers: 48 s, i.e. 4.8 s/case, ≈ 1.8 h for 1342.
   - All 200 output files are identical (byte or array), except the `timestamp` in pipeline_metadata.json.
