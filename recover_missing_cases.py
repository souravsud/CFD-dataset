"""
Recreate deleted OpenFOAM case directories with their original case numbers.

The original numbering was assigned by sorting all inputs by (terrain_index, rotation)
and using position N as case_num N. This script replays that sort, identifies the 11
missing case numbers, and calls generator.setup_case() to recreate them in place.

Usage:
    python recover_missing_cases.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from taskmanager import OpenFOAMCaseGenerator

REPO_ROOT = Path(__file__).parent
CASES_OUTPUT_DIR = REPO_ROOT / "openFoamCases"
TEMPLATE_PATH = REPO_ROOT / "configs" / "openfoam_template"
INPUT_DATA_DIR = REPO_ROOT / "Data"
CLUSTER_PATH = "/projects/F202511947CPCAA2/1_CFD_Dataset"
TASKMANAGER_CONFIG_PATH = REPO_ROOT / "configs" / "taskmanager_config.yaml"

MISSING_CASE_NUMS = [49, 82, 249, 250, 251, 267, 316, 357, 358, 373, 374]


def _normalize_rotation(value):
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return value


def _input_signature(info):
    metadata = info.get("metadata") or {}
    input_files = metadata.get("input_files", {})
    terrain_cfg = metadata.get("configurations", {}).get("terrain", {})
    coverage = metadata.get("processing_results", {}).get("geographic_coverage", {})
    terrain_index = info.get("terrain_index")
    rotation_degree = info.get("rotation_degree")
    case_name = info.get("case_name", "")
    if terrain_index is None or rotation_degree is None:
        m = re.match(r"^case_\d+_terrain_(.+)_(\d{3})deg$", case_name)
        if m:
            terrain_index = terrain_index or m.group(1)
            rotation_degree = rotation_degree if rotation_degree is not None else int(m.group(2))
    if terrain_index is None:
        dem_filename = input_files.get("dem_filename", "")
        m = re.match(r"terrain_(.+?)_glo_", dem_filename)
        if m:
            terrain_index = m.group(1)
    if rotation_degree is None:
        rotation_degree = coverage.get("wind_direction_deg", terrain_cfg.get("rotation_deg"))
    return (terrain_index, _normalize_rotation(rotation_degree))


def _sort_key(info):
    sig = _input_signature(info)
    try:
        terrain_sort = str(sig[0])
    except Exception:
        terrain_sort = ""
    try:
        rotation_sort = int(sig[1]) if sig[1] is not None else 9999
    except (TypeError, ValueError):
        rotation_sort = 9999
    return (terrain_sort, rotation_sort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be created without creating anything")
    args = parser.parse_args()

    generator = OpenFOAMCaseGenerator(
        template_path=str(TEMPLATE_PATH),
        input_dir=str(INPUT_DATA_DIR),
        output_dir=str(CASES_OUTPUT_DIR),
        cluster_path=CLUSTER_PATH,
        config_path=str(TASKMANAGER_CONFIG_PATH),
    )

    all_inputs = generator.find_cases()
    all_inputs_sorted = sorted(all_inputs, key=_sort_key)
    print(f"Total inputs found: {len(all_inputs_sorted)}")

    # Guard: confirm sort order still matches existing cases before touching anything
    metadata_filename = generator.input_format["metadata_filename"]
    mismatches = []
    sig_to_pos = {_input_signature(info): i + 1 for i, info in enumerate(all_inputs_sorted)}
    for case_dir in sorted(CASES_OUTPUT_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        m = re.match(r"^case_(\d+)_", case_dir.name)
        if not m:
            continue
        metadata_path = case_dir / metadata_filename
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
        except Exception:
            continue
        sig = _input_signature({"case_name": case_dir.name, "metadata": metadata})
        orig_num = int(m.group(1))
        sorted_pos = sig_to_pos.get(sig)
        if sorted_pos is not None and sorted_pos != orig_num:
            mismatches.append((orig_num, sorted_pos, sig))

    if mismatches:
        print(f"\nERROR: {len(mismatches)} sort-order mismatches found. Aborting.")
        print("The inputs in Data/ may have changed since the original numbering run.")
        for orig, pos, sig in mismatches[:5]:
            print(f"  case_{orig:05d} is at sorted position {pos}: {sig}")
        sys.exit(1)

    print("Sort-order check passed (0 mismatches).\n")

    # Identify and create missing cases
    created, skipped, failed = [], [], []
    for case_num in MISSING_CASE_NUMS:
        if case_num > len(all_inputs_sorted):
            print(f"  case_{case_num:05d}: position out of range — skip")
            skipped.append(case_num)
            continue

        info = dict(all_inputs_sorted[case_num - 1])
        sig = _input_signature(info)
        info["case_num"] = case_num

        case_name_template = generator.input_format.get("case_name_template", "case_{case_num:05d}")
        try:
            expected_name = case_name_template.format(**info)
        except KeyError as exc:
            expected_name = f"case_{case_num:05d}_<unknown>"

        target_dir = CASES_OUTPUT_DIR / expected_name
        if target_dir.exists():
            print(f"  case_{case_num:05d}: already exists ({target_dir.name}) — skip")
            skipped.append(case_num)
            continue

        print(f"  case_{case_num:05d}: terrain={sig[0]}  rotation={sig[1]}deg  -> {expected_name}")

        if args.dry_run:
            continue

        try:
            output_path = generator.setup_case(info)
            print(f"    ✓ Created: {output_path}")
            created.append(case_num)
        except Exception as exc:
            print(f"    ✗ Failed: {exc}")
            failed.append(case_num)

    print()
    if args.dry_run:
        print(f"Dry run complete. Would create {len(MISSING_CASE_NUMS) - len(skipped)} case(s).")
    else:
        print(f"Done. Created: {len(created)}  Skipped: {len(skipped)}  Failed: {len(failed)}")
        if created:
            print(f"Created case numbers: {created}")
        if failed:
            print(f"Failed case numbers: {failed}")
        print("\nNext steps:")
        print("  1. Re-run Cell 3 in pipeline_dashboard.ipynb to refresh the dashboard")
        print("  2. Run Section 6 to mesh the new cases")
        print("  3. Run Section 7 to submit to HPC")


if __name__ == "__main__":
    main()
