"""
Upload processed Zarr dataset to Hugging Face Hub.

Usage:
    python upload_to_hf.py /path/to/dataset/ --repo souravsud/wind-terrain-cfd

    # First run creates the repo. Subsequent runs upload new/changed files.
"""

import os
import argparse
from huggingface_hub import HfApi, create_repo


def upload_dataset(dataset_dir, repo_id, private=False):
    """Upload dataset directory to HF Hub."""
    
    api = HfApi()
    
    # Create repo if it doesn't exist
    try:
        create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
        print(f"✓ Repository: https://huggingface.co/datasets/{repo_id}")
    except Exception as e:
        print(f"  Repo creation note: {e}")
    
    # Upload the entire dataset directory
    print(f"\nUploading from: {dataset_dir}")
    print("This may take a while for large datasets...\n")
    
    api.upload_folder(
        folder_path=dataset_dir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload wind-terrain CFD dataset",
        ignore_patterns=[
            "*.log",           # Don't upload log files
            "__pycache__/*",
            "*.pyc",
        ],
    )
    
    print(f"\n✓ Upload complete!")
    print(f"  View at: https://huggingface.co/datasets/{repo_id}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Upload dataset to Hugging Face')
    parser.add_argument('dataset_dir', help='Path to dataset directory')
    parser.add_argument('--repo', default='souravsud/wind-terrain-cfd',
                        help='HF repo ID (default: souravsud/wind-terrain-cfd)')
    parser.add_argument('--private', action='store_true',
                        help='Create as private repo')
    
    args = parser.parse_args()
    upload_dataset(args.dataset_dir, args.repo, args.private)
