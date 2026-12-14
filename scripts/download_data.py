"""Fetch the official Cascade Hunters dataset at the tested revision."""

from pathlib import Path

from huggingface_hub import snapshot_download

DATA = Path(__file__).resolve().parents[1] / "data" / "cascade-hunters"
REVISION = "ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693"

if __name__ == "__main__":
    snapshot_download(
        repo_id="omniscale-ai/cascade-hunters",
        repo_type="dataset",
        revision=REVISION,
        local_dir=DATA,
        token=False,
        max_workers=12,
    )
    print(f"Dataset {REVISION} in {DATA}")
