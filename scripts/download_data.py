"""Fetch and verify the pinned Cascade Hunters dataset without mixing revisions."""

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
DATA = Path(__file__).resolve().parents[1] / "data" / f"cascade-hunters-{REVISION[:7]}"
SNAPSHOT_SHA256 = "fc58696eb3fc16bbff4f30ef91b90b42db3169cd0c002d648f0743b7b3df9bb0"


def snapshot_digest(root):
    """Hash sorted POSIX paths and file hashes, excluding hidden files and Hub caches."""
    digest = hashlib.sha256()
    paths = (p for p in root.rglob("*") if not any(part.startswith(".") for part in p.relative_to(root).parts))
    for path in sorted(paths, key=Path.as_posix):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def verify_snapshot(data_path):
    if snapshot_digest(data_path) != SNAPSHOT_SHA256:
        raise ValueError(
            f"Dataset at {data_path} does not match revision {REVISION}. "
            f"Run scripts/download_data.py and set CASCADE_HUNTERS_DATA to {DATA}. "
            "If the directory contains extra files, move it aside before downloading again."
        )


def main():
    if not DATA.is_dir() or snapshot_digest(DATA) != SNAPSHOT_SHA256:
        snapshot_download(
            repo_id="omniscale-ai/cascade-hunters",
            repo_type="dataset",
            revision=REVISION,
            local_dir=DATA,
            token=False,
            max_workers=12,
        )
        try:
            verify_snapshot(DATA)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    print(f"Verified dataset {REVISION} in {DATA}")


if __name__ == "__main__":
    main()
