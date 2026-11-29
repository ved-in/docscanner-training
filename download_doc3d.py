"""Download and extract the first Doc3D chunk from Hugging Face.

The script fetches img, bm, wc, and uv archives for chunk 1 and writes their
files under data/<modality>/1. It does not download the other dataset chunks.
Set HF_ACCESS_TOKEN in the environment before running it.
"""

import os
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


DATA_DIR = Path(__file__).resolve().parent / "data"
token = os.environ.get("HF_ACCESS_TOKEN", "").strip()


def extract_archive(zip_path, modality):
    """Extract a modality archive into its matching data/<modality>/1 directory."""
    output_dir = DATA_DIR / modality / "1"
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue

            # Archive paths may include folders, but this dataset is stored flat here.
            # Reject absolute and parent-traversal paths before keeping only the filename.
            parts = member.filename.replace("\\", "/").split("/")
            if ".." in parts or parts[0] == "":
                raise ValueError(f"Unsafe path in archive: {member.filename}")
            filename = parts[-1]
            if filename in ("", ".", ".."):
                continue

            destination = output_dir / filename
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)


def main():
    """Download each of the four first-chunk archives and extract it locally."""
    if not token: raise SystemExit("Set HF_ACCESS_TOKEN in the environment or in this repo's .env file.")

    for modality in ["img", "bm", "wc", "uv"]:
        filename = f"doc3d/{modality}_1.zip"
        zip_path = hf_hub_download(
            repo_id="StonyBrook-CVLab/doc3D-dataset",
            filename=filename,
            repo_type="dataset",
            token=token,
        )
        extract_archive(zip_path, modality)
        print(f"Extracted {filename} to data/{modality}/1")


if __name__ == "__main__":
    main()
