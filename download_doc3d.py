"""Download selected Doc3D chunks and modalities from Hugging Face."""

import os
import re
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "StonyBrook-CVLab/doc3D-dataset"
DATA_DIR = Path(__file__).resolve().parent / "data"
token = os.environ.get("HF_ACCESS_TOKEN", "").strip()

MODALITIES = (
    ("img", "input images"),
    ("bm", "backward maps"),
    ("wc", "world coordinates"),
    ("uv", "UV maps"),
    ("alb", "albedo"),
    ("dmap", "depth maps"),
)
DOCSCANNER_MODALITIES = {"img", "bm", "wc", "uv"}


def available_archives(token):
    """Find the chunk numbers that are available for each modality."""
    archives = {modality: set() for modality, _ in MODALITIES}
    files = HfApi(token=token).list_repo_files(REPO_ID, repo_type="dataset")
    for filename in files:
        match = re.fullmatch(r"doc3d/([a-z]+)_(\d+)\.zip", filename)
        if match and match.group(1) in archives:
            archives[match.group(1)].add(int(match.group(2)))
    return archives


def choose_modalities():
    """Ask which data types to download."""
    print("Available Doc3D modalities:")
    for number, (modality, description) in enumerate(MODALITIES, 1):
        note = " (used by DocScanner)" if modality in DOCSCANNER_MODALITIES else ""
        print(f"  {number}. {modality} — {description}{note}")

    while True:
        answer = input("Choose numbers separated by commas, or all: ").strip().lower()
        if answer == "all":
            return [modality for modality, _ in MODALITIES]
        try:
            numbers = {int(part.strip()) for part in answer.split(",")}
            if not numbers or min(numbers) < 1 or max(numbers) > len(MODALITIES):
                raise ValueError
        except ValueError:
            print(f"Enter numbers from 1 to {len(MODALITIES)}, separated by commas, or all.")
            continue
        return [
            MODALITIES[number - 1][0]
            for number in range(1, len(MODALITIES) + 1)
            if number in numbers
        ]


def choose_archives(modalities, available):
    """Ask for one chunk, a range, or all available chunks."""
    while True:
        answer = input("Choose chunk number or range (for example 1-5), or all available chunks: ").strip().lower()
        if answer == "all":
            return [
                (modality, chunk)
                for modality in modalities
                for chunk in sorted(available[modality])
            ]

        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", answer)
        if not match:
            print("Enter one chunk number, a range such as 1-5, or all.")
            continue

        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start > end:
            print("The range must go from a smaller number to a larger number.")
            continue

        outside = [
            modality for modality in modalities
            if not available[modality]
            or start < min(available[modality])
            or end > max(available[modality])
        ]
        if outside:
            print("That range is outside the available chunks for " + ", ".join(outside) + ". Enter another range.")
            continue

        chunks = range(start, end + 1)
        missing = [
            f"{modality}_{chunk}.zip"
            for modality in modalities
            for chunk in chunks
            if chunk not in available[modality]
        ]
        if missing:
            print("Those archives are unavailable: " + ", ".join(missing) + ". Enter a different chunk or range.")
            continue
        return [(modality, chunk) for chunk in chunks for modality in modalities]


def extract_archive(zip_path, modality, chunk):
    """Extract a modality archive into its matching data/<modality>/<chunk> directory."""
    output_dir = DATA_DIR / modality / str(chunk)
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
    """Download and extract the selected Doc3D archives."""
    if not token: raise SystemExit("Set HF_ACCESS_TOKEN in the environment before running this script.")

    modalities = choose_modalities()
    archives = available_archives(token)
    selected_archives = choose_archives(modalities, archives)

    for modality, chunk in selected_archives:
        filename = f"doc3d/{modality}_{chunk}.zip"
        zip_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset",
            token=token,
        )
        extract_archive(zip_path, modality, chunk)
        print(f"Extracted {filename} to data/{modality}/{chunk}")


if __name__ == "__main__":
    main()
