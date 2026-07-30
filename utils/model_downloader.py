"""
Downloads large model files from Hugging Face Hub into the local models/
folder if they are not already present. This lets us keep files that
exceed GitHub's 100MB limit (e.g. resnet50.keras, weather_randomforest.pkl)
out of the git repo entirely, while still having them available at runtime
on Streamlit Community Cloud (or any other host).

Usage:
    from utils.model_downloader import ensure_model_file
    ensure_model_file("resnet50.keras")
"""

import os
from huggingface_hub import hf_hub_download

# The Hugging Face model repo where large files are hosted.
HF_REPO_ID = "rakinabsar252/smart-crop-models"

# Files that live on Hugging Face Hub instead of GitHub because they are
# too large. Add more filenames here if you exclude other large files later.
HF_HOSTED_FILES = {
    "resnet50.keras",
    "weather_randomforest.pkl",
}


def ensure_model_file(filename: str, local_dir: str) -> str:
    """
    Makes sure `filename` exists inside `local_dir`. If it's missing and
    it's one of the files hosted on Hugging Face Hub, downloads it there
    first. Returns the full local path to the file (whether it already
    existed or was just downloaded).
    """
    local_path = os.path.join(local_dir, filename)

    if os.path.exists(local_path):
        return local_path

    if filename not in HF_HOSTED_FILES:
        # Not something we know how to fetch remotely — let the caller's
        # existing "file not found" handling take over.
        return local_path

    os.makedirs(local_dir, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        local_dir=local_dir,
    )
    return downloaded_path