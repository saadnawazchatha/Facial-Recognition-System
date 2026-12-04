import shutil
import tempfile
import zipfile
import urllib.request
from pathlib import Path
from .config import MODEL_DIR, MODEL_PATH, MODEL_URL
def download_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Use the existing model if available
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        print("[INFO] Existing SCRFD model found.")
        return MODEL_PATH
    print("[INFO] SCRFD model not found.")
    print("[INFO] Downloading model package...")
    # Temporary directory for downloaded files
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as temp_dir:
        zip_path = Path(temp_dir) / "buffalo_l.zip"
        temp_model = Path(temp_dir) / MODEL_PATH.name
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        # Download the model package
        with urllib.request.urlopen(request, timeout=120) as response:
            with open(zip_path, "wb") as file:
                shutil.copyfileobj(response, file)
        print("[INFO] Download completed.")
        print("[INFO] Extracting SCRFD model...")
        # Extract only the face detection model
        with zipfile.ZipFile(zip_path, "r") as archive:
            model_name = next(
                (
                    name for name in archive.namelist()
                    if Path(name).name == MODEL_PATH.name
                ),
                None
            )
            if model_name is None:
                raise FileNotFoundError(
                    "SCRFD model not found in downloaded archive."
                )
            with archive.open(model_name) as source:
                with open(temp_model, "wb") as destination:
                    shutil.copyfileobj(source, destination)
        # Save the extracted model permanently
        temp_model.replace(MODEL_PATH)
    print(f"[INFO] Model saved to: {MODEL_PATH}")
    return MODEL_PATH
