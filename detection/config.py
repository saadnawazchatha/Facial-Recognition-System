from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model storage
MODEL_DIR = BASE_DIR / "models" / "face_detection"
MODEL_PATH = MODEL_DIR / "det_10g.onnx"

# Official InsightFace model download URL
MODEL_URL = (
    "https://github.com/deepinsight/insightface/"
    "releases/download/v0.7/buffalo_l.zip"
)

# Default detection settings
INPUT_SIZE = (640, 640)
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4

# SCRFD architecture configuration
STRIDES = (8, 16, 32)
NUM_ANCHORS = 2

# Image normalization
INPUT_MEAN = 127.5
INPUT_STD = 128.0
