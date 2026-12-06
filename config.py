import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
BASELINE_DIR = os.path.join(DATA_DIR, "baseline")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

DATABASE_PATH = os.path.join(DATA_DIR, "plant_monitor.db")

# Ollama configuration
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:4b"

# Camera configuration
CAMERA_INDEX = "OIP.jpg"
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Analyze a frame with the VLM no more often than this.
VLM_INTERVAL_SECONDS = 10

# Color change alert configuration.
YELLOW_INCREASE_ALERT = 10.0
BROWN_INCREASE_ALERT = 5.0

# Minimum estimated leaf area for valid color measurements.
MIN_LEAF_PIXELS = 500

# Image processing
MAX_IMAGE_SIZE = 1024

# Color detection thresholds
GREEN_LOWER = (25, 30, 30)
GREEN_UPPER = (95, 255, 255)

YELLOW_LOWER = (15, 30, 30)
YELLOW_UPPER = (35, 255, 255)

BROWN_LOWER = (5, 30, 20)
BROWN_UPPER = (25, 255, 200)

# Baseline filename
BASELINE_IMAGE = os.path.join(
    BASELINE_DIR,
    "baseline.jpg"
)

for directory in [
    DATA_DIR,
    IMAGE_DIR,
    BASELINE_DIR,
    REPORT_DIR
]:
    os.makedirs(directory, exist_ok=True)