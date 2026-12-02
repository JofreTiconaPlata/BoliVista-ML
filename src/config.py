from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "dataset" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "dataset" / "processed"
MODEL_DIR = ROOT_DIR / "models" / "cnn"
REPORT_DIR = ROOT_DIR / "reports"

CLASS_NAMES = ["10_bs", "20_bs", "50_bs", "100_bs", "200_bs"]
IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42
