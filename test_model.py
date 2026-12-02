
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Lokasi model
MODEL_PATH = Path(__file__).resolve().parent / "model" / "hand_landmarker.task"

print("Membaca model:", MODEL_PATH)

# Membaca model sebagai bytes
model_bytes = MODEL_PATH.read_bytes()

# Konfigurasi MediaPipe
base_options = python.BaseOptions(
    model_asset_buffer=model_bytes
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

# Memuat model
detector = vision.HandLandmarker.create_from_options(options)

print("Model berhasil dimuat!")

detector.close()