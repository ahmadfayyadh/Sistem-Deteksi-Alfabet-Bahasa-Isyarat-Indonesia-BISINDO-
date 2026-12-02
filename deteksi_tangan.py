
import cv2
import time
from pathlib import Path
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Lokasi model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "hand_landmarker.task"

# Membaca model
model_bytes = MODEL_PATH.read_bytes()

# Konfigurasi MediaPipe
base_options = python.BaseOptions(
    model_asset_buffer=model_bytes
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)

# Menggambar landmark tangan
mp_drawing = mp.tasks.vision.drawing_utils
mp_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

# Membuka webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak berhasil dibuka!")
    detector.close()
    exit()

print("Webcam berhasil dibuka!")
print("Tekan Q untuk keluar.")

start_time = time.time()
timestamp_ms = 0

while True:
    success, frame = cap.read()

    if not success:
        print("Gagal membaca kamera!")
        break

    # Membalik gambar agar seperti cermin
    frame = cv2.flip(frame, 1)

    # Konversi BGR ke RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Membuat objek gambar MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Timestamp harus terus meningkat
    timestamp_ms = int((time.time() - start_time) * 1000)

    # Deteksi tangan
    result = detector.detect_for_video(mp_image, timestamp_ms)

    # Menggambar titik dan garis landmark
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_connections
            )

        cv2.putText(
            frame,
            "Tangan Terdeteksi",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            frame,
            "Tangan Tidak Terdeteksi",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Deteksi Tangan BISINDO", frame)

    # Keluar jika tombol Q ditekan
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()