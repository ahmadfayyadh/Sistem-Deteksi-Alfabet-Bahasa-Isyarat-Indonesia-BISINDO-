
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_bisindo.pkl"
HAND_MODEL_PATH = BASE_DIR / "model" / "hand_landmarker.task"

# Memuat model klasifikasi
print("Memuat model BISINDO...")
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
feature_columns = saved_data["feature_columns"]

# Konfigurasi MediaPipe
base_options = python.BaseOptions(
    model_asset_path=str(HAND_MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

# Fungsi normalisasi landmark
def normalize_landmarks(landmarks):
    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32
    )

    points = points - points[0]

    max_distance = np.max(
        np.linalg.norm(points, axis=1)
    )

    if max_distance > 0:
        points = points / max_distance

    return points.flatten()


# Koneksi antar titik tangan
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Membuka kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

print("Kamera berhasil dibuka!")
print("Tekan Q untuk keluar.")

try:
    with vision.HandLandmarker.create_from_options(options) as detector:

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Gagal membaca kamera.")
                break

            # Membalik tampilan kamera
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.time() * 1000)

            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            # Menyiapkan data tangan kiri dan kanan
            left_hand = np.zeros(63, dtype=np.float32)
            right_hand = np.zeros(63, dtype=np.float32)

            detected = False

            if result.hand_landmarks:
                detected = True

                for i, hand_landmarks in enumerate(result.hand_landmarks):

                    handedness = result.handedness[i][0].category_name

                    features = normalize_landmarks(hand_landmarks)

                    if handedness == "Left":
                        left_hand = features
                    elif handedness == "Right":
                        right_hand = features

                    # Menggambar titik tangan
                    height, width, _ = frame.shape

                    for start, end in HAND_CONNECTIONS:
                        p1 = hand_landmarks[start]
                        p2 = hand_landmarks[end]

                        x1 = int(p1.x * width)
                        y1 = int(p1.y * height)
                        x2 = int(p2.x * width)
                        y2 = int(p2.y * height)

                        cv2.line(
                            frame, (x1, y1), (x2, y2),
                            (0, 255, 0), 2
                        )

                    for point in hand_landmarks:
                        x = int(point.x * width)
                        y = int(point.y * height)

                        cv2.circle(
                            frame, (x, y), 4,
                            (0, 0, 255), -1
                        )

            # Prediksi huruf
            if detected:
                all_features = np.concatenate(
                    [left_hand, right_hand]
                )

                input_data = pd.DataFrame(
                    [all_features],
                    columns=feature_columns
                )

                # Mengambil probabilitas setiap huruf
                probabilities = model.predict_proba(input_data)[0]

                # Mengurutkan 3 prediksi tertinggi
                top_indices = np.argsort(probabilities)[::-1][:3]

                prediction = model.classes_[top_indices[0]]
                confidence = probabilities[top_indices[0]] * 100

                top_predictions = []

                for index in top_indices:
                    label = model.classes_[index]
                    nilai = probabilities[index] * 100
                    top_predictions.append(
                        f"{label}: {nilai:.1f}%"
                    )

                # Menampilkan prediksi utama
                if confidence >= 60:
                    text = f"Huruf: {prediction}"
                    color = (0, 255, 0)
                else:
                    text = "Belum yakin"
                    color = (0, 165, 255)

                cv2.putText(
                    frame,
                    text,
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    color,
                    3
                )

                cv2.putText(
                    frame,
                    f"Keyakinan: {confidence:.2f}%",
                    (30, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Menampilkan 3 prediksi teratas
                for i, hasil in enumerate(top_predictions):
                    cv2.putText(
                        frame,
                        hasil,
                        (30, 150 + (i * 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

            else:
                cv2.putText(
                    frame,
                    "Tangan tidak terdeteksi",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                "BISINDO A-Z | Tekan Q untuk keluar",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Deteksi Huruf BISINDO", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Program deteksi selesai.")
