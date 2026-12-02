
import string
import cv2
import csv
import time
import numpy as np
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================
# 1. PENGATURAN LOKASI FILE
# =====================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "hand_landmarker.task"

DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

CSV_PATH = DATASET_DIR / "dataset_bisindo.csv"


# =====================================
# 2. MEMBUAT HEADER DATASET
# =====================================

header = ["label"]

for hand in ["left", "right"]:
    for i in range(21):
        header.extend([
            f"{hand}_{i}_x",
            f"{hand}_{i}_y",
            f"{hand}_{i}_z"
        ])


# =====================================
# 3. MEMERIKSA DATASET LAMA
# =====================================

if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

counts = {
    huruf: 0 for huruf in string.ascii_uppercase
}

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)
    rows = list(reader)

if not rows:
    print("Dataset kosong!")
    raise SystemExit

if rows[0] != header:
    print("ERROR: Header CSV tidak sesuai!")
    print("Periksa dataset_bisindo.csv terlebih dahulu.")
    raise SystemExit

for nomor, row in enumerate(rows[1:], start=2):

    if len(row) != 127:
        print(f"ERROR: Baris {nomor} memiliki {len(row)} kolom.")
        raise SystemExit

    label = row[0]

    if label not in counts:
        print(f"ERROR: Label tidak dikenal pada baris {nomor}.")
        raise SystemExit

    counts[label] += 1

print("Dataset berhasil diperiksa!")
print("Jumlah sampel:", sum(counts.values()))
print("Jumlah setiap huruf:", counts)


# =====================================
# 4. MEMUAT MODEL MEDIAPIPE
# =====================================

model_bytes = MODEL_PATH.read_bytes()

base_options = python.BaseOptions(
    model_asset_buffer=model_bytes
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


# =====================================
# 5. PENGATURAN LANDMARK
# =====================================

mp_drawing = mp.tasks.vision.drawing_utils

connections = (
    mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
)


# =====================================
# 6. FUNGSI NORMALISASI LANDMARK
# =====================================

def normalize_landmarks(landmarks):

    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(np.linalg.norm(points, axis=1))

    if scale > 0:
        points = points / scale

    return points.flatten()


# =====================================
# 7. MEMBUKA WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam gagal dibuka!")
    detector.close()
    raise SystemExit

print("\nWebcam berhasil dibuka!")
print("Tekan A-Z untuk memilih huruf.")
print("Tekan SPASI untuk menyimpan sampel.")
print("Tekan Q untuk keluar.")


# =====================================
# 8. PROSES PENGAMBILAN DATA
# =====================================

current_label = None
start_time = time.time()

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Gagal membaca webcam!")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.time() - start_time) * 1000
        )

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        hand_data = {
            "Left": np.zeros(63, dtype=np.float32),
            "Right": np.zeros(63, dtype=np.float32)
        }

        detected = False

        if result.hand_landmarks:

            detected = True

            for i, landmarks in enumerate(result.hand_landmarks):

                side = result.handedness[i][0].category_name

                if side not in hand_data:
                    continue

                hand_data[side] = normalize_landmarks(
                    landmarks
                )

                mp_drawing.draw_landmarks(
                    frame,
                    landmarks,
                    connections
                )

        features = np.concatenate([
            hand_data["Left"],
            hand_data["Right"]
        ])

        # =================================
        # TAMPILAN INFORMASI
        # =================================

        cv2.putText(
            frame,
            f"Huruf: {current_label if current_label else '-'}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Tangan: {'Terdeteksi' if detected else 'Tidak terdeteksi'}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if detected else (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "A-Z: Pilih Huruf | SPACE: Simpan | Q: Keluar",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        count_text = " | ".join(
            [f"{key}: {value}" for key, value in counts.items()]
        )

        cv2.putText(
            frame,
            count_text,
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

        cv2.imshow(
            "Pengumpulan Dataset BISINDO",
            frame
        )

        # =================================
        # MEMBACA TOMBOL KEYBOARD
        # =================================

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
             break

        # Memilih huruf A-Z
        if ord("a") <= key <= ord("z"):

            current_label = chr(key).upper()

            print(f"Huruf {current_label} dipilih.")

        # =================================
        # MENYIMPAN DATASET
        # =================================

        if key == 32:

            if current_label is None:
                print("Pilih huruf terlebih dahulu!")
                continue

            if not detected:
                print("Tangan belum terdeteksi!")
                continue

            row = [current_label] + features.tolist()

            with open(CSV_PATH, "a", newline="") as file:

                writer = csv.writer(file)
                writer.writerow(row)

            counts[current_label] += 1

            print(
                f"Data {current_label} berhasil disimpan: "
                f"{counts[current_label]}/100"
            )

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("\nPengumpulan dataset selesai.")
    print("Lokasi dataset:", CSV_PATH)
    print("Jumlah data:", counts)
    print("Total sampel:", sum(counts.values()))