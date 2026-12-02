
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import av
import time

from pathlib import Path
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="BISINDO Detection",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "model_bisindo.pkl"
HAND_MODEL_PATH = BASE_DIR / "model" / "hand_landmarker.task"


# ==========================================
# CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0e1726;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #142238;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #55d6be;
}

.subtitle {
    color: #a9b8ca;
    font-size: 16px;
}

.info-card {
    background-color: #192b43;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #29415f;
}

.info-number {
    font-size: 30px;
    font-weight: bold;
    color: #55d6be;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_classifier():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model BISINDO tidak ditemukan.")

    saved_data = joblib.load(MODEL_PATH)

    return (
        saved_data["model"],
        saved_data["feature_columns"]
    )


# ==========================================
# NORMALISASI LANDMARK
# ==========================================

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


# ==========================================
# GARIS LANDMARK
# ==========================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==========================================
# VIDEO PROCESSOR
# ==========================================

class BISINDOVideoProcessor(VideoProcessorBase):

    def __init__(self):

        self.model, self.feature_columns = load_classifier()

        base_options = python.BaseOptions(
            model_asset_path=str(HAND_MODEL_PATH)
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.detector = (
            vision.HandLandmarker.create_from_options(options)
        )

        self.timestamp_ms = 0

        # Riwayat prediksi 10 frame
        self.prediction_history = deque(maxlen=10)

        self.stable_prediction = None
        self.stable_confidence = 0

        # Menghitung jumlah frame
        self.frame_count = 0

        # Hasil prediksi sementara
        self.current_prediction = None
        self.current_confidence = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Membalik kamera
        image = cv2.flip(image, 1)

        # Mengurangi resolusi agar lebih ringan
        image = cv2.resize(
         image,
           (1280, 720),
           interpolation=cv2.INTER_LINEAR
        )

        height, width, _ = image.shape

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # Timestamp meningkat
        self.timestamp_ms += 33

        result = self.detector.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        left_hand = np.zeros(63, dtype=np.float32)
        right_hand = np.zeros(63, dtype=np.float32)

        detected = False

        # ======================================
        # DETEKSI TANGAN
        # ======================================

        if result.hand_landmarks:

            detected = True

            for i, hand_landmarks in enumerate(
                result.hand_landmarks
            ):

                handedness = (
                    result.handedness[i][0].category_name
                )

                features = normalize_landmarks(
                    hand_landmarks
                )

                if handedness == "Left":
                    left_hand = features

                elif handedness == "Right":
                    right_hand = features

                # Menggambar garis
                for start, end in HAND_CONNECTIONS:

                    p1 = hand_landmarks[start]
                    p2 = hand_landmarks[end]

                    x1 = int(p1.x * width)
                    y1 = int(p1.y * height)

                    x2 = int(p2.x * width)
                    y2 = int(p2.y * height)

                    cv2.line(
                        image,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                # Menggambar titik
                for point in hand_landmarks:

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        image,
                        (x, y),
                        3,
                        (0, 0, 255),
                        -1
                    )

        # ======================================
        # PREDIKSI
        # ======================================

        if detected:

            all_features = np.concatenate(
                [left_hand, right_hand]
            )

            input_data = pd.DataFrame(
                [all_features],
                columns=self.feature_columns
            )

            probabilities = self.model.predict_proba(
                input_data
            )[0]

            top_indices = np.argsort(
                probabilities
            )[::-1][:3]

            prediction = self.model.classes_[
                top_indices[0]
            ]

            confidence = probabilities[
                top_indices[0]
            ] * 100

            self.current_prediction = prediction
            self.current_confidence = confidence

            # Hanya masukkan prediksi yang cukup yakin
            if confidence >= 60:

                self.prediction_history.append(
                    prediction
                )

            else:

                self.prediction_history.append(None)

            # ==================================
            # STABILISASI PREDIKSI
            # ==================================

            valid_predictions = [
                p for p in self.prediction_history
                if p is not None
            ]

            if len(valid_predictions) >= 7:

                values, counts = np.unique(
                    valid_predictions,
                    return_counts=True
                )

                best_index = np.argmax(counts)

                best_letter = values[best_index]
                best_count = counts[best_index]

                if best_count >= 7:

                    self.stable_prediction = best_letter
                    self.stable_confidence = confidence

            # ==================================
            # TAMPILAN HASIL
            # ==================================

            cv2.rectangle(
                image,
                (10, 10),
                (390, 255),
                (20, 35, 55),
                -1
            )

            if self.stable_prediction is not None:

                cv2.putText(
                    image,
                    f"HURUF: {self.stable_prediction}",
                    (25, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    image,
                    "Status: STABIL",
                    (25, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    image,
                    "Menunggu kestabilan...",
                    (25, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )

            cv2.putText(
                image,
                f"Prediksi: {prediction}",
                (25, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                image,
                f"Keyakinan: {confidence:.1f}%",
                (25, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # Tiga prediksi teratas
            for i, index in enumerate(top_indices):

                label = self.model.classes_[index]

                nilai = probabilities[index] * 100

                cv2.putText(
                    image,
                    f"{label}: {nilai:.1f}%",
                    (25, 205 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    1
                )

        else:

            # Reset riwayat jika tangan hilang
            self.prediction_history.clear()

            self.stable_prediction = None
            self.stable_confidence = 0

            cv2.putText(
                image,
                "Tangan tidak terdeteksi",
                (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.putText(
            image,
            "BISINDO DETECTION A-Z",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# 🤟 BISINDO")

st.sidebar.caption(
    "Sistem Deteksi Alfabet Bahasa Isyarat"
)

menu = st.sidebar.radio(
    "NAVIGASI",
    [
        "Dashboard",
        "Deteksi Huruf",
        "Tentang Aplikasi"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Project Pengolahan Citra Digital"
)

st.sidebar.caption(
    "Python • MediaPipe • OpenCV"
)


# ==========================================
# DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.markdown(
        '<div class="main-title">BISINDO Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Sistem Pengenalan Alfabet Bahasa Isyarat Indonesia A–Z</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.success(
        "Selamat datang di aplikasi deteksi BISINDO!"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-card">
            <div>Jumlah Alfabet</div>
            <div class="info-number">26</div>
            <div>A sampai Z</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <div>Teknologi</div>
            <div class="info-number">AI</div>
            <div>Machine Learning</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="info-card">
            <div>Deteksi</div>
            <div class="info-number">Live</div>
            <div>Webcam Laptop</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Tentang Sistem")

    st.write("""
    Aplikasi ini merupakan sistem pengenalan alfabet BISINDO
    menggunakan teknologi pengolahan citra digital dan machine learning.

    MediaPipe mendeteksi landmark tangan, sedangkan Random Forest
    digunakan untuk memprediksi huruf yang diperagakan pengguna.
    """)

    st.info(
        "Pilih menu Deteksi Huruf pada sidebar untuk memulai."
    )


# ==========================================
# DETEKSI HURUF
# ==========================================

elif menu == "Deteksi Huruf":

    st.title("🤟 Deteksi Alfabet BISINDO")

    st.write("""
    Peragakan huruf alfabet di depan kamera.
    Tahan posisi tangan sampai sistem mengenali huruf secara stabil.
    """)

    if not HAND_MODEL_PATH.exists():

        st.error("File hand_landmarker.task tidak ditemukan.")

    elif not MODEL_PATH.exists():

        st.error("File model_bisindo.pkl tidak ditemukan.")

    else:

        try:

            webrtc_streamer(
                key="bisindo-detection",
                video_processor_factory=BISINDOVideoProcessor,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 1280},
                       "height": {"ideal": 720},
                       "frameRate": {"ideal": 30}
                },
                    "audio": False
                },
                rtc_configuration={
                    "iceServers": [
                        {
                            "urls": [
                                "stun:stun.l.google.com:19302"
                            ]
                        }
                    ]
                },
                async_processing=True
            )

            st.caption(
                "START: Aktifkan kamera | STOP: Hentikan kamera"
            )

            st.info(
                "Tahan bentuk tangan dengan stabil agar huruf dapat dikenali."
            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan: {e}"
            )


# ==========================================
# TENTANG APLIKASI
# ==========================================

elif menu == "Tentang Aplikasi":

    st.title("Tentang Aplikasi")

    st.write("""
    **BISINDO Detection** merupakan proyek pengolahan citra digital
    untuk mengenali alfabet bahasa isyarat Indonesia.

    Teknologi yang digunakan:

    - Python
    - OpenCV
    - MediaPipe
    - NumPy
    - Pandas
    - Scikit-learn
    - Streamlit
    - Streamlit WebRTC

    Algoritma klasifikasi yang digunakan adalah Random Forest.
    """)
