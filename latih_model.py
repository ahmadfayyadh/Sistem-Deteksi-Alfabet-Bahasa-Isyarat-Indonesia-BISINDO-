
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Lokasi file
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset_bisindo.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "model_bisindo.pkl"

# Membaca dataset
print("Membaca dataset...")
df = pd.read_csv(DATASET_PATH)

# Memisahkan fitur dan label
X = df.drop(columns=["label"])
y = df["label"]

print("\nJumlah data:", len(df))
print("Jumlah fitur:", X.shape[1])
print("Label:", sorted(y.unique()))

# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nJumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))

# Membuat model Random Forest
print("\nMemulai pelatihan model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# Melatih model
model.fit(X_train, y_train)

# Menguji model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== HASIL PELATIHAN ==========")
print(f"Akurasi model: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Menyimpan model dan urutan fitur
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_columns": list(X.columns),
        "labels": list(model.classes_)
    },
    MODEL_PATH
)

print("\nModel berhasil disimpan!")
print("Lokasi:", MODEL_PATH)