
import csv
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset" / "dataset_bisindo.csv"
BACKUP_PATH = BASE_DIR / "dataset" / "dataset_bisindo_backup.csv"

with open(CSV_PATH, "r", newline="") as file:
    rows = list(csv.reader(file))

if not rows:
    print("Dataset kosong!")
    raise SystemExit

if rows[0][0] == "label":
    print("Header sudah benar. Tidak perlu diperbaiki.")
    raise SystemExit

header = ["label"]

for hand in ["left", "right"]:
    for i in range(21):
        header.extend([
            f"{hand}_{i}_x",
            f"{hand}_{i}_y",
            f"{hand}_{i}_z"
        ])

for nomor, row in enumerate(rows, start=1):
    if len(row) != 127:
        print(f"Baris {nomor} memiliki {len(row)} kolom, bukan 127.")
        raise SystemExit

shutil.copy2(CSV_PATH, BACKUP_PATH)

with open(CSV_PATH, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(rows)

print("Header berhasil diperbaiki!")
print("Jumlah sampel:", len(rows))
print("Cadangan:", BACKUP_PATH)