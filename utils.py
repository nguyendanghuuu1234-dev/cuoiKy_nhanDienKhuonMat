import numpy as np
import pickle
import os
from datetime import datetime
import pandas as pd


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity tối ưu cho ArcFace (với L2 normalization)."""
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


# ─────────────────────────────────────────────────────────────

def load_known_faces(db_file: str = "known_embeddings.pkl") -> dict:
    if not os.path.exists(db_file):
        return {}
    try:
        with open(db_file, "rb") as f:
            data = pickle.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"⚠️ Lỗi load database: {e}. Tạo mới.")
        backup = db_file + ".bak"
        try:
            if os.path.exists(db_file):
                os.replace(db_file, backup)
        except:
            pass
        return {}


def save_known_faces(known: dict, db_file: str = "known_embeddings.pkl") -> None:
    tmp = db_file + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(known, f)
    os.replace(tmp, db_file)


# ─────────────────────────────────────────────────────────────

def log_attendance(attendance_dict: dict, date_str: str | None = None) -> None:
    if not attendance_dict:
        print("ℹ️ Không có dữ liệu điểm danh để lưu.")
        return

    df = pd.DataFrame(
        list(attendance_dict.items()),
        columns=["Sinh viên", "Thời gian"],
    )

    date_str = date_str or datetime.now().strftime("%Y-%m-%d")
    os.makedirs("attendance_logs", exist_ok=True)
    filename = f"attendance_logs/attendance_{date_str}.csv"

    file_exists = os.path.exists(filename)
    df.to_csv(
        filename,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"✅ Đã lưu {len(df)} bản ghi điểm danh → {filename}")