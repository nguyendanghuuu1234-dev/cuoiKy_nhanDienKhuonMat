"""
register.py — Đăng ký khuôn mặt sinh viên vào hệ thống điểm danh.

Cách dùng:
    python register.py
    # hoặc nếu cài qua pyproject.toml:
    register
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from deepface import DeepFace

from utils import load_known_faces, save_known_faces


# ─────────────────────────────────────────────────────────────
# Hằng số
# ─────────────────────────────────────────────────────────────

DETECTORS      = ["opencv", "mtcnn", "retinaface"]  # nhanh → chính xác
REQUIRED_SHOTS = 3   # số lần chụp yêu cầu
MIN_SHOTS      = 2   # tối thiểu để lưu (phòng trường hợp 1 lần thất bại)


# ─────────────────────────────────────────────────────────────
# State object — thay thế list 1 phần tử + threading.Event riêng lẻ
# ─────────────────────────────────────────────────────────────

@dataclass
class CaptureState:
    embeddings: list        = field(default_factory=list)
    processing: bool        = False
    last_message: str       = ""
    last_ok: bool           = True          # True = thành công, False = thất bại
    _lock: threading.Lock   = field(default_factory=threading.Lock, repr=False)

    # ── thread-safe helpers ──────────────────────────────────
    def add_embedding(self, emb: np.ndarray, detector: str) -> None:
        with self._lock:
            self.embeddings.append(emb)
            self.last_message = (
                f"✅ Chụp thành công lần {len(self.embeddings)}/{REQUIRED_SHOTS}"
                f" ({detector})"
            )
            self.last_ok  = True
            self.processing = False

    def set_fail(self) -> None:
        with self._lock:
            self.last_message = "❌ Không thấy mặt! Chỉnh lại vị trí và thử lại."
            self.last_ok  = False
            self.processing = False

    def start_processing(self) -> None:
        with self._lock:
            self.processing   = True
            self.last_message = ""

    @property
    def count(self) -> int:
        with self._lock:
            return len(self.embeddings)

    @property
    def is_processing(self) -> bool:
        with self._lock:
            return self.processing

    def get_average_embedding(self) -> np.ndarray:
        with self._lock:
            return np.mean(self.embeddings, axis=0)


# ─────────────────────────────────────────────────────────────
# Background worker
# ─────────────────────────────────────────────────────────────

def _capture_worker(frame: np.ndarray, state: CaptureState) -> None:
    """Chạy trong daemon thread: thử các detector theo thứ tự ưu tiên."""
    for detector in DETECTORS:
        try:
            result = DeepFace.represent(
                img_path=frame,
                model_name="ArcFace",
                detector_backend=detector,
                enforce_detection=True,
                align=True,
            )
            state.add_embedding(np.array(result[0]["embedding"]), detector)
            return
        except Exception:
            continue
    state.set_fail()


# ─────────────────────────────────────────────────────────────
# Main registration flow
# ─────────────────────────────────────────────────────────────

def register_student(name: str) -> None:
    known = load_known_faces()

    if name in known:
        print(f"⚠️  Sinh viên '{name}' đã tồn tại trong hệ thống!")
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    print(f"\n=== ĐANG ĐĂNG KÝ SINH VIÊN: {name} ===")
    print("Hướng dẫn:")
    print("  • Ngồi thẳng, nhìn trực diện vào camera")
    print("  • Đảm bảo ánh sáng tốt, không đeo kính/mũ")
    print(f"  • Nhấn C để chụp ({REQUIRED_SHOTS} lần)")
    print("  • Nhấn Q để thoát\n")

    state = CaptureState()

    while state.count < REQUIRED_SHOTS:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # ── Hướng dẫn cố định ──
        cv2.putText(display, "NHIN THANG VAO CAMERA", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(display,
                    f"Lan thu: {state.count + 1}/{REQUIRED_SHOTS}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # ── Trạng thái động ──
        if state.is_processing:
            cv2.putText(display, "Dang xu ly...", (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        elif state.last_message:
            color = (0, 220, 0) if state.last_ok else (0, 0, 220)
            # Hiển thị ASCII-safe (OpenCV không render tiếng Việt)
            safe_msg = (
                state.last_message
                .replace("✅", "[OK]")
                .replace("❌", "[X]")
                .encode("ascii", errors="replace")
                .decode("ascii")
            )
            cv2.putText(display, safe_msg, (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        cv2.imshow(f"Dang dang ky: {name}", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('c'), ord('C')) and not state.is_processing:
            state.start_processing()
            threading.Thread(
                target=_capture_worker,
                args=(frame.copy(), state),
                daemon=True,
            ).start()
        elif key in (ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Lưu kết quả ──
    if state.count >= MIN_SHOTS:
        avg_emb    = state.get_average_embedding()
        known[name] = avg_emb
        save_known_faces(known)
        print(f"\n🎉 ĐĂNG KÝ THÀNH CÔNG: {name}")
        print(f"   Đã lưu trung bình từ {state.count} mẫu khuôn mặt.")
    else:
        print(f"\n❌ Đăng ký '{name}' THẤT BẠI.")
        print(
            f"   Lý do: chỉ thu được {state.count}/{MIN_SHOTS} mẫu tối thiểu.\n"
            "   Vui lòng thử lại với ánh sáng tốt hơn."
        )


# ─────────────────────────────────────────────────────────────
# Entry point (cả `python register.py` lẫn script `register`)
# ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=== HỆ THỐNG ĐĂNG KÝ KHUÔN MẶT ===")
    while True:
        name = input("\nNhập tên sinh viên (hoặc 'exit' để thoát): ").strip()
        if not name or name.lower() == "exit":
            print("Đã thoát chương trình đăng ký.")
            break
        register_student(name)


if __name__ == "__main__":
    main()