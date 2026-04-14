"""
attendance.py — Hệ thống điểm danh khuôn mặt (Phiên bản SỬA LỖI + TỐI ƯU)
"""

from __future__ import annotations

import os
import queue
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image, ImageDraw, ImageFont

from utils import load_known_faces, cosine_similarity, log_attendance


# ========================== FONT TIẾNG VIỆT ==========================
def _find_font(size: int = 20):
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


_FONT = _find_font(20)


def draw_texts(frame: np.ndarray, labels: list) -> np.ndarray:
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    for text, pos, color_bgr in labels:
        color = (color_bgr[2], color_bgr[1], color_bgr[0])
        draw.text(pos, text, font=_FONT, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ========================== WORKER ==========================
class FaceRecognitionWorker(threading.Thread):
    def __init__(self, known_faces: dict, threshold: float = 0.62):
        super().__init__(daemon=True)
        self.known = known_faces
        self.threshold = threshold
        self.input_q = queue.Queue(maxsize=3)
        self.output_q = queue.Queue(maxsize=3)
        self.running = True

    def run(self):
        while self.running:
            try:
                frame = self.input_q.get(timeout=0.6)
            except queue.Empty:
                continue

            small = cv2.resize(frame, (0, 0), fx=0.4, fy=0.4)
            detections = []

            try:
                face_objs = DeepFace.extract_faces(
                    img_path=small,
                    detector_backend="opencv",
                    enforce_detection=False,
                    align=True
                )

                for face_obj in face_objs:
                    area = face_obj["facial_area"]
                    if area["w"] * area["h"] < 80 * 80:   # bỏ khuôn mặt quá nhỏ
                        continue

                    face_img = face_obj["face"]

                    emb_list = DeepFace.represent(
                        img_path=face_img,
                        model_name="ArcFace",
                        detector_backend="skip",
                        enforce_detection=False
                    )
                    embedding = np.array(emb_list[0]["embedding"])

                    best_name = "Unknown"
                    best_sim = -1.0
                    for name, known_emb in self.known.items():
                        sim = cosine_similarity(embedding, known_emb)
                        if sim > best_sim:
                            best_sim = sim
                            best_name = name

                    scale = 1 / 0.4
                    x = int(area["x"] * scale)
                    y = int(area["y"] * scale)
                    w = int(area["w"] * scale)
                    h = int(area["h"] * scale)

                    recognized = (best_name != "Unknown") and (best_sim >= self.threshold)

                    detections.append({
                        "name": best_name,
                        "sim": best_sim,
                        "box": (x, y, w, h),
                        "recognized": recognized,
                        "confidence": best_sim
                    })
            except Exception:
                pass

            # Push kết quả
            try:
                self.output_q.put_nowait(detections)
            except queue.Full:
                try:
                    self.output_q.get_nowait()
                except queue.Empty:
                    pass
                self.output_q.put_nowait(detections)

    def submit(self, frame: np.ndarray):
        try:
            self.input_q.put_nowait(frame)
        except queue.Full:
            pass

    def stop(self):
        self.running = False


# ========================== MAIN ==========================
def run_attendance():
    known = load_known_faces()
    if not known:
        print("❌ Chưa có sinh viên nào! Chạy register.py trước.")
        return

    print(f"📋 Đã tải {len(known)} sinh viên. Threshold = 0.62")

    worker = FaceRecognitionWorker(known, threshold=0.62)
    worker.start()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không mở được webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("🚀 Đang chạy điểm danh... Nhấn 'q' để thoát | 'r' để reset\n")

    attendance_today: dict = {}
    detections = []
    frame_count = 0
    PROCESS_EVERY = 4

    fps = 0.0
    t_prev = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % PROCESS_EVERY == 0:
            worker.submit(frame.copy())

        try:
            detections = worker.output_q.get_nowait()
        except queue.Empty:
            pass

        # ===== VẼ KHUNG & ĐIỂM DANH =====
        labels = []   # ← KHỞI TẠO LẠI Ở ĐÂY (sửa lỗi chính)

        for d in detections:
            if not d.get("box"):
                continue
            x, y, w, h = d["box"]
            conf = d["confidence"]

            if d["recognized"]:
                color = (0, 200, 0)
                thickness = 3
                if d["name"] not in attendance_today:
                    t_str = datetime.now().strftime("%H:%M:%S")
                    attendance_today[d["name"]] = t_str
                    print(f"✅ {d['name']} có mặt ({conf:.3f}) lúc {t_str}")
            else:
                color = (0, 0, 255)
                thickness = 2

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

            status = "OK" if d["recognized"] else "Unknown"
            label = f"{d['name']} ({conf:.2f}) - {status}"
            labels.append((label, (x, max(y - 30, 10)), color))

        # FPS & thông tin
        t_now = time.time()
        if t_prev is not None:
            fps = 0.92 * fps + 0.08 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        total = len(known)
        present = len(attendance_today)
        absent = total - present

        labels.insert(0, (f"FPS: {fps:.1f}", (10, 30), (0, 255, 255)))
        labels.insert(1, (f"Có mặt: {present}/{total}  (Vắng: {absent})", (10, 65), (0, 255, 100)))

        frame = draw_texts(frame, labels)

        cv2.imshow("Diem Danh Khuon Mat - Q: Thoat | R: Reset", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            attendance_today.clear()
            print("🔄 Đã reset điểm danh buổi này!")

    # Cleanup
    worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    log_attendance(attendance_today)
    print(f"\n🏁 Kết thúc buổi. Tổng có mặt: {len(attendance_today)}")


def main():
    run_attendance()


if __name__ == "__main__":
    main()