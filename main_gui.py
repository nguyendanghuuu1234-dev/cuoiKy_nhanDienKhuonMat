import customtkinter as ctk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime

# Import từ project của bạn
from utils import load_known_faces, log_attendance, cosine_similarity
from deepface import DeepFace
import numpy as np
import queue

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class FaceRecognitionWorker(threading.Thread):
    def __init__(self, known_faces: dict, threshold: float = 0.60):
        super().__init__(daemon=True)
        self.known = known_faces
        self.threshold = threshold
        self.input_q = queue.Queue(maxsize=3)
        self.output_q = queue.Queue(maxsize=3)
        self.running = True

    def run(self):
        while self.running:
            try:
                frame = self.input_q.get(timeout=0.5)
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
                    if area["w"] * area["h"] < 80 * 80:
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

                    recognized = best_name != "Unknown" and best_sim >= self.threshold

                    detections.append({
                        "name": best_name,
                        "confidence": best_sim,
                        "box": (x, y, w, h),
                        "recognized": recognized
                    })
            except:
                pass

            try:
                self.output_q.put_nowait(detections)
            except queue.Full:
                pass

    def submit(self, frame):
        try:
            self.input_q.put_nowait(frame)
        except queue.Full:
            pass

    def stop(self):
        self.running = False


class AttendanceApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("HỆ THỐNG ĐIỂM DANH KHUÔN MẶT - Sinh Viên")
        self.geometry("1100x700")

        self.known = load_known_faces()
        self.attendance_today = {}
        self.cap = None
        self.running = False
        self.worker = None
        self.detections = []

        self.create_widgets()

    def create_widgets(self):
        # Tiêu đề
        title = ctk.CTkLabel(self, text="HỆ THỐNG ĐIỂM DANH KHUÔN MẶT THỜI GIAN THỰC", 
                             font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=15)

        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Left panel
        left_frame = ctk.CTkFrame(main_frame, width=280)
        left_frame.pack(side="left", fill="y", padx=(0, 15))

        ctk.CTkLabel(left_frame, text="Chức năng", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)

        ctk.CTkButton(left_frame, text="📋 Đăng ký Sinh viên Mới", 
                      command=self.register_student, height=45, fg_color="#1f6aa5").pack(pady=8, padx=20, fill="x")

        self.start_btn = ctk.CTkButton(left_frame, text="▶️ Bắt đầu Điểm danh", 
                                       command=self.start_attendance, height=45, fg_color="green")
        self.start_btn.pack(pady=8, padx=20, fill="x")

        self.stop_btn = ctk.CTkButton(left_frame, text="⏹️ Dừng Điểm danh", 
                                      command=self.stop_attendance, height=45, fg_color="red", state="disabled")
        self.stop_btn.pack(pady=8, padx=20, fill="x")

        ctk.CTkButton(left_frame, text="📊 Xuất Báo cáo Hôm nay", 
                      command=self.export_report, height=45).pack(pady=8, padx=20, fill="x")

        ctk.CTkButton(left_frame, text="❌ Thoát", command=self.quit, height=45).pack(pady=20, padx=20, fill="x")

        # Camera frame
        self.video_label = ctk.CTkLabel(main_frame, text="Nhấn 'Bắt đầu Điểm danh' để mở camera")
        self.video_label.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.status_label = ctk.CTkLabel(self, text="Sẵn sàng...", font=ctk.CTkFont(size=14))
        self.status_label.pack(pady=5)

    def register_student(self):
        name = ctk.CTkInputDialog(text="Nhập tên sinh viên đầy đủ:", title="Đăng ký Sinh viên").get_input()
        if name and name.strip():
            from register import register_student
            threading.Thread(target=register_student, args=(name.strip(),), daemon=True).start()

    def start_attendance(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở webcam!")
            return

        self.known = load_known_faces()   # Load lại database mới nhất
        if not self.known:
            messagebox.showwarning("Cảnh báo", "Chưa có sinh viên nào được đăng ký!")
            return

        self.worker = FaceRecognitionWorker(self.known, threshold=0.60)
        self.worker.start()

        self.running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_label.configure(text="Đang điểm danh...")

        threading.Thread(target=self.update_video, daemon=True).start()

    def update_video(self):
        frame_count = 0
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % 3 == 0 and self.worker:
                self.worker.submit(frame.copy())

            # Lấy kết quả nhận diện
            try:
                self.detections = self.worker.output_q.get_nowait()
            except queue.Empty:
                pass

            # Vẽ khung và tên
            display_frame = frame.copy()
            for d in self.detections:
                if d.get("box"):
                    x, y, w, h = d["box"]
                    color = (0, 255, 0) if d["recognized"] else (0, 0, 255)
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                    text = f"{d['name']} ({d['confidence']:.2f})"
                    cv2.putText(display_frame, text, (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if d["recognized"] and d["name"] not in self.attendance_today:
                        self.attendance_today[d["name"]] = datetime.now().strftime("%H:%M:%S")

            # Convert sang ImageTk
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb_frame)
            imgtk = ImageTk.PhotoImage(image=img)

            self.video_label.configure(image=imgtk)
            self.video_label.image = imgtk

            time.sleep(0.03)

    def stop_attendance(self):
        self.running = False
        if self.worker:
            self.worker.stop()
        if self.cap:
            self.cap.release()

        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

        log_attendance(self.attendance_today)
        messagebox.showinfo("Kết thúc", f"Buổi điểm danh kết thúc!\nTổng có mặt: {len(self.attendance_today)}")

    def export_report(self):
        if self.attendance_today:
            log_attendance(self.attendance_today)
            messagebox.showinfo("Thành công", "Đã xuất báo cáo CSV!")
        else:
            messagebox.showwarning("Thông báo", "Chưa có dữ liệu điểm danh!")

if __name__ == "__main__":
    app = AttendanceApp()
    app.mainloop()