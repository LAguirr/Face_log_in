"""Live recognition window displaying matched names, similarity, liveness, tracking & telemetry."""

from __future__ import annotations

from datetime import datetime
import threading
import time
from typing import Callable

import customtkinter as ctk
import cv2
from PIL import Image

from app.camera import open_camera, read_frame
from app.renderer import draw_recognition_overlay
from core.pipeline import FaceRecognitionPipeline, FrameAnalysis


class RecognizeWindow(ctk.CTkToplevel):
    """Real-time camera recognition window with telemetry and recognition event log."""

    def __init__(
        self,
        master: ctk.CTk,
        pipeline: FaceRecognitionPipeline,
        camera_index: int = 0,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.pipeline = pipeline
        self.camera_index = camera_index
        self.on_close_callback = on_close

        self.title("Live Recognition — Face Log-In")
        self.geometry("1120x640")
        self.minsize(980, 560)

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_pil: Image.Image | None = None
        self._latest_analysis: FrameAnalysis | None = None
        self._latest_fps: float = 0.0
        self._camera_error: str | None = None

        self._paused = False
        self._logged_track_states: dict[int, tuple[str, str]] = {}
        self._preview_ctk_img: ctk.CTkImage | None = None

        self.pipeline.reset_tracking()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._handle_close)

        self._worker = threading.Thread(target=self._camera_loop, daemon=True)
        self._worker.start()
        self.after(30, self._refresh_ui)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # Left: Live annotated camera feed
        video_frame = ctk.CTkFrame(self, corner_radius=12)
        video_frame.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        video_frame.grid_rowconfigure(0, weight=1)
        video_frame.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(video_frame, text="Starting camera...", font=("Segoe UI", 15))
        self.video_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Right: Telemetry, controls, active face details & log
        panel = ctk.CTkFrame(self, corner_radius=12)
        panel.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(5, weight=1)

        ctk.CTkLabel(panel, text="Live Recognition", font=("Segoe UI", 20, "bold")).grid(
            row=0, column=0, padx=16, pady=(14, 6), sticky="w"
        )

        # Telemetry card
        tel_card = ctk.CTkFrame(panel, corner_radius=8)
        tel_card.grid(row=1, column=0, padx=16, pady=(0, 10), sticky="ew")
        self.telemetry_label = ctk.CTkLabel(
            tel_card,
            text="FPS: -- | Latency: -- ms | Users: 0",
            font=("Consolas", 12),
            justify="left",
        )
        self.telemetry_label.pack(anchor="w", padx=12, pady=8)

        # Controls card
        ctrl_card = ctk.CTkFrame(panel, corner_radius=8)
        ctrl_card.grid(row=2, column=0, padx=16, pady=(0, 10), sticky="ew")
        ctrl_card.grid_columnconfigure(0, weight=1)

        self.thresh_label = ctk.CTkLabel(
            ctrl_card,
            text=f"Similarity Threshold: {self.pipeline.config.similarity_threshold:.2f}",
            font=("Segoe UI", 12, "bold"),
        )
        self.thresh_label.grid(row=0, column=0, padx=12, pady=(8, 2), sticky="w")

        self.thresh_slider = ctk.CTkSlider(
            ctrl_card,
            from_=0.30,
            to=0.75,
            number_of_steps=45,
            command=self._on_threshold_change,
        )
        self.thresh_slider.set(self.pipeline.config.similarity_threshold)
        self.thresh_slider.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="ew")

        switches = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        switches.grid(row=2, column=0, padx=12, pady=(2, 10), sticky="ew")
        self.liveness_var = ctk.BooleanVar(value=True)
        self.mirror_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(switches, text="Liveness", variable=self.liveness_var).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkSwitch(switches, text="Mirror", variable=self.mirror_var).pack(side="left")

        self.pause_btn = ctk.CTkButton(
            switches, text="Pause", width=80, fg_color="gray35", command=self._toggle_pause
        )
        self.pause_btn.pack(side="right")

        # Active faces card
        ctk.CTkLabel(panel, text="Detected Face Details", font=("Segoe UI", 13, "bold")).grid(
            row=3, column=0, padx=16, pady=(2, 4), sticky="w"
        )
        self.face_details_box = ctk.CTkTextbox(panel, height=130, font=("Consolas", 12))
        self.face_details_box.grid(row=4, column=0, padx=16, pady=(0, 10), sticky="ew")
        self.face_details_box.configure(state="disabled")

        # Recognition event log
        log_header = ctk.CTkFrame(panel, fg_color="transparent")
        log_header.grid(row=5, column=0, padx=16, pady=(0, 12), sticky="nsew")
        log_header.grid_rowconfigure(1, weight=1)
        log_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(log_header, text="Recognition Log", font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, pady=(0, 4), sticky="w"
        )
        ctk.CTkButton(
            log_header, text="Clear", width=60, height=24, fg_color="gray30", command=self._clear_log
        ).grid(row=0, column=1, pady=(0, 4), sticky="e")

        self.log_box = ctk.CTkTextbox(log_header, font=("Consolas", 11))
        self.log_box.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.log_box.configure(state="disabled")

        ctk.CTkButton(panel, text="Close", fg_color="gray28", command=self._handle_close).grid(
            row=6, column=0, padx=16, pady=(0, 14), sticky="ew"
        )

    def _on_threshold_change(self, value: float) -> None:
        self.pipeline.config.similarity_threshold = round(float(value), 2)
        self.thresh_label.configure(
            text=f"Similarity Threshold: {self.pipeline.config.similarity_threshold:.2f}"
        )

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.pause_btn.configure(text="Resume" if self._paused else "Pause")

    def _clear_log(self) -> None:
        self._logged_track_states.clear()
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _append_log(self, line: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("1.0", line + "\n")
        self.log_box.configure(state="disabled")

    def _camera_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_ts = time.perf_counter()
        fps_ema = 0.0
        try:
            cap = open_camera(
                self.camera_index,
                self.pipeline.config.camera_width,
                self.pipeline.config.camera_height,
            )
            while not self._stop_event.is_set():
                if self._paused:
                    time.sleep(0.05)
                    continue

                frame = read_frame(cap, mirror=self.mirror_var.get())
                if frame is None:
                    time.sleep(0.02)
                    continue

                analysis = self.pipeline.process_frame(
                    frame, run_liveness=self.liveness_var.get()
                )
                annotated = draw_recognition_overlay(frame, analysis)
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                now = time.perf_counter()
                dt = max(1e-4, now - last_ts)
                last_ts = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                with self._lock:
                    self._latest_pil = pil_img
                    self._latest_analysis = analysis
                    self._latest_fps = fps_ema
        except Exception as exc:
            with self._lock:
                self._camera_error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def _refresh_ui(self) -> None:
        if self._stop_event.is_set():
            return

        with self._lock:
            pil_img = self._latest_pil
            analysis = self._latest_analysis
            fps = self._latest_fps
            err = self._camera_error

        if err is not None:
            self.video_label.configure(text=f"Camera Error:\n{err}", image=None)
        elif pil_img is not None:
            self._preview_ctk_img = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=(620, 465)
            )
            self.video_label.configure(image=self._preview_ctk_img, text="")

        if analysis is not None:
            self.telemetry_label.configure(
                text=(
                    f"FPS: {fps:4.1f} | Total: {analysis.total_ms:4.1f} ms | "
                    f"Users: {self.pipeline.store.user_count}\n"
                    f"Det: {analysis.det_ms:4.1f}ms | Trk: {analysis.track_ms:3.1f}ms | "
                    f"Live: {analysis.liveness_ms:3.1f}ms | Emb: {analysis.embed_ms:4.1f}ms"
                )
            )
            self._update_face_details(analysis)

        self.after(30, self._refresh_ui)

    def _update_face_details(self, analysis: FrameAnalysis) -> None:
        lines: list[str] = []
        now_str = datetime.now().strftime("%H:%M:%S")
        for face in analysis.faces:
            sr = face.search_result
            live_str = (
                f"{face.liveness.label} ({face.liveness.live_score * 100:.0f}%)"
                if face.liveness is not None
                else "DISABLED"
            )
            role_part = f" [{sr.user.role}]" if sr.user and sr.user.role else ""
            samples_part = f" | Samples: {sr.user.sample_count}" if sr.user else ""
            reg_part = f"\n  Enrolled: {sr.user.created_at[:10]}" if sr.user else ""
            lines.append(
                f"Track #{face.track_id}: {sr.name}{role_part}\n"
                f"  Similarity: {sr.confidence_pct:5.1f}% ({sr.similarity:.3f}) | "
                f"Liveness: {live_str}{samples_part}{reg_part}"
            )

            live_key = face.liveness.label if face.liveness is not None else "OFF"
            state_key = (sr.name, live_key)
            if self._logged_track_states.get(face.track_id) != state_key:
                self._logged_track_states[face.track_id] = state_key
                self._append_log(
                    f"[{now_str}] #{face.track_id} {sr.name} ({sr.confidence_pct:.1f}%) | {live_key}"
                )

        if not lines:
            lines.append("No face currently in frame.")

        self.face_details_box.configure(state="normal")
        self.face_details_box.delete("1.0", "end")
        self.face_details_box.insert("1.0", "\n\n".join(lines))
        self.face_details_box.configure(state="disabled")

    def _handle_close(self) -> None:
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)
        if self.on_close_callback is not None:
            self.on_close_callback()
        self.destroy()
