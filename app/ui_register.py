"""Registration window for capturing quality-checked face samples and saving user profiles."""

from __future__ import annotations

import threading
import time
from typing import Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from app.camera import open_camera, read_frame
from app.renderer import draw_registration_overlay
from core.pipeline import FaceRecognitionPipeline, RegistrationSample


class RegisterWindow(ctk.CTkToplevel):
    """Window to capture a new user's face samples and persist them in FAISS."""

    def __init__(
        self,
        master: ctk.CTk,
        pipeline: FaceRecognitionPipeline,
        camera_index: int = 0,
        on_user_saved: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.pipeline = pipeline
        self.camera_index = camera_index
        self.on_user_saved = on_user_saved
        self.on_close_callback = on_close

        self.title("Register New Face — Face Log-In")
        self.geometry("1040x600")
        self.minsize(920, 540)

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_pil: Image.Image | None = None
        self._latest_raw_bgr: np.ndarray | None = None
        self._latest_sample: RegistrationSample | None = None
        self._camera_error: str | None = None

        self._captured_embeddings: list[np.ndarray] = []
        self._thumbnail_bgr: np.ndarray | None = None
        self._auto_capture_active = False
        self._last_auto_capture_ts = 0.0

        self._preview_ctk_img: ctk.CTkImage | None = None
        self._thumb_ctk_img: ctk.CTkImage | None = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._handle_close)

        self._worker = threading.Thread(target=self._camera_loop, daemon=True)
        self._worker.start()
        self.after(30, self._refresh_ui)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # Left: Webcam feed
        video_frame = ctk.CTkFrame(self, corner_radius=12)
        video_frame.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        video_frame.grid_rowconfigure(0, weight=1)
        video_frame.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(video_frame, text="Starting camera...", font=("Segoe UI", 15))
        self.video_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Right: Form & capture controls
        ctrl = ctk.CTkFrame(self, corner_radius=12)
        ctrl.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        ctrl.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(ctrl, text="Register New Face", font=("Segoe UI", 20, "bold")).grid(
            row=0, column=0, padx=16, pady=(16, 4), sticky="w"
        )
        ctk.CTkLabel(
            ctrl,
            text="Look at the camera, capture samples, then save your profile.",
            font=("Segoe UI", 12),
            text_color="gray70",
        ).grid(row=1, column=0, padx=16, pady=(0, 12), sticky="w")

        ctk.CTkLabel(ctrl, text="Full Name *", font=("Segoe UI", 13, "bold")).grid(
            row=2, column=0, padx=16, pady=(4, 2), sticky="w"
        )
        self.name_entry = ctk.CTkEntry(ctrl, placeholder_text="e.g. Lino")
        self.name_entry.grid(row=3, column=0, padx=16, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(ctrl, text="Role / Label (optional)", font=("Segoe UI", 13, "bold")).grid(
            row=4, column=0, padx=16, pady=(2, 2), sticky="w"
        )
        self.role_entry = ctk.CTkEntry(ctrl, placeholder_text="e.g. Owner / Student")
        self.role_entry.grid(row=5, column=0, padx=16, pady=(0, 12), sticky="ew")

        toggles = ctk.CTkFrame(ctrl, fg_color="transparent")
        toggles.grid(row=6, column=0, padx=16, pady=(0, 10), sticky="ew")
        self.liveness_var = ctk.BooleanVar(value=True)
        self.mirror_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(toggles, text="Liveness Check", variable=self.liveness_var).pack(
            side="left", padx=(0, 16)
        )
        ctk.CTkSwitch(toggles, text="Mirror Camera", variable=self.mirror_var).pack(side="left")

        # Progress & thumbnail row
        sample_row = ctk.CTkFrame(ctrl, corner_radius=8)
        sample_row.grid(row=7, column=0, padx=16, pady=(2, 10), sticky="ew")
        sample_row.grid_columnconfigure(1, weight=1)

        self.thumb_label = ctk.CTkLabel(
            sample_row, text="No\nPreview", width=84, height=84, fg_color="gray20", corner_radius=8
        )
        self.thumb_label.grid(row=0, column=0, rowspan=2, padx=10, pady=10)

        target = self.pipeline.config.register_samples
        self.sample_count_label = ctk.CTkLabel(
            sample_row,
            text=f"Captured: 0 / {target} samples",
            font=("Segoe UI", 13, "bold"),
        )
        self.sample_count_label.grid(row=0, column=1, padx=(4, 10), pady=(12, 2), sticky="w")

        self.progress_bar = ctk.CTkProgressBar(sample_row)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=1, column=1, padx=(4, 12), pady=(2, 12), sticky="ew")

        # Capture action buttons
        btn_row = ctk.CTkFrame(ctrl, fg_color="transparent")
        btn_row.grid(row=8, column=0, padx=16, pady=(4, 8), sticky="ew")
        btn_row.grid_columnconfigure((0, 1), weight=1)

        self.capture_btn = ctk.CTkButton(
            btn_row, text="Capture 1 Sample", command=self._capture_one_sample
        )
        self.capture_btn.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.auto_btn = ctk.CTkButton(
            btn_row,
            text=f"Auto-Capture ({target})",
            fg_color="#1f6aa5",
            command=self._toggle_auto_capture,
        )
        self.auto_btn.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        self.save_btn = ctk.CTkButton(
            ctrl,
            text="Save Face Profile",
            height=40,
            fg_color="#2d8a4e",
            hover_color="#236e3e",
            command=self._save_profile,
        )
        self.save_btn.grid(row=9, column=0, padx=16, pady=(6, 6), sticky="ew")

        bottom_row = ctk.CTkFrame(ctrl, fg_color="transparent")
        bottom_row.grid(row=10, column=0, padx=16, pady=(2, 8), sticky="ew")
        bottom_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            bottom_row, text="Reset Samples", fg_color="gray35", command=self._reset_samples
        ).grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(
            bottom_row, text="Close", fg_color="gray28", command=self._handle_close
        ).grid(row=0, column=1, padx=(6, 0), sticky="ew")

        self.status_label = ctk.CTkLabel(
            ctrl,
            text="Position your face inside the camera frame.",
            font=("Segoe UI", 12),
            text_color="gray75",
            wraplength=320,
            justify="left",
        )
        self.status_label.grid(row=11, column=0, padx=16, pady=(6, 12), sticky="w")

    def _camera_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            cap = open_camera(
                self.camera_index,
                self.pipeline.config.camera_width,
                self.pipeline.config.camera_height,
            )
            while not self._stop_event.is_set():
                frame = read_frame(cap, mirror=self.mirror_var.get())
                if frame is None:
                    time.sleep(0.02)
                    continue

                sample = self.pipeline.evaluate_registration_frame(
                    frame,
                    extract_embedding=False,
                    require_liveness=self.liveness_var.get(),
                )
                annotated = draw_registration_overlay(frame, sample)
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                with self._lock:
                    self._latest_pil = pil_img
                    self._latest_raw_bgr = frame
                    self._latest_sample = sample
        except Exception as exc:
            with self._lock:
                self._camera_error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def _capture_one_sample(self, silent: bool = False) -> bool:
        with self._lock:
            raw_bgr = None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()

        if raw_bgr is None:
            if not silent:
                self.status_label.configure(text="Camera frame not ready yet.", text_color="#f5b041")
            return False

        evaluated = self.pipeline.evaluate_registration_frame(
            raw_bgr,
            extract_embedding=True,
            require_liveness=self.liveness_var.get(),
        )
        if evaluated is None or not evaluated.ready or evaluated.embedding is None:
            if not silent:
                msg = evaluated.status_message if evaluated else "No face detected."
                self.status_label.configure(text=msg, text_color="#f5b041")
            return False

        self._captured_embeddings.append(evaluated.embedding)
        if self._thumbnail_bgr is None and evaluated.aligned_face is not None:
            self._thumbnail_bgr = evaluated.aligned_face.copy()
            thumb_rgb = cv2.cvtColor(self._thumbnail_bgr, cv2.COLOR_BGR2RGB)
            self._thumb_ctk_img = ctk.CTkImage(
                light_image=Image.fromarray(thumb_rgb),
                dark_image=Image.fromarray(thumb_rgb),
                size=(84, 84),
            )
            self.thumb_label.configure(image=self._thumb_ctk_img, text="")

        self._update_sample_progress()
        self.status_label.configure(
            text=f"Captured sample #{len(self._captured_embeddings)}.", text_color="#58d68d"
        )
        return True

    def _toggle_auto_capture(self) -> None:
        target = self.pipeline.config.register_samples
        if self._auto_capture_active:
            self._auto_capture_active = False
            self.auto_btn.configure(text=f"Auto-Capture ({target})", fg_color="#1f6aa5")
            return

        if len(self._captured_embeddings) >= target:
            self._reset_samples()
        self._auto_capture_active = True
        self._last_auto_capture_ts = 0.0
        self.auto_btn.configure(text="Stop Auto-Capture", fg_color="#b03a2e")

    def _update_sample_progress(self) -> None:
        target = max(1, self.pipeline.config.register_samples)
        count = len(self._captured_embeddings)
        self.sample_count_label.configure(text=f"Captured: {count} / {target} samples")
        self.progress_bar.set(min(1.0, count / float(target)))

    def _reset_samples(self) -> None:
        self._auto_capture_active = False
        target = self.pipeline.config.register_samples
        self.auto_btn.configure(text=f"Auto-Capture ({target})", fg_color="#1f6aa5")
        self._captured_embeddings.clear()
        self._thumbnail_bgr = None
        self._thumb_ctk_img = None
        self.thumb_label.configure(image=None, text="No\nPreview")
        self._update_sample_progress()
        self.status_label.configure(text="Samples cleared.", text_color="gray75")

    def _save_profile(self) -> None:
        name = self.name_entry.get().strip()
        if not name:
            self.status_label.configure(text="Please enter a name before saving.", text_color="#ec7063")
            return
        if not self._captured_embeddings:
            self.status_label.configure(
                text="Capture at least 1 face sample before saving.", text_color="#ec7063"
            )
            return

        role = self.role_entry.get().strip()
        profile = self.pipeline.store.register_user(
            name=name,
            embeddings=np.vstack(self._captured_embeddings),
            role=role,
            thumbnail_bgr=self._thumbnail_bgr,
        )
        self.status_label.configure(
            text=f"Saved '{profile.name}' ({profile.sample_count} samples, ID: {profile.user_id}).",
            text_color="#58d68d",
        )
        if self.on_user_saved is not None:
            self.on_user_saved()
        self._captured_embeddings.clear()
        self._thumbnail_bgr = None
        self._auto_capture_active = False
        self.auto_btn.configure(
            text=f"Auto-Capture ({self.pipeline.config.register_samples})", fg_color="#1f6aa5"
        )
        self.name_entry.delete(0, "end")
        self.role_entry.delete(0, "end")
        self._update_sample_progress()

    def _refresh_ui(self) -> None:
        if self._stop_event.is_set():
            return

        with self._lock:
            pil_img = self._latest_pil
            sample = self._latest_sample
            err = self._camera_error

        if err is not None:
            self.video_label.configure(text=f"Camera Error:\n{err}", image=None)
        elif pil_img is not None:
            self._preview_ctk_img = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=(600, 450)
            )
            self.video_label.configure(image=self._preview_ctk_img, text="")

        if self._auto_capture_active and sample is not None and sample.ready:
            now = time.monotonic()
            target = self.pipeline.config.register_samples
            if now - self._last_auto_capture_ts >= 0.35 and len(self._captured_embeddings) < target:
                if self._capture_one_sample(silent=True):
                    self._last_auto_capture_ts = now
                if len(self._captured_embeddings) >= target:
                    self._auto_capture_active = False
                    self.auto_btn.configure(text=f"Auto-Capture ({target})", fg_color="#1f6aa5")
                    self.status_label.configure(
                        text=f"Captured {target} samples! Enter a name and click Save.",
                        text_color="#58d68d",
                    )

        self.after(30, self._refresh_ui)

    def _handle_close(self) -> None:
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)
        if self.on_close_callback is not None:
            self.on_close_callback()
        self.destroy()
