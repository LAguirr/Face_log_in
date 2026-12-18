"""Application entry point and main launcher window for Face Log-In."""

from __future__ import annotations

import customtkinter as ctk

from app.ui_recognize import RecognizeWindow
from app.ui_register import RegisterWindow
from core.config import AppConfig
from core.pipeline import FaceRecognitionPipeline


class MainWindow(ctk.CTk):
    """Launcher window providing access to Registration, Recognition, and stored profiles."""

    def __init__(self, pipeline: FaceRecognitionPipeline | None = None) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.pipeline = pipeline or FaceRecognitionPipeline(AppConfig())
        self._active_child: ctk.CTkToplevel | None = None

        self.title("Face Log-In — Facial Recognition System")
        self.geometry("680x540")
        self.minsize(600, 480)

        self._build_ui()
        self._refresh_users_list()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        header = ctk.CTkFrame(self, corner_radius=12)
        header.grid(row=0, column=0, padx=20, pady=(20, 12), sticky="ew")

        ctk.CTkLabel(header, text="Face Log-In", font=("Segoe UI", 26, "bold")).pack(
            anchor="w", padx=18, pady=(14, 2)
        )
        ctk.CTkLabel(
            header,
            text="SCRFD-500M · MobileFaceNet · ByteTrack · MiniFASNetV2 · FAISS (CPU)",
            font=("Segoe UI", 12),
            text_color="gray70",
        ).pack(anchor="w", padx=18, pady=(0, 14))

        # Camera selector + primary actions
        action_card = ctk.CTkFrame(self, corner_radius=12)
        action_card.grid(row=1, column=0, padx=20, pady=(0, 12), sticky="ew")
        action_card.grid_columnconfigure((0, 1), weight=1)

        cam_row = ctk.CTkFrame(action_card, fg_color="transparent")
        cam_row.grid(row=0, column=0, columnspan=2, padx=16, pady=(14, 8), sticky="ew")
        ctk.CTkLabel(cam_row, text="Camera Index:", font=("Segoe UI", 13, "bold")).pack(
            side="left", padx=(0, 8)
        )
        self.cam_entry = ctk.CTkEntry(cam_row, width=60)
        self.cam_entry.insert(0, str(self.pipeline.config.camera_index))
        self.cam_entry.pack(side="left")

        self.users_summary_label = ctk.CTkLabel(
            cam_row, text="Registered: 0", font=("Segoe UI", 13), text_color="gray75"
        )
        self.users_summary_label.pack(side="right")

        self.register_btn = ctk.CTkButton(
            action_card,
            text="Register New Face",
            height=48,
            font=("Segoe UI", 15, "bold"),
            fg_color="#1f6aa5",
            command=self._open_register,
        )
        self.register_btn.grid(row=1, column=0, padx=(16, 8), pady=(6, 16), sticky="ew")

        self.recognize_btn = ctk.CTkButton(
            action_card,
            text="Start Live Recognition",
            height=48,
            font=("Segoe UI", 15, "bold"),
            fg_color="#2d8a4e",
            hover_color="#236e3e",
            command=self._open_recognize,
        )
        self.recognize_btn.grid(row=1, column=1, padx=(8, 16), pady=(6, 16), sticky="ew")

        ctk.CTkLabel(
            self, text="Registered Profiles", font=("Segoe UI", 15, "bold")
        ).grid(row=2, column=0, padx=24, pady=(4, 4), sticky="w")

        self.users_scroll = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.users_scroll.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.users_scroll.grid_columnconfigure(0, weight=1)

    def _get_camera_index(self) -> int:
        try:
            return max(0, int(self.cam_entry.get().strip()))
        except ValueError:
            return 0

    def _set_launch_buttons_state(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.register_btn.configure(state=state)
        self.recognize_btn.configure(state=state)

    def _on_child_closed(self) -> None:
        self._active_child = None
        self._set_launch_buttons_state(True)
        self._refresh_users_list()

    def _open_register(self) -> None:
        if self._active_child is not None:
            return
        self._set_launch_buttons_state(False)
        self._active_child = RegisterWindow(
            self,
            self.pipeline,
            camera_index=self._get_camera_index(),
            on_user_saved=self._refresh_users_list,
            on_close=self._on_child_closed,
        )

    def _open_recognize(self) -> None:
        if self._active_child is not None:
            return
        self._set_launch_buttons_state(False)
        self._active_child = RecognizeWindow(
            self,
            self.pipeline,
            camera_index=self._get_camera_index(),
            on_close=self._on_child_closed,
        )

    def _delete_user(self, user_id: str) -> None:
        self.pipeline.store.delete_user(user_id)
        self._refresh_users_list()

    def _refresh_users_list(self) -> None:
        for widget in self.users_scroll.winfo_children():
            widget.destroy()

        users = self.pipeline.store.list_users()
        self.users_summary_label.configure(
            text=f"Registered: {len(users)} user(s) · {self.pipeline.store.vector_count} vectors"
        )

        if not users:
            ctk.CTkLabel(
                self.users_scroll,
                text="No faces registered yet. Click 'Register New Face' to add yourself.",
                font=("Segoe UI", 13),
                text_color="gray70",
            ).grid(row=0, column=0, padx=12, pady=18, sticky="w")
            return

        for idx, profile in enumerate(users):
            row = ctk.CTkFrame(self.users_scroll, corner_radius=8)
            row.grid(row=idx, column=0, padx=6, pady=5, sticky="ew")
            row.grid_columnconfigure(0, weight=1)

            role_str = f" · {profile.role}" if profile.role else ""
            info = (
                f"{profile.name}{role_str}  "
                f"({profile.sample_count} samples · {profile.created_at[:10]} · ID: {profile.user_id})"
            )
            ctk.CTkLabel(row, text=info, font=("Segoe UI", 13)).grid(
                row=0, column=0, padx=12, pady=10, sticky="w"
            )
            ctk.CTkButton(
                row,
                text="Delete",
                width=72,
                fg_color="#8e2c24",
                hover_color="#6e201a",
                command=lambda uid=profile.user_id: self._delete_user(uid),
            ).grid(row=0, column=1, padx=10, pady=8, sticky="e")


def main() -> None:
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
