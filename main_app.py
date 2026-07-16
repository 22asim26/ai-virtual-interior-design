"""Entry point and graphical user interface for the AI Designer.

This module defines the ``DesignApp`` class which uses Tkinter to
implement a multi-screen GUI for creating and managing design
projects.  The application guides the user through creating a new
project (either by generating a base design via the AI module or by
uploading an existing 360 panorama), navigating a 360 view, extracting
frames, editing those frames with inpainting, and chatting with a
separate conversational assistant.  All heavy computation (image
generation, inpainting, chat inference) is offloaded to worker
processes defined in the ``image_module`` and ``chat_module`` packages.

The GUI is intentionally simple and uses only standard Tkinter widgets
so that it runs out-of-the-box without additional GUI dependencies.
"""

from __future__ import annotations

import os
import multiprocessing
import threading
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageTk

import config
import image_module
import chat_module
import project_manager
import utils


class DesignApp(tk.Tk):
    """Main application window for the AI Interior & Exterior Designer."""

    def __init__(self) -> None:
        super().__init__()
        self.title("AI Interior & Exterior Designer")
        self.geometry("1000x700")
        self.resizable(True, True)
        # Keep references to loaded images to prevent garbage collection
        self._image_refs: List[ImageTk.PhotoImage] = []
        # State variables
        self.current_project: Optional[project_manager.ProjectMetadata] = None
        self.base_image: Optional[np.ndarray] = None
        self.current_frame: Optional[project_manager.FrameRecord] = None
        self.mask_image: Optional[Image.Image] = None
        self.history: List[Dict[str, str]] = []  # chat history
        # Initialize the main menu view
        self._build_main_menu()

    # ------------------------------------------------------------------
    # View construction
    # ------------------------------------------------------------------
    def _clear_window(self) -> None:
        """Remove all widgets from the root window."""
        for widget in self.winfo_children():
            widget.destroy()
        self._image_refs.clear()

    def _build_main_menu(self) -> None:
        """Construct the main menu with navigation buttons."""
        self._clear_window()
        frame = ttk.Frame(self)
        frame.pack(expand=True, fill="both", padx=20, pady=20)
        ttk.Label(frame, text="AI Interior & Exterior Designer", font=("Arial", 20, "bold")).pack(pady=20)
        ttk.Button(frame, text="New Project", command=self._show_create_project).pack(pady=10)
        ttk.Button(frame, text="Open Existing Project", command=self._show_project_list).pack(pady=10)
        ttk.Button(frame, text="Chat Assistant", command=self._show_chat_window).pack(pady=10)
        ttk.Button(frame, text="Quit", command=self.destroy).pack(pady=10)

    # ------------------------------------------------------------------
    # Create new project
    # ------------------------------------------------------------------
    def _show_create_project(self) -> None:
        self._clear_window()
        frame = ttk.Frame(self)
        frame.pack(expand=True, fill="both", padx=20, pady=20)
        ttk.Label(frame, text="Create New Project", font=("Arial", 16, "bold")).pack(pady=10)
        # Project title
        title_var = tk.StringVar()
        ttk.Label(frame, text="Project Title:").pack(anchor="w")
        ttk.Entry(frame, textvariable=title_var).pack(fill="x", pady=5)
        # Design type
        design_var = tk.StringVar(value="interior")
        ttk.Label(frame, text="Design Type:").pack(anchor="w")
        design_combo = ttk.Combobox(frame, textvariable=design_var, values=["interior", "exterior"], state="readonly")
        design_combo.pack(fill="x", pady=5)
        # Source type
        source_var = tk.StringVar(value="ai")
        ttk.Label(frame, text="Source:").pack(anchor="w")
        source_combo = ttk.Combobox(frame, textvariable=source_var, values=["ai", "user"], state="readonly")
        source_combo.pack(fill="x", pady=5)
        # Prompt for AI generation
        prompt_var = tk.StringVar()
        prompt_frame = ttk.Frame(frame)
        prompt_label = ttk.Label(prompt_frame, text="Prompt:")
        prompt_entry = ttk.Entry(prompt_frame, textvariable=prompt_var)
        prompt_label.pack(side="left")
        prompt_entry.pack(side="left", fill="x", expand=True)
        prompt_frame.pack(fill="x", pady=5)
        # File upload for user source
        upload_var = tk.StringVar()
        upload_frame = ttk.Frame(frame)
        upload_label = ttk.Label(upload_frame, text="360 Image:")
        upload_entry = ttk.Entry(upload_frame, textvariable=upload_var)
        upload_browse = ttk.Button(upload_frame, text="Browse", command=lambda: self._browse_file(upload_var))
        upload_label.pack(side="left")
        upload_entry.pack(side="left", fill="x", expand=True)
        upload_browse.pack(side="left", padx=5)
        upload_frame.pack(fill="x", pady=5)
        # Update visibility based on source type
        def update_visibility(event: Optional[tk.Event] = None) -> None:
            if source_var.get() == "ai":
                prompt_frame.pack(fill="x", pady=5)
                upload_frame.forget()
            else:
                upload_frame.pack(fill="x", pady=5)
                prompt_frame.forget()
        source_combo.bind("<<ComboboxSelected>>", update_visibility)
        update_visibility()
        # Status label
        status_var = tk.StringVar()
        status_label = ttk.Label(frame, textvariable=status_var, foreground="blue")
        status_label.pack(pady=5)
        # Create button
        def create_project_action() -> None:
            title = title_var.get().strip() or "Untitled Project"
            design = design_var.get()
            source = source_var.get()
            if source == "ai":
                prompt = prompt_var.get().strip()
                if not prompt:
                    messagebox.showerror("Error", "Please enter a prompt for AI generation.")
                    return
                # Indicate progress
                status_var.set("Generating base design, please wait...")
                # Temporary file for generated image
                tmp_dir = tempfile.mkdtemp()
                tmp_path = os.path.join(tmp_dir, "base.png")
                # Run image generation in a thread to avoid blocking the UI
                def _gen() -> None:
                    try:
                        out_path = image_module.generate_design_image(
                            prompt=prompt,
                            design_type=design,
                            output_path=tmp_path,
                            model_dir=os.path.join(config.MODELS_DIR, "stable-diffusion"),
                            demo=config.DEMO_MODE,
                        )
                        self.after(0, lambda: status_var.set("Base design generated. Creating project..."))
                        meta = project_manager.create_project(title, design, "ai")
                        # Copy generated image into project directory
                        rel_path = project_manager.save_base_360(meta.project_id, out_path)
                        # Load base image into memory
                        img = np.array(Image.open(out_path).convert("RGB"))
                        self.current_project = meta
                        self.base_image = img
                        self.after(0, lambda: self._open_project_view(meta))
                    except Exception as e:
                        self.after(0, lambda: messagebox.showerror("Error", f"Failed to generate base design: {e}"))
                threading.Thread(target=_gen, daemon=True).start()
            else:
                file_path = upload_var.get().strip()
                if not file_path or not os.path.isfile(file_path):
                    messagebox.showerror("Error", "Please choose a valid 360 image file.")
                    return
                # Create project immediately
                meta = project_manager.create_project(title, design, "user")
                rel_path = project_manager.save_base_360(meta.project_id, file_path)
                # Load base image
                img = np.array(Image.open(file_path).convert("RGB"))
                self.current_project = meta
                self.base_image = img
                self._open_project_view(meta)
        ttk.Button(frame, text="Create Project", command=create_project_action).pack(pady=10)
        ttk.Button(frame, text="Back", command=self._build_main_menu).pack()

    def _browse_file(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(
            title="Select a 360 equirectangular image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if path:
            var.set(path)

    # ------------------------------------------------------------------
    # Project list
    # ------------------------------------------------------------------
    def _show_project_list(self) -> None:
        self._clear_window()
        frame = ttk.Frame(self)
        frame.pack(expand=True, fill="both", padx=20, pady=20)
        ttk.Label(frame, text="Projects", font=("Arial", 16, "bold")).pack(pady=10)
        projects = project_manager.list_projects()
        if not projects:
            ttk.Label(frame, text="No projects found.").pack()
        listbox = tk.Listbox(frame)
        for i, proj in enumerate(projects):
            listbox.insert(i, f"{proj.project_id[:8]} - {proj.title} ({proj.design_type})")
        listbox.pack(fill="both", expand=True, pady=5)
        def open_selected() -> None:
            sel = listbox.curselection()
            if not sel:
                return
            idx = sel[0]
            proj = projects[idx]
            # Load project and base image
            meta = project_manager.load_project(proj.project_id)
            if not meta:
                messagebox.showerror("Error", "Failed to load project.")
                return
            # Load base image from file
            base_path = os.path.join(project_manager._project_dir(meta.project_id), "base_360.jpg")
            if not os.path.isfile(base_path):
                # try other extension
                for ext in [".png", ".jpeg", ".bmp"]:
                    candidate = os.path.join(project_manager._project_dir(meta.project_id), f"base_360{ext}")
                    if os.path.isfile(candidate):
                        base_path = candidate
                        break
            try:
                img = np.array(Image.open(base_path).convert("RGB"))
            except Exception:
                img = None
            self.current_project = meta
            self.base_image = img
            self._open_project_view(meta)
        ttk.Button(frame, text="Open", command=open_selected).pack(pady=5)
        ttk.Button(frame, text="Back", command=self._build_main_menu).pack()

    # ------------------------------------------------------------------
    # Project view (after creation/opening)
    # ------------------------------------------------------------------
    def _open_project_view(self, meta: project_manager.ProjectMetadata) -> None:
        self._clear_window()
        frame = ttk.Frame(self)
        frame.pack(expand=True, fill="both", padx=20, pady=20)
        ttk.Label(frame, text=f"Project: {meta.title}", font=("Arial", 16, "bold")).pack(pady=10)
        ttk.Button(frame, text="Open 360 Viewer", command=self._open_360_viewer).pack(pady=5)
        ttk.Button(frame, text="View Frames", command=self._show_frames_view).pack(pady=5)
        ttk.Button(frame, text="Back to Main Menu", command=self._build_main_menu).pack(pady=5)

    # ------------------------------------------------------------------
    # 360 viewer
    # ------------------------------------------------------------------
    def _open_360_viewer(self) -> None:
        if self.base_image is None:
            messagebox.showerror("Error", "Base 360 image not loaded.")
            return
        self._clear_window()
        # local variables for yaw/pitch/fov
        yaw_var = tk.DoubleVar(value=0.0)
        pitch_var = tk.DoubleVar(value=0.0)
        fov_var = tk.DoubleVar(value=90.0)
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        ttk.Label(frame, text="360 Viewer", font=("Arial", 16, "bold")).pack(pady=5)
        # Canvas for perspective view
        canvas = tk.Canvas(frame, bg="black", width=800, height=400)
        canvas.pack(fill="both", expand=True)
        # Label for angles
        angle_frame = ttk.Frame(frame)
        angle_frame.pack(fill="x")
        ttk.Label(angle_frame, text="Yaw").grid(row=0, column=0)
        yaw_scale = ttk.Scale(angle_frame, from_=-180, to=180, orient="horizontal", variable=yaw_var)
        yaw_scale.grid(row=0, column=1, sticky="we", padx=5)
        ttk.Label(angle_frame, text="Pitch").grid(row=1, column=0)
        pitch_scale = ttk.Scale(angle_frame, from_=-90, to=90, orient="horizontal", variable=pitch_var)
        pitch_scale.grid(row=1, column=1, sticky="we", padx=5)
        ttk.Label(angle_frame, text="FOV").grid(row=2, column=0)
        fov_scale = ttk.Scale(angle_frame, from_=30, to=120, orient="horizontal", variable=fov_var)
        fov_scale.grid(row=2, column=1, sticky="we", padx=5)
        angle_frame.columnconfigure(1, weight=1)
        # Update preview image whenever sliders change
        def update_preview(*_args: object) -> None:
            yaw = yaw_var.get()
            pitch = pitch_var.get()
            fov = fov_var.get()
            # Create perspective view
            try:
                persp = utils.equirectangular_to_perspective(
                    self.base_image,
                    yaw=yaw,
                    pitch=pitch,
                    fov=fov,
                    width=800,
                    height=400,
                )
                # Convert to PIL image and then to PhotoImage
                pil_img = Image.fromarray(persp.astype(np.uint8))
                photo = ImageTk.PhotoImage(pil_img)
                canvas.delete("all")
                canvas.create_image(0, 0, anchor="nw", image=photo)
                self._image_refs.append(photo)  # keep reference
            except Exception as e:
                # If conversion fails, ignore silently
                pass
        # Trace variable changes
        yaw_var.trace_add("write", update_preview)
        pitch_var.trace_add("write", update_preview)
        fov_var.trace_add("write", update_preview)
        # Initialize preview
        update_preview()
        # Capture frame button
        def capture_frame() -> None:
            yaw = yaw_var.get()
            pitch = pitch_var.get()
            fov = fov_var.get()
            # Extract frame with high resolution for editing (e.g., 1024x512)
            out_w, out_h = 1024, 512
            try:
                frame_img = utils.equirectangular_to_perspective(
                    self.base_image,
                    yaw=yaw,
                    pitch=pitch,
                    fov=fov,
                    width=out_w,
                    height=out_h,
                )
                # Save to temp file
                tmp_dir = tempfile.mkdtemp()
                frame_path = os.path.join(tmp_dir, "frame.png")
                Image.fromarray(frame_img.astype(np.uint8)).save(frame_path)
                # Register frame in project metadata
                if self.current_project is not None:
                    record = project_manager.add_frame(
                        self.current_project,
                        frame_path,
                        yaw=float(yaw),
                        pitch=float(pitch),
                        fov=float(fov),
                    )
                    self.current_frame = record
                    # Load frame into memory for editing
                    self.frame_image = frame_img  # type: ignore
                    self._open_edit_view(record)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to capture frame: {e}")
        ttk.Button(frame, text="Capture Frame", command=capture_frame).pack(pady=5)
        ttk.Button(frame, text="Back", command=lambda: self._open_project_view(self.current_project)).pack()

    # ------------------------------------------------------------------
    # Edit view for a single frame
    # ------------------------------------------------------------------
    def _open_edit_view(self, frame_record: project_manager.FrameRecord) -> None:
        self._clear_window()
        # Load frame image from file if not available in memory
        frame_path = os.path.join(project_manager._project_dir(self.current_project.project_id), frame_record.image_path)  # type: ignore
        try:
            frame_img = Image.open(frame_path).convert("RGB")
        except Exception:
            frame_img = Image.fromarray(self.frame_image.astype(np.uint8))  # type: ignore
        # Keep both PIL and numpy versions
        frame_np = np.array(frame_img)
        self.edit_original = frame_img
        self.edit_original_np = frame_np
        # Create mask image with same size (L mode)
        self.mask_image = Image.new("L", frame_img.size, 0)
        # Build UI
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Edit Frame", font=("Arial", 16, "bold")).pack(pady=5)
        canvas_width, canvas_height = 800, 400
        canvas = tk.Canvas(frame, width=canvas_width, height=canvas_height, bg="black")
        canvas.pack(fill="both", expand=True)
        # Resize frame image to fit canvas while preserving aspect ratio
        def get_display_image(img: Image.Image) -> ImageTk.PhotoImage:
            img_ratio = img.width / img.height
            canvas_ratio = canvas_width / canvas_height
            if img_ratio > canvas_ratio:
                new_w = canvas_width
                new_h = int(canvas_width / img_ratio)
            else:
                new_h = canvas_height
                new_w = int(canvas_height * img_ratio)
            resized = img.resize((new_w, new_h), Image.BILINEAR)
            photo = ImageTk.PhotoImage(resized)
            return photo
        # Initial display
        bg_photo = get_display_image(frame_img)
        canvas_img = canvas.create_image(canvas_width // 2, canvas_height // 2, image=bg_photo)
        self._image_refs.append(bg_photo)
        # Mask overlay (red)
        overlay_photo = ImageTk.PhotoImage(Image.new("RGBA", frame_img.size, (0, 0, 0, 0)))
        canvas_mask = canvas.create_image(canvas_width // 2, canvas_height // 2, image=overlay_photo)
        self._image_refs.append(overlay_photo)
        # Variables for drawing
        drawing = {"active": False, "last_x": 0, "last_y": 0}
        mask_draw = ImageDraw.Draw(self.mask_image)
        # Convert canvas coordinates to image coordinates
        def canvas_to_image(x: float, y: float) -> tuple[int, int]:
            # Determine scale and offset from get_display_image logic
            img_ratio = frame_img.width / frame_img.height
            canvas_ratio = canvas_width / canvas_height
            if img_ratio > canvas_ratio:
                new_w = canvas_width
                new_h = int(canvas_width / img_ratio)
            else:
                new_h = canvas_height
                new_w = int(canvas_height * img_ratio)
            offset_x = (canvas_width - new_w) / 2
            offset_y = (canvas_height - new_h) / 2
            # Only allow drawing within image area
            if x < offset_x or x > offset_x + new_w or y < offset_y or y > offset_y + new_h:
                return -1, -1
            rel_x = (x - offset_x) / new_w
            rel_y = (y - offset_y) / new_h
            img_x = int(rel_x * frame_img.width)
            img_y = int(rel_y * frame_img.height)
            return img_x, img_y
        # Drawing callbacks
        def on_press(event: tk.Event) -> None:
            drawing["active"] = True
            drawing["last_x"] = event.x
            drawing["last_y"] = event.y
            # Draw a small dot
            img_x, img_y = canvas_to_image(event.x, event.y)
            if img_x >= 0:
                mask_draw.ellipse((img_x - 3, img_y - 3, img_x + 3, img_y + 3), fill=255)
                update_overlay()
        def on_drag(event: tk.Event) -> None:
            if not drawing.get("active"):
                return
            last_x, last_y = drawing["last_x"], drawing["last_y"]
            img_x1, img_y1 = canvas_to_image(last_x, last_y)
            img_x2, img_y2 = canvas_to_image(event.x, event.y)
            drawing["last_x"], drawing["last_y"] = event.x, event.y
            if img_x1 >= 0 and img_x2 >= 0:
                mask_draw.line((img_x1, img_y1, img_x2, img_y2), fill=255, width=8)
                update_overlay()
        def on_release(event: tk.Event) -> None:
            drawing["active"] = False
        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)
        # Prompt entry for edit
        prompt_var = tk.StringVar()
        prompt_frame = ttk.Frame(frame)
        ttk.Label(prompt_frame, text="Edit Prompt:").pack(side="left")
        prompt_entry = ttk.Entry(prompt_frame, textvariable=prompt_var)
        prompt_entry.pack(side="left", fill="x", expand=True)
        prompt_frame.pack(fill="x", pady=5)
        # Buttons for apply and reset
        button_frame = ttk.Frame(frame)
        button_frame.pack(pady=5)
        def reset_mask() -> None:
            self.mask_image = Image.new("L", frame_img.size, 0)
            mask_draw_im = ImageDraw.Draw(self.mask_image)
            # replace mask_draw closure with new draw object
            nonlocal mask_draw
            mask_draw = mask_draw_im
            update_overlay()
        def update_overlay() -> None:
            # Create tinted overlay from mask
            # Red where mask==255, transparent elsewhere
            mask_np = np.array(self.mask_image)
            overlay_rgba = np.zeros((mask_np.shape[0], mask_np.shape[1], 4), dtype=np.uint8)
            overlay_rgba[..., 0] = 255  # red channel
            overlay_rgba[..., 3] = mask_np  # alpha channel
            pil_overlay = Image.fromarray(overlay_rgba, mode="RGBA")
            disp_overlay = get_display_image(pil_overlay)
            canvas.itemconfigure(canvas_mask, image=disp_overlay)
            self._image_refs.append(disp_overlay)
        def apply_edit() -> None:
            prompt_text = prompt_var.get().strip()
            if not prompt_text:
                messagebox.showerror("Error", "Please enter a prompt for the edit.")
                return
            # Save original and mask to temporary files
            tmp_dir = tempfile.mkdtemp()
            orig_path = os.path.join(tmp_dir, "orig.png")
            mask_path = os.path.join(tmp_dir, "mask.png")
            self.edit_original.save(orig_path)
            self.mask_image.save(mask_path)
            out_path = os.path.join(tmp_dir, "edited.png")
            # Indicate progress
            msg = tk.Toplevel(self)
            msg.title("Editing")
            ttk.Label(msg, text="Applying edit, please wait...").pack(padx=20, pady=20)
            def _run_edit() -> None:
                try:
                    result_path = image_module.inpaint_image(
                        image_path=orig_path,
                        mask_path=mask_path,
                        prompt=prompt_text,
                        output_path=out_path,
                        model_dir=os.path.join(config.MODELS_DIR, "stable-diffusion"),
                        demo=config.DEMO_MODE,
                    )
                    # Register edit in metadata
                    if self.current_project is not None and self.current_frame is not None:
                        record = project_manager.add_edit(
                            self.current_project,
                            frame_id=self.current_frame.frame_id,
                            prompt=prompt_text,
                            mask_path=mask_path,
                            result_path=result_path,
                        )
                    # Reload edited image into canvas
                    edited_img = Image.open(result_path).convert("RGB")
                    self.edit_original = edited_img
                    self.edit_original_np = np.array(edited_img)
                    # Reset mask
                    reset_mask()
                    # Update background image
                    disp_img = get_display_image(edited_img)
                    canvas.itemconfigure(canvas_img, image=disp_img)
                    self._image_refs.append(disp_img)
                    # Show success message
                    self.after(0, lambda: messagebox.showinfo("Edit Applied", "The edit has been saved."))
                except Exception as e:
                    self.after(0, lambda: messagebox.showerror("Error", f"Failed to apply edit: {e}"))
                finally:
                    self.after(0, msg.destroy)
            threading.Thread(target=_run_edit, daemon=True).start()
        ttk.Button(button_frame, text="Apply Edit", command=apply_edit).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Reset Mask", command=reset_mask).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Back", command=lambda: self._open_360_viewer()).pack(side="left", padx=5)

    # ------------------------------------------------------------------
    # Frames view
    # ------------------------------------------------------------------
    def _show_frames_view(self) -> None:
        if self.current_project is None:
            messagebox.showerror("Error", "No project loaded.")
            return
        self._clear_window()
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        ttk.Label(frame, text="Frames & Versions", font=("Arial", 16, "bold")).pack(pady=5)
        # List frames in a tree view with nested edits
        tree = ttk.Treeview(frame)
        tree.pack(fill="both", expand=True)
        tree.heading("#0", text="Frame / Edit")
        for fid, fr in self.current_project.frames.items():
            fnode = tree.insert("", "end", iid=fid, text=f"Frame {fid[:8]} (yaw={fr.yaw}, pitch={fr.pitch})")
            # Add edits under this frame
            for ed_id in fr.edits:
                ed = self.current_project.edits.get(ed_id)
                if ed:
                    tree.insert(fnode, "end", iid=ed.edit_id, text=f"Edit {ed.edit_id[:8]}: {ed.prompt}")
        # Event to display image on selection
        image_label = ttk.Label(frame)
        image_label.pack(pady=5)
        def on_select(event: tk.Event) -> None:
            item_id = tree.focus()
            # Determine if it's a frame or edit
            if item_id in self.current_project.frames:
                fr = self.current_project.frames[item_id]
                img_path = os.path.join(project_manager._project_dir(self.current_project.project_id), fr.image_path)
            else:
                ed = self.current_project.edits.get(item_id)
                if ed:
                    img_path = os.path.join(project_manager._project_dir(self.current_project.project_id), ed.result_path)
                else:
                    return
            try:
                img = Image.open(img_path).convert("RGB")
                disp = ImageTk.PhotoImage(img.resize((400, 200), Image.BILINEAR))
                image_label.configure(image=disp)
                self._image_refs.append(disp)
            except Exception:
                pass
        tree.bind("<<TreeviewSelect>>", on_select)
        ttk.Button(frame, text="Back", command=lambda: self._open_project_view(self.current_project)).pack(pady=5)

    # ------------------------------------------------------------------
    # Chat window
    # ------------------------------------------------------------------
    def _show_chat_window(self) -> None:
        # Open chat in a new Toplevel window
        chat_win = tk.Toplevel(self)
        chat_win.title("Design Chat Assistant")
        chat_win.geometry("500x500")
        chat_win.grab_set()
        # Chat display
        text_area = tk.Text(chat_win, state="disabled", wrap="word")
        text_area.pack(fill="both", expand=True, padx=10, pady=10)
        # Entry for user input
        entry_var = tk.StringVar()
        entry = ttk.Entry(chat_win, textvariable=entry_var)
        entry.pack(fill="x", padx=10, pady=5)
        def append_message(role: str, content: str) -> None:
            text_area.configure(state="normal")
            text_area.insert("end", f"{role}: {content}\n")
            text_area.configure(state="disabled")
            text_area.see("end")
        def send_message(event: Optional[tk.Event] = None) -> None:
            user_msg = entry_var.get().strip()
            if not user_msg:
                return
            append_message("You", user_msg)
            entry_var.set("")
            # Call chat module in background
            def _chat() -> None:
                try:
                    response = chat_module.get_chat_response(
                        prompt=user_msg,
                        history=self.history,
                        model_dir=os.path.join(config.MODELS_DIR, "tinyllama"),
                        demo=config.DEMO_MODE,
                    )
                    # Update history
                    self.history.append({"role": "user", "content": user_msg})
                    self.history.append({"role": "assistant", "content": response})
                    self.after(0, lambda: append_message("Assistant", response))
                except Exception as e:
                    self.after(0, lambda: append_message("Assistant", f"Error: {e}"))
            threading.Thread(target=_chat, daemon=True).start()
        entry.bind("<Return>", send_message)
        ttk.Button(chat_win, text="Send", command=send_message).pack(pady=5)


def main() -> None:
    app = DesignApp()
    app.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
