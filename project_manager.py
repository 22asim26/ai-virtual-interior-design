"""Project management utilities for the AI Interior & Exterior Designer.

This module encapsulates all file I/O related to projects.  Each design
project is stored in its own directory under ``config.PROJECT_DATA_DIR``.
Metadata about the project, individual frames and their edits are stored
in JSON files.  Image files are stored in standard formats (PNG or JPEG)
for easy viewing and interchange.

By centralizing project management in this module, the rest of the
application can remain focused on user interaction and AI tasks rather than
filesystem bookkeeping.  Project IDs are generated from UUID4 strings to
ensure uniqueness.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional

import config


def _ensure_project_root() -> None:
    """Ensure the base project directory exists."""
    os.makedirs(config.PROJECT_DATA_DIR, exist_ok=True)


def _timestamp() -> str:
    """Return the current timestamp in ISO format.

    Using a consistent timestamp format makes it easier to sort and
    compare projects chronologically.
    """
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class FrameRecord:
    """Represents a single extracted frame from a 360 image.

    Attributes:
        frame_id: A unique identifier for this frame.
        yaw: Horizontal rotation angle in degrees used to capture the frame.
        pitch: Vertical rotation angle in degrees used to capture the frame.
        fov: Field of view in degrees used to capture the frame.
        image_path: Relative path to the saved frame image.
        edits: A list of edit identifiers associated with this frame.
    """

    frame_id: str
    yaw: float
    pitch: float
    fov: float
    image_path: str
    edits: List[str]


@dataclass
class EditRecord:
    """Represents a single edit performed on a frame.

    Attributes:
        edit_id: A unique identifier for this edit.
        frame_id: The identifier of the frame this edit belongs to.
        prompt: The text prompt used for this edit.
        mask_path: Relative path to the binary mask image defining the
            area to be inpainted.
        result_path: Relative path to the resulting image after editing.
        timestamp: ISO formatted string marking when this edit was created.
    """

    edit_id: str
    frame_id: str
    prompt: str
    mask_path: str
    result_path: str
    timestamp: str


@dataclass
class ProjectMetadata:
    """Metadata for a design project.

    Attributes:
        project_id: A unique identifier for the project.
        title: Human friendly project name.
        design_type: Either "interior" or "exterior".
        source_type: Either "ai" or "user" indicating how the base 360 image
            was created.
        creation_date: ISO formatted creation timestamp.
        last_modified: ISO formatted timestamp of last modification.
        frames: A mapping from frame_id to ``FrameRecord`` for the project.
        edits: A mapping from edit_id to ``EditRecord`` for the project.
    """

    project_id: str
    title: str
    design_type: str
    source_type: str
    creation_date: str
    last_modified: str
    frames: Dict[str, FrameRecord]
    edits: Dict[str, EditRecord]

    def to_json(self) -> Dict:
        return {
            "project_id": self.project_id,
            "title": self.title,
            "design_type": self.design_type,
            "source_type": self.source_type,
            "creation_date": self.creation_date,
            "last_modified": self.last_modified,
            "frames": {fid: asdict(fr) for fid, fr in self.frames.items()},
            "edits": {eid: asdict(ed) for eid, ed in self.edits.items()},
        }

    @classmethod
    def from_json(cls, data: Dict) -> "ProjectMetadata":
        frames = {
            fid: FrameRecord(**fr_data) for fid, fr_data in data.get("frames", {}).items()
        }
        edits = {
            eid: EditRecord(**ed_data) for eid, ed_data in data.get("edits", {}).items()
        }
        return cls(
            project_id=data["project_id"],
            title=data["title"],
            design_type=data["design_type"],
            source_type=data["source_type"],
            creation_date=data["creation_date"],
            last_modified=data["last_modified"],
            frames=frames,
            edits=edits,
        )


def _project_dir(project_id: str) -> str:
    """Return the absolute path of a project directory given its ID."""
    return os.path.join(config.PROJECT_DATA_DIR, project_id)


def _frames_dir(project_id: str) -> str:
    return os.path.join(_project_dir(project_id), "frames")


def _edits_dir(project_id: str) -> str:
    return os.path.join(_project_dir(project_id), "edits")


def _metadata_path(project_id: str) -> str:
    return os.path.join(_project_dir(project_id), "metadata.json")


def create_project(title: str, design_type: str, source_type: str) -> ProjectMetadata:
    """Create a new project directory and return its metadata.

    Args:
        title: Human friendly title of the project.
        design_type: 'interior' or 'exterior'.
        source_type: 'ai' or 'user' depending on how the base 360 image is obtained.

    Returns:
        A ProjectMetadata instance for the new project.
    """
    _ensure_project_root()
    project_id = uuid.uuid4().hex
    project_path = _project_dir(project_id)
    os.makedirs(project_path, exist_ok=True)
    os.makedirs(_frames_dir(project_id), exist_ok=True)
    os.makedirs(_edits_dir(project_id), exist_ok=True)
    now = _timestamp()
    meta = ProjectMetadata(
        project_id=project_id,
        title=title,
        design_type=design_type,
        source_type=source_type,
        creation_date=now,
        last_modified=now,
        frames={},
        edits={},
    )
    # Write metadata file
    with open(_metadata_path(project_id), "w", encoding="utf-8") as f:
        json.dump(meta.to_json(), f, indent=2)
    return meta


def save_project_metadata(meta: ProjectMetadata) -> None:
    """Persist changes to a project's metadata file."""
    meta.last_modified = _timestamp()
    with open(_metadata_path(meta.project_id), "w", encoding="utf-8") as f:
        json.dump(meta.to_json(), f, indent=2)


def list_projects() -> List[ProjectMetadata]:
    """Return a list of all projects by reading their metadata files."""
    _ensure_project_root()
    projects = []
    for project_id in os.listdir(config.PROJECT_DATA_DIR):
        meta_path = _metadata_path(project_id)
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                projects.append(ProjectMetadata.from_json(data))
            except Exception:
                # Skip corrupted metadata files
                continue
    return projects


def load_project(project_id: str) -> Optional[ProjectMetadata]:
    """Load a project's metadata from disk.  Returns None if not found."""
    meta_path = _metadata_path(project_id)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ProjectMetadata.from_json(data)
    except Exception:
        return None


def save_base_360(project_id: str, image_path: str) -> str:
    """Copy a base 360 image into the project directory.

    Args:
        project_id: The ID of the project.
        image_path: Path to the source 360 image provided by the user or
            generated by the AI module.

    Returns:
        The relative path of the stored base image within the project.
    """
    dest_name = "base_360" + os.path.splitext(image_path)[1]
    dest_path = os.path.join(_project_dir(project_id), dest_name)
    shutil.copy2(image_path, dest_path)
    return dest_name


def add_frame(
    meta: ProjectMetadata,
    image_path: str,
    yaw: float,
    pitch: float,
    fov: float,
) -> FrameRecord:
    """Register a new frame in the metadata and move/copy the image file.

    Args:
        meta: ProjectMetadata instance for the current project.
        image_path: Absolute path to the frame image to be stored.
        yaw: Horizontal angle used when capturing this frame.
        pitch: Vertical angle used when capturing this frame.
        fov: Field of view used when capturing this frame.

    Returns:
        The created FrameRecord.
    """
    frame_id = uuid.uuid4().hex
    frame_filename = frame_id + os.path.splitext(image_path)[1]
    dest_path = os.path.join(_frames_dir(meta.project_id), frame_filename)
    shutil.copy2(image_path, dest_path)
    record = FrameRecord(
        frame_id=frame_id,
        yaw=yaw,
        pitch=pitch,
        fov=fov,
        image_path=os.path.join("frames", frame_filename),
        edits=[],
    )
    meta.frames[frame_id] = record
    save_project_metadata(meta)
    return record


def add_edit(
    meta: ProjectMetadata,
    frame_id: str,
    prompt: str,
    mask_path: str,
    result_path: str,
) -> EditRecord:
    """Register a new edit in the metadata and move/copy files.

    Args:
        meta: ProjectMetadata instance for the current project.
        frame_id: The frame being edited.
        prompt: Prompt used for the edit.
        mask_path: Absolute path to the mask file used in inpainting.
        result_path: Absolute path to the resulting edited image.

    Returns:
        The created EditRecord.
    """
    edit_id = uuid.uuid4().hex
    # Copy mask and result images into edits directory
    mask_filename = edit_id + "_mask" + os.path.splitext(mask_path)[1]
    result_filename = edit_id + "_result" + os.path.splitext(result_path)[1]
    dest_mask = os.path.join(_edits_dir(meta.project_id), mask_filename)
    dest_result = os.path.join(_edits_dir(meta.project_id), result_filename)
    shutil.copy2(mask_path, dest_mask)
    shutil.copy2(result_path, dest_result)
    record = EditRecord(
        edit_id=edit_id,
        frame_id=frame_id,
        prompt=prompt,
        mask_path=os.path.join("edits", mask_filename),
        result_path=os.path.join("edits", result_filename),
        timestamp=_timestamp(),
    )
    meta.edits[edit_id] = record
    # Update frame record
    if frame_id in meta.frames:
        meta.frames[frame_id].edits.append(edit_id)
    save_project_metadata(meta)
    return record


def remove_project(project_id: str) -> None:
    """Delete a project directory and all its contents."""
    proj_dir = _project_dir(project_id)
    if os.path.isdir(proj_dir):
        shutil.rmtree(proj_dir)
