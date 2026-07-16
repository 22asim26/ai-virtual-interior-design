"""Utility functions for image manipulation and 360 projection."""

from __future__ import annotations

import cv2  # type: ignore
import numpy as np


def equirectangular_to_perspective(
    img: np.ndarray,
    yaw: float,
    pitch: float,
    fov: float,
    width: int,
    height: int,
    interpolation: int = cv2.INTER_LINEAR,
    mirror_x: bool = False,
) -> np.ndarray:
    """Extract a perspective view from an equirectangular panorama.

    The projection math matches the coordinate system used by
    Photo Sphere Viewer so the captured frame aligns with the visible
    360 workspace in the desktop UI.
    """
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    fov_y_rad = np.radians(fov)
    fov_x_rad = 2 * np.arctan((width / height) * np.tan(fov_y_rad / 2))

    xs = np.linspace(0, width - 1, width)
    ys = np.linspace(0, height - 1, height)
    jj, ii = np.meshgrid(xs, ys)
    ndc_x = (jj / (width - 1) - 0.5) * 2
    ndc_y = (ii / (height - 1) - 0.5) * 2

    x = np.tan(fov_x_rad / 2) * ndc_x
    y = -np.tan(fov_y_rad / 2) * ndc_y
    z = np.ones_like(x)
    dirs = np.stack([x, y, z], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_pitch, sin_pitch = np.cos(pitch_rad), np.sin(pitch_rad)

    r_yaw = np.array(
        [
            [cos_yaw, 0, -sin_yaw],
            [0, 1, 0],
            [sin_yaw, 0, cos_yaw],
        ],
        dtype=np.float64,
    )
    r_pitch = np.array(
        [
            [1, 0, 0],
            [0, cos_pitch, sin_pitch],
            [0, -sin_pitch, cos_pitch],
        ],
        dtype=np.float64,
    )

    dirs_rot = dirs @ (r_yaw @ r_pitch).T

    if mirror_x:
        yaw_map = np.mod(np.arctan2(-dirs_rot[..., 0], dirs_rot[..., 2]), 2 * np.pi)
    else:
        yaw_map = np.mod(np.arctan2(dirs_rot[..., 0], dirs_rot[..., 2]), 2 * np.pi)
    pitch_map = np.arcsin(np.clip(dirs_rot[..., 1], -1.0, 1.0))

    # Panorama x=0 corresponds to yaw=pi in the viewer coordinate system.
    u = np.mod(yaw_map + np.pi, 2 * np.pi) / (2 * np.pi)
    v = 0.5 - (pitch_map / np.pi)

    h, w = img.shape[:2]
    src_x = u * (w - 1)
    src_y = np.clip(v * (h - 1), 0, h - 1)

    return cv2.remap(
        img,
        src_x.astype(np.float32),
        src_y.astype(np.float32),
        interpolation=interpolation,
        borderMode=cv2.BORDER_WRAP,
    )


def perspective_mask_to_equirectangular(
    mask: np.ndarray,
    yaw: float,
    pitch: float,
    fov: float,
    panorama_width: int,
    panorama_height: int,
    mirror_x: bool = False,
) -> np.ndarray:
    """Project a frame-space mask back into equirectangular panorama space."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    height, width = mask.shape[:2]
    mask_bin = mask > 127
    pano_mask = np.zeros((panorama_height, panorama_width), dtype=np.uint8)
    if not np.any(mask_bin):
        return pano_mask

    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    fov_y_rad = np.radians(fov)
    fov_x_rad = 2 * np.arctan((width / height) * np.tan(fov_y_rad / 2))

    ys, xs = np.where(mask_bin)
    ndc_x = (xs / max(width - 1, 1) - 0.5) * 2
    ndc_y = (ys / max(height - 1, 1) - 0.5) * 2

    x = np.tan(fov_x_rad / 2) * ndc_x
    y = -np.tan(fov_y_rad / 2) * ndc_y
    z = np.ones_like(x)
    dirs = np.stack([x, y, z], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_pitch, sin_pitch = np.cos(pitch_rad), np.sin(pitch_rad)

    r_yaw = np.array(
        [
            [cos_yaw, 0, -sin_yaw],
            [0, 1, 0],
            [sin_yaw, 0, cos_yaw],
        ],
        dtype=np.float64,
    )
    r_pitch = np.array(
        [
            [1, 0, 0],
            [0, cos_pitch, sin_pitch],
            [0, -sin_pitch, cos_pitch],
        ],
        dtype=np.float64,
    )

    dirs_rot = dirs @ (r_yaw @ r_pitch).T
    if mirror_x:
        yaw_map = np.mod(np.arctan2(-dirs_rot[:, 0], dirs_rot[:, 2]), 2 * np.pi)
    else:
        yaw_map = np.mod(np.arctan2(dirs_rot[:, 0], dirs_rot[:, 2]), 2 * np.pi)
    pitch_map = np.arcsin(np.clip(dirs_rot[:, 1], -1.0, 1.0))
    u = np.mod(yaw_map + np.pi, 2 * np.pi) / (2 * np.pi)
    v = 0.5 - (pitch_map / np.pi)

    pano_x = np.mod(np.round(u * (panorama_width - 1)).astype(np.int32), panorama_width)
    pano_y = np.clip(np.round(v * (panorama_height - 1)).astype(np.int32), 0, panorama_height - 1)
    pano_mask[pano_y, pano_x] = 255

    kernel_size = max(3, int(round(max(panorama_width / max(width, 1), panorama_height / max(height, 1)))))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(pano_mask, kernel, iterations=1)


def frame_point_to_equirectangular(
    x: float,
    y: float,
    width: int,
    height: int,
    yaw: float,
    pitch: float,
    fov: float,
    panorama_width: int,
    panorama_height: int,
    mirror_x: bool = False,
) -> tuple[int, int]:
    """Map a point in perspective frame pixels back to panorama pixels."""
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(pitch)
    fov_y_rad = np.radians(fov)
    fov_x_rad = 2 * np.arctan((width / height) * np.tan(fov_y_rad / 2))

    ndc_x = (x / max(width - 1, 1) - 0.5) * 2
    ndc_y = (y / max(height - 1, 1) - 0.5) * 2

    cam_x = np.tan(fov_x_rad / 2) * ndc_x
    cam_y = -np.tan(fov_y_rad / 2) * ndc_y
    cam_z = np.ones_like(cam_x)
    dirs = np.stack([cam_x, cam_y, cam_z], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_pitch, sin_pitch = np.cos(pitch_rad), np.sin(pitch_rad)

    r_yaw = np.array(
        [
            [cos_yaw, 0, -sin_yaw],
            [0, 1, 0],
            [sin_yaw, 0, cos_yaw],
        ],
        dtype=np.float64,
    )
    r_pitch = np.array(
        [
            [1, 0, 0],
            [0, cos_pitch, sin_pitch],
            [0, -sin_pitch, cos_pitch],
        ],
        dtype=np.float64,
    )

    dirs_rot = dirs @ (r_yaw @ r_pitch).T
    if mirror_x:
        yaw_map = np.mod(np.arctan2(-dirs_rot[..., 0], dirs_rot[..., 2]), 2 * np.pi)
    else:
        yaw_map = np.mod(np.arctan2(dirs_rot[..., 0], dirs_rot[..., 2]), 2 * np.pi)
    pitch_map = np.arcsin(np.clip(dirs_rot[..., 1], -1.0, 1.0))
    u = np.mod(yaw_map + np.pi, 2 * np.pi) / (2 * np.pi)
    v = 0.5 - (pitch_map / np.pi)

    pano_x = int(np.mod(np.round(u * (panorama_width - 1)).astype(np.int32), panorama_width).item())
    pano_y = int(np.clip(np.round(v * (panorama_height - 1)).astype(np.int32), 0, panorama_height - 1).item())
    return pano_x, pano_y
