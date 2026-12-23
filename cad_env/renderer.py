"""Fast headless CPU 4-view CAD renderer with diffuse shading and crease outlines."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh


def _normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center mesh at origin and scale max diagonal/extent to fit [-1, 1]."""
    m = mesh.copy()
    center = m.bounds.mean(axis=0)
    m.apply_translation(-center)
    scale = float(np.max(m.extents))
    if scale > 1e-9:
        m.apply_scale(1.55 / scale)
    return m


def _rotation_matrix(view: str) -> np.ndarray:
    """Return 3x3 world->camera rotation where camera looks down -Z, X right, Y up."""
    if view == "front":  # XZ plane (X right, Z up, looking along +Y)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ]
        )
    if view == "top":  # XY plane (X right, Y up, looking down -Z)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    if view == "right":  # YZ plane (Y right, Z up, looking from +X)
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ]
        )
    # Classic CAD isometric view (azimuth=45 deg, elevation=35.264 deg, Z-up)
    az = np.deg2rad(-45.0)
    el = np.deg2rad(35.26438968)
    # World Z-up -> first rotate around Z by az, then tilt so Z is up on screen
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    right = np.array([-sa, ca, 0.0])
    forward = np.array([-ca * ce, -sa * ce, -se])  # view direction
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    # Camera coords: x = right, y = up, z = -forward (depth toward viewer)
    return np.vstack([right, up, -forward])


def _extract_feature_edges(mesh: trimesh.Trimesh, angle_deg: float = 22.0) -> np.ndarray:
    """Return sharp crease / boundary edges of shape (E, 2) vertex indices."""
    edges = []
    if hasattr(mesh, "face_adjacency") and len(mesh.face_adjacency) > 0:
        sharp = mesh.face_adjacency_angles > np.deg2rad(angle_deg)
        if np.any(sharp):
            edges.append(mesh.face_adjacency_edges[sharp])
    # Also include boundary edges if mesh is open
    unique_edges = mesh.edges_sorted
    _, idx, counts = np.unique(unique_edges, axis=0, return_index=True, return_counts=True)
    boundary = unique_edges[idx[counts == 1]]
    if len(boundary) > 0:
        edges.append(boundary)
    if not edges:
        return np.zeros((0, 2), dtype=np.int64)
    return np.vstack(edges)


def render_single_view(
    mesh: trimesh.Trimesh,
    view: str = "iso",
    size: int = 320,
    base_color: tuple[int, int, int] = (92, 152, 225),
    bg_color: tuple[int, int, int] = (246, 248, 252),
    label: Optional[str] = None,
) -> Image.Image:
    """Render a clean shaded + sharp-edged orthographic CAD view using 2x supersampling."""
    ss = 2
    canvas_px = size * ss
    img = Image.new("RGB", (canvas_px, canvas_px), bg_color)
    draw = ImageDraw.Draw(img)

    norm_mesh = _normalize_mesh(mesh)
    rot = _rotation_matrix(view)

    verts_cam = norm_mesh.vertices @ rot.T  # (V, 3)
    normals_cam = norm_mesh.face_normals @ rot.T  # (F, 3)

    # Map [-1.15, 1.15] -> [padding, canvas_px - padding]
    half_span = 1.22
    sx = ((verts_cam[:, 0] + half_span) / (2 * half_span)) * canvas_px
    sy = ((half_span - verts_cam[:, 1]) / (2 * half_span)) * canvas_px
    sz = verts_cam[:, 2]

    faces = norm_mesh.faces
    # Back-face culling (keep faces pointing somewhat toward camera +Z, plus fallback two-sided)
    front_mask = normals_cam[:, 2] >= -0.05
    visible_faces = np.where(front_mask)[0]
    if len(visible_faces) == 0:
        visible_faces = np.arange(len(faces))

    # Painter's algorithm sort back-to-front by average Z
    face_z = sz[faces[visible_faces]].mean(axis=1)
    order = visible_faces[np.argsort(face_z)]

    # Two-light studio setup in camera space
    key_light = np.array([-0.45, 0.65, 0.61])
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.55, -0.25, 0.80])
    fill_light /= np.linalg.norm(fill_light)

    n_ord = normals_cam[order]
    kd = np.clip(n_ord @ key_light, 0.0, 1.0)
    kf = np.clip(n_ord @ fill_light, 0.0, 1.0)
    spec = np.power(np.clip(n_ord[:, 2], 0.0, 1.0), 18.0) * 0.16

    intensity = 0.28 + 0.56 * kd + 0.18 * kf
    base = np.array(base_color, dtype=np.float64)[None, :]
    rgb = np.clip(base * intensity[:, None] + 255.0 * spec[:, None], 0, 255).astype(np.uint8)

    pts_2d = np.stack([sx, sy], axis=1)
    for idx_i, f_idx in enumerate(order):
        tri = faces[f_idx]
        poly = [
            (float(pts_2d[tri[0], 0]), float(pts_2d[tri[0], 1])),
            (float(pts_2d[tri[1], 0]), float(pts_2d[tri[1], 1])),
            (float(pts_2d[tri[2], 0]), float(pts_2d[tri[2], 1])),
        ]
        c = (int(rgb[idx_i, 0]), int(rgb[idx_i, 1]), int(rgb[idx_i, 2]))
        # Fill with matching outline to eliminate subpixel seams between adjacent triangles
        draw.polygon(poly, fill=c, outline=c)

    # Overlay crisp B-Rep style feature/crease edges on visible front-facing regions
    feat_edges = _extract_feature_edges(norm_mesh, angle_deg=22.0)
    if len(feat_edges) > 0:
        # Filter to edges whose midpoint isn't deeply occluded (approx depth check via front-most Z)
        edge_z = 0.5 * (sz[feat_edges[:, 0]] + sz[feat_edges[:, 1]])
        # Draw edges sorted back-to-front slightly darkened for clean CAD silhouette/creases
        for e_idx in np.argsort(edge_z):
            u, v = feat_edges[e_idx]
            # Check if at least one adjacent face is front-facing by checking local vertex normal z
            if norm_mesh.vertex_normals is not None and len(norm_mesh.vertex_normals) == len(verts_cam):
                vn_z = 0.5 * (
                    (norm_mesh.vertex_normals[u] @ rot[2]) + (norm_mesh.vertex_normals[v] @ rot[2])
                )
                if vn_z < -0.22:
                    continue
            draw.line(
                [(float(pts_2d[u, 0]), float(pts_2d[u, 1])), (float(pts_2d[v, 0]), float(pts_2d[v, 1]))],
                fill=(28, 36, 48),
                width=max(2, ss),
            )

    out = img.resize((size, size), Image.Resampling.LANCZOS)
    if label:
        d_out = ImageDraw.Draw(out)
        d_out.rounded_rectangle([(8, 8), (8 + 8 * len(label) + 12, 28)], radius=4, fill=(30, 41, 59))
        d_out.text((14, 12), label, fill=(241, 245, 249))
    return out


def render_four_view_sheet(
    mesh: trimesh.Trimesh,
    panel_size: int = 256,
    base_color: tuple[int, int, int] = (92, 152, 225),
) -> Image.Image:
    """Render a 2x2 CAD observation grid (Isometric, Front, Top, Right) fed back to the VLM each RL turn."""
    iso = render_single_view(mesh, "iso", size=panel_size, base_color=base_color, label="ISOMETRIC")
    front = render_single_view(mesh, "front", size=panel_size, base_color=base_color, label="FRONT (XZ)")
    top = render_single_view(mesh, "top", size=panel_size, base_color=base_color, label="TOP (XY)")
    right = render_single_view(mesh, "right", size=panel_size, base_color=base_color, label="RIGHT (YZ)")

    gap = 4
    total = panel_size * 2 + gap
    sheet = Image.new("RGB", (total, total), (203, 213, 225))
    sheet.paste(iso, (0, 0))
    sheet.paste(front, (panel_size + gap, 0))
    sheet.paste(top, (0, panel_size + gap))
    sheet.paste(right, (panel_size + gap, panel_size + gap))
    return sheet
