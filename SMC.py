"""
Stormworks Model Converter v2
=============================
Converts 3D models (.obj .stl .glb .gltf .ply .off .fbx) into Stormworks vehicle XML
using voxelization plus automatic wedge / pyramid smoothing and sub-mesh toggling.

Requires: PyQt6, pyvista, pyvistaqt, trimesh, numpy, scipy
FBX (optional, any one of): `pip install assimp-py` (recommended), `pip install fbxloader`,
the `assimp` command-line tool, `pip install pyassimp` (needs the assimp shared library),
or Blender on PATH.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
import pyvista as pv
import trimesh
from pyvistaqt import QtInteractor
from PyQt6.QtCore import QSettings, Qt, QThread, QTimer
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import binary_dilation, binary_erosion, convolve, generate_binary_structure
from scipy.ndimage import label as nd_label
from scipy.spatial import ConvexHull, cKDTree
from PyQt6.QtGui import QAction, QIcon, QKeySequence


# =============================================================================
# Constants
# =============================================================================

APP_NAME = "Stormworks Model Converter"
BLOCK_METERS = 0.25
PART_WARN = 30_000              # stats turn yellow
PART_HEAVY = 60_000             # stats turn red
PART_EXPORT_CONFIRM = 200_000   # ask before exporting more parts than this
MAX_GRID_CELLS = 40_000_000     # hard cap on the dense voxel grid (memory guard)
DEFAULT_PART_BUDGET = 150_000   # auto-reduce resolution above this many blocks (0 = unlimited)
DECIMATE_ABOVE = 1_500_000      # try to simplify meshes with more faces than this on load
IDENTITY9 = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
SUPPORTED = (".obj", ".stl", ".glb", ".gltf", ".ply", ".off", ".fbx")
PAD = 2  # empty border added around occupancy grids so neighbour lookups never leave them
DEFAULT_COLOR = np.array([207, 216, 220], dtype=np.uint8)

def resource_path(rel_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)



# --- Geometry templates for the vectorized 3D preview ---

CUBE_VERTS = np.array(
    [
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ],
    dtype=np.float32,
)

# Face order: -Z, +Z, -Y, +Y, -X, +X  (CUBE_FACE_DIRS matches this order)
CUBE_FACES = np.array(
    [
        [4, 0, 1, 2, 3], [4, 4, 7, 6, 5],
        [4, 0, 4, 5, 1], [4, 3, 2, 6, 7],
        [4, 0, 3, 7, 4], [4, 1, 5, 6, 2],
    ],
    dtype=np.int32,
)
CUBE_FACE_DIRS = np.array(
    [[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]], dtype=int
)

# Default 02_wedge: solid faces on -Y and -Z, slope facing +Y/+Z
WEDGE_VERTS = np.array(
    [
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
    ],
    dtype=np.float32,
)
WEDGE_FACES = np.array(
    [
        [3, 0, 1, 2], [3, 0, 2, 3],
        [3, 0, 4, 5], [3, 0, 5, 1],
        [3, 3, 2, 5], [3, 3, 5, 4],
        [3, 0, 3, 4], [3, 1, 5, 2],
    ],
    dtype=np.int32,
)

# Default 03_pyramid: 3 orthogonal flat faces on -X, -Y, -Z
PYRAMID_VERTS = np.array(
    [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5]],
    dtype=np.float32,
)
PYRAMID_FACES = np.array(
    [[3, 0, 2, 1], [3, 0, 1, 3], [3, 0, 3, 2], [3, 1, 2, 3]], dtype=np.int32
)

ORTHOGONAL_PAIRS = [
    ((0, -1, 0), (0, 0, -1)), ((0, -1, 0), (0, 0, 1)),
    ((0, 1, 0), (0, 0, -1)), ((0, 1, 0), (0, 0, 1)),
    ((0, -1, 0), (-1, 0, 0)), ((0, -1, 0), (1, 0, 0)),
    ((0, 1, 0), (-1, 0, 0)), ((0, 1, 0), (1, 0, 0)),
    ((-1, 0, 0), (0, 0, -1)), ((-1, 0, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 0, -1)), ((1, 0, 0), (0, 0, 1)),
]
ORTHOGONAL_TRIPLES = [
    ((sx, 0, 0), (0, sy, 0), (0, 0, sz))
    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
]
AXIS_DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


# =============================================================================
# Data containers
# =============================================================================

class PartSet(NamedTuple):
    """A group of oriented parts (wedges or pyramids): positions, 3x3 rotations, colors."""

    coords: np.ndarray   # (N, 3) int
    rots: np.ndarray     # (N, 3, 3) int
    colors: np.ndarray   # (N, 3) uint8

    @staticmethod
    def empty() -> "PartSet":
        return PartSet(
            np.empty((0, 3), dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.int64),
            np.empty((0, 3), dtype=np.uint8),
        )

    @staticmethod
    def merge(a: "PartSet", b: "PartSet") -> "PartSet":
        return PartSet(*(np.concatenate((x, y)) for x, y in zip(a, b)))

    @property
    def count(self) -> int:
        return len(self.coords)

    def where(self, mask: np.ndarray) -> "PartSet":
        return PartSet(self.coords[mask], self.rots[mask], self.colors[mask])


class VoxelResult(NamedTuple):
    coords: np.ndarray
    colors: np.ndarray
    eff_length: float
    clamped: bool


@dataclass(frozen=True)
class BuildParams:
    length: int
    fit_axis: int            # -1 = longest, 0 = X, 1 = Y, 2 = Z
    hollow: bool
    thickness: int
    min_island: int
    rot: tuple
    wedges: bool
    pyramids: bool
    ext_only: bool
    max_parts: int = DEFAULT_PART_BUDGET
    level: tuple = IDENTITY9   # auto-level rotation (3x3, row-major)
    tilt_x: float = 0.0        # fine tilt adjustments in degrees
    tilt_z: float = 0.0
    flat_gap: int = 0          # fill gaps up to N blocks under the base (0 = off)
    smooth_strength: int = 0   # add-only shape smoothing passes (0 = off)
    smooth_mode: int = 0       # 0 = neighborhood fill, 1 = morphological closing
    palette: int = 0           # limit paint to N colors (0 = off; post-process, not cached)
    round_edges: bool = False
    round_corners: bool = False

    def vox_key(self) -> tuple:
        """Everything that changes the raw voxels (anything else reuses the cached voxels)."""
        return (
            self.length, self.fit_axis, self.hollow, self.thickness,
            self.min_island, self.rot, self.max_parts,
            self.level, self.tilt_x, self.tilt_z, self.flat_gap,
            self.smooth_strength, self.smooth_mode,
        )


# =============================================================================
# Rotation / orientation math
# =============================================================================

def wedge_rotation_matrix(u, v) -> np.ndarray:
    col_y = -np.array(u, dtype=int)
    col_z = -np.array(v, dtype=int)
    col_x = np.cross(col_y, col_z)
    return np.column_stack((col_x, col_y, col_z))


def pyramid_rotation_matrix(u, v, w) -> np.ndarray:
    col_x = -np.array(u, dtype=int)
    col_y = -np.array(v, dtype=int)
    col_z = -np.array(w, dtype=int)
    mat = np.column_stack((col_x, col_y, col_z))
    if round(np.linalg.det(mat)) < 0:
        mat = np.column_stack((col_y, col_x, col_z))
    return mat


def _axis_rot(axis: int, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def user_rotation(rot_steps) -> np.ndarray:
    """Combined rotation for the 90-degree X/Y/Z steps (applied in X, Y, Z order)."""
    R = np.eye(3)
    for axis, steps in enumerate(rot_steps):
        if steps % 4:
            R = _axis_rot(axis, 90 * steps) @ R
    return np.rint(R)  # exact for 90-degree multiples, no float dust


def _rotation_between(a, b) -> np.ndarray:
    """Smallest rotation matrix taking direction a onto direction b."""
    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    b = np.asarray(b, dtype=float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def compute_level_matrix(vertices, rot_steps, max_tilt_deg=60.0):
    """Finds the flattest, largest underside of the model and returns the rotation that
    lays it flat on the ground (-Y). Returns (matrix_as_9_tuple, corrected_angle_deg)."""
    verts = np.asarray(vertices, dtype=float)
    if len(verts) > 300_000:  # the hull of a sample is plenty for finding the base plane
        rng = np.random.default_rng(0)
        verts = verts[rng.choice(len(verts), 300_000, replace=False)]

    pts = verts @ user_rotation(rot_steps).T
    hull = ConvexHull(pts)
    normals = hull.equations[:, :3]
    tri = pts[hull.simplices]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

    ok = -normals[:, 1] >= np.cos(np.radians(max_tilt_deg))
    if not ok.any():
        return IDENTITY9, 0.0

    cand = normals[ok]
    _, inv = np.unique(np.round(cand, 2), axis=0, return_inverse=True)
    inv = inv.ravel()
    best = int(np.argmax(np.bincount(inv, weights=areas[ok])))
    n = cand[inv == best].mean(axis=0)
    n /= np.linalg.norm(n)

    R = _rotation_between(n, [0.0, -1.0, 0.0])
    angle = float(np.degrees(np.arccos(np.clip(-n[1], -1.0, 1.0))))
    return tuple(R.reshape(-1).tolist()), angle


# =============================================================================
# Colors
# =============================================================================

def extract_vertex_colors(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    """Attempts to extract (V, 3) uint8 RGB vertex colors from a trimesh object."""
    try:
        visual = mesh.visual
        if visual.kind == "texture":
            visual = visual.to_color()
        vc = getattr(visual, "vertex_colors", None)
        if vc is not None:
            vc = np.asarray(vc)
            if vc.ndim == 2 and len(vc) == len(mesh.vertices) and vc.shape[1] >= 3:
                return vc[:, :3].astype(np.uint8)
    except Exception:
        pass
    return None


def _visual_defined(mesh) -> bool:
    """True when the mesh really carries colors or a texture (not trimesh's default grey)."""
    try:
        defined = getattr(mesh.visual, "defined", None)
        return True if defined is None else bool(defined)
    except Exception:
        return False


def sample_block_colors(mesh, voxel_grid, raw_coords) -> np.ndarray:
    """Colors each voxel from the real surface appearance.

    1) Dense surface samples carrying true texture/vertex colors, nearest sample per voxel.
    2) Fallback: nearest vertex color.
    3) Fallback: neutral default.
    """
    n = len(raw_coords)
    pts = voxel_grid.indices_to_points(raw_coords)

    if _visual_defined(mesh):
        try:
            count = int(min(1_500_000, max(150_000, 40 * n)))
            try:
                samples, _, cols = trimesh.sample.sample_surface(mesh, count, seed=0, sample_color=True)
            except TypeError:  # older trimesh without seed=
                samples, _, cols = trimesh.sample.sample_surface(mesh, count, sample_color=True)
            cols = np.asarray(cols)
            if cols.ndim == 2 and len(cols) == len(samples) and cols.shape[1] >= 3:
                _, idx = cKDTree(samples).query(pts, workers=-1)
                return cols[idx, :3].astype(np.uint8)
        except Exception:
            pass

        v_colors = extract_vertex_colors(mesh)
        if v_colors is not None:
            _, idx = cKDTree(mesh.vertices).query(pts, workers=-1)
            return v_colors[idx]

    return np.tile(DEFAULT_COLOR, (n, 1))


def quantize_colors(colors: np.ndarray, n_colors: int) -> np.ndarray:
    """Reduces paint to at most n_colors using k-means on a sample (0 = off)."""
    if n_colors <= 0 or len(colors) == 0:
        return colors
    uniq, inv = np.unique(colors, axis=0, return_inverse=True)
    inv = inv.ravel()
    if len(uniq) <= n_colors:
        return colors

    from scipy.cluster.vq import kmeans2

    rng = np.random.default_rng(0)
    take = min(len(colors), 60_000)
    sample = colors[rng.choice(len(colors), take, replace=False)].astype(float)
    try:
        try:
            centers, _ = kmeans2(sample, n_colors, minit="++", seed=0)
        except TypeError:
            centers, _ = kmeans2(sample, n_colors, minit="points")
    except Exception:
        return colors  # k-means can fail on degenerate samples; keep the original paint
    centers = centers[~np.isnan(centers).any(axis=1)]
    if len(centers) == 0:
        return colors
    _, lab = cKDTree(centers).query(uniq.astype(float))
    palette = np.clip(np.rint(centers[lab]), 0, 255).astype(np.uint8)
    return palette[inv]


# =============================================================================
# Voxelization & shape cleanup
# =============================================================================

def smooth_add_blocks(mat: np.ndarray, strength: int, mode: int) -> np.ndarray:
    """Add-only shape smoothing on the solid voxel volume (never removes a block).

    mode 0 - neighborhood fill: an empty cell becomes solid when at least 15 of its 26
             neighbors are solid. Fills notches and stepped concave corners.
    mode 1 - morphological closing: dilate then erode; bridges dents and narrow gaps.
    """
    if strength <= 0 or not mat.any():
        return mat
    if mode == 0:
        kernel = np.ones((3, 3, 3), dtype=np.uint8)
        kernel[1, 1, 1] = 0
        out = mat.copy()
        for _ in range(strength):
            counts = convolve(out.astype(np.uint8), kernel, mode="constant", cval=0)
            add = (~out) & (counts >= 15)
            if not add.any():
                break
            out |= add
        return out
    pad = strength + 1
    p = np.pad(mat, pad)
    st = generate_binary_structure(3, 1)
    p = binary_dilation(p, st, iterations=strength)
    p = binary_erosion(p, st, iterations=strength)
    sl = (slice(pad, -pad),) * 3
    return p[sl] | mat


def fill_gaps_under_base(coords, colors, gap):
    """Extends columns whose lowest block floats within `gap` blocks of the ground down to
    the ground, so the underside is flat instead of stepped."""
    if gap <= 0 or len(coords) == 0:
        return coords, colors
    ymin = coords[:, 1].min()
    cols, inv = np.unique(coords[:, [0, 2]], axis=0, return_inverse=True)
    inv = inv.ravel()
    low = np.full(len(cols), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(low, inv, coords[:, 1])
    order = np.lexsort((coords[:, 1], inv))
    first = order[np.searchsorted(inv[order], np.arange(len(cols)))]
    gaps = low - ymin
    sel = (gaps > 0) & (gaps <= gap)
    if not sel.any():
        return coords, colors
    add_c, add_col = [], []
    for g in range(1, gap + 1):
        m = sel & (gaps >= g)
        if m.any():
            add_c.append(np.column_stack((cols[m, 0], low[m] - g, cols[m, 1])))
            add_col.append(colors[first[m]])
    return np.vstack([coords] + add_c), np.vstack([colors] + add_col)


def voxelize_mesh(base_mesh, target_length, fit_axis, hollow, thickness, min_island,
                  rot_steps, level_tilt=None, flat_gap=0, smooth=(0, 0)) -> VoxelResult:
    """Rotates, scales, voxelizes, cleans and colors the mesh. Returns centered coords + colors."""
    mesh = base_mesh.copy()

    R = user_rotation(rot_steps)
    if level_tilt is not None:
        level9, tx, tz = level_tilt
        L = np.array(level9, dtype=float).reshape(3, 3)
        if tx:
            L = _axis_rot(0, tx) @ L
        if tz:
            L = _axis_rot(2, tz) @ L
        R = L @ R
    if not np.allclose(R, np.eye(3)):
        M = np.eye(4)
        M[:3, :3] = R
        mesh.apply_transform(M)

    extents = np.asarray(mesh.extents, dtype=float)
    ref = extents.max() if fit_axis < 0 else extents[fit_axis]
    if ref <= 0:
        return VoxelResult(np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=np.uint8),
                           float(target_length), False)

    scale = target_length / ref
    # Memory guard: a thin model fitted by a short axis can imply a gigantic grid.
    cells = float(np.prod(np.ceil(extents * scale) + 2))
    clamped = False
    if cells > MAX_GRID_CELLS:
        scale *= (MAX_GRID_CELLS / cells) ** (1.0 / 3.0) * 0.98
        clamped = True
    eff_length = float(ref * scale)
    mesh.apply_scale(scale)
    voxel_grid = mesh.voxelized(pitch=1.0).fill()
    mat = np.array(voxel_grid.matrix, dtype=bool)

    # Smooth the solid volume first (adds blocks only), then hollow it out.
    mat = smooth_add_blocks(mat, int(smooth[0]), int(smooth[1]))

    if hollow:
        eroded = binary_erosion(mat, structure=generate_binary_structure(3, 1),
                                iterations=max(1, thickness))
        mat = mat & ~eroded

    if min_island > 0 and mat.any():
        lab, n = nd_label(mat, structure=np.ones((3, 3, 3), dtype=int))
        if n > 1:
            sizes = np.bincount(lab.ravel())
            keep = sizes >= min_island
            keep[0] = False
            if keep.any():
                mat = keep[lab]

    raw_coords = np.argwhere(mat)
    if len(raw_coords) == 0:
        return VoxelResult(raw_coords, np.empty((0, 3), dtype=np.uint8), eff_length, clamped)

    block_colors = sample_block_colors(mesh, voxel_grid, raw_coords)

    coords = raw_coords.copy()
    coords[:, 0] -= int(np.mean(coords[:, 0]))
    coords[:, 1] -= int(np.min(coords[:, 1]))
    coords[:, 2] -= int(np.mean(coords[:, 2]))
    coords, block_colors = fill_gaps_under_base(coords, block_colors, flat_gap)
    return VoxelResult(coords, block_colors, eff_length, clamped)


def voxelize_safe(mesh, length, fit_axis, hollow, thickness, min_island, rot, max_parts,
                  level_tilt=None, flat_gap=0, smooth=(0, 0)):
    """Voxelizes with automatic fallbacks so any model size loads without crashing.

    - The dense grid is capped (MAX_GRID_CELLS).
    - If the block count exceeds `max_parts`, resolution is lowered until it fits.
    Returns (coords, colors, notes, final_length).
    """
    notes: list[str] = []
    target = float(length)
    coords = colors = None
    for _ in range(6):
        coords, colors, eff, clamped = voxelize_mesh(
            mesh, target, fit_axis, hollow, thickness, min_island, rot,
            level_tilt, flat_gap, smooth,
        )
        if clamped:
            notes.append(f"Grid capped: size reduced to ~{eff:.0f} blocks to protect memory.")
        if max_parts <= 0 or len(coords) <= max_parts or len(coords) == 0:
            target = eff
            break
        exponent = 0.5 if hollow else 1.0 / 3.0  # shell blocks ~ L^2, solid blocks ~ L^3
        new_target = max(4.0, eff * (max_parts / len(coords)) ** exponent * 0.97)
        notes.append(
            f"{len(coords):,} blocks exceeded the {max_parts:,} budget; "
            f"retrying at ~{new_target:.0f} blocks."
        )
        if new_target >= eff:
            target = eff
            break
        target = new_target

    if len(coords) == 0:
        notes.append(
            "No blocks were produced. Try a different 'Fit size to' axis, a larger size, "
            "or turn off 'Remove islands'."
        )
    elif abs(target - length) > 1.0:
        notes.append(f"Final resolution: ~{target:.0f} blocks (requested {length}).")
    return coords, colors, notes, target


# =============================================================================
# Wedge / pyramid detection
# =============================================================================

def _shift(arr: np.ndarray, d) -> np.ndarray:
    """Returns out where out[i] = arr[i + d]; zero outside the array."""
    out = np.zeros_like(arr)
    src, dst = [], []
    for k in d:
        if k > 0:
            src.append(slice(k, None))
            dst.append(slice(0, -k))
        elif k < 0:
            src.append(slice(0, k))
            dst.append(slice(-k, None))
        else:
            src.append(slice(None))
            dst.append(slice(None))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def _neg(d):
    return tuple(-k for k in d)


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _make_grids(coords, colors):
    """Padded occupancy + color grids. Returns (occ, cgrid, mn, index_tuple)."""
    mn = coords.min(axis=0)
    sh = coords - mn + PAD
    shape = tuple(int(s) for s in (sh.max(axis=0) + PAD + 1))
    idx_t = tuple(sh.T)
    occ = np.zeros(shape, dtype=bool)
    occ[idx_t] = True
    cgrid = np.zeros(shape + (3,), dtype=np.uint8)
    cgrid[idx_t] = colors
    return occ, cgrid, mn, idx_t


class _Collector:
    """Accumulates detected parts and builds a PartSet."""

    def __init__(self, mn):
        self.mn = mn
        self.c, self.r, self.col = [], [], []

    def add(self, idx, rot, colors):
        self.c.append(idx - PAD + self.mn)
        self.r.append(np.broadcast_to(rot, (len(idx), 3, 3)).copy())
        self.col.append(colors)

    def build(self) -> PartSet:
        if not self.c:
            return PartSet.empty()
        return PartSet(
            np.concatenate(self.c).astype(np.int64),
            np.concatenate(self.r).astype(np.int64),
            np.concatenate(self.col).astype(np.uint8),
        )


def detect_smoothing_parts(coords, block_colors, use_wedges, use_pyramids, exterior_only):
    """Vectorized detection of 3-way pyramid corners and 2-way wedge staircases.

    Fills empty cells next to the model with wedges/pyramids. Returns (wedges, pyramids).
    """
    if len(coords) == 0 or (not use_wedges and not use_pyramids):
        return PartSet.empty(), PartSet.empty()

    occ, cgrid, mn, _ = _make_grids(coords, block_colors)
    nb = {d: _shift(occ, d) for d in AXIS_DIRS}
    adj = np.zeros_like(occ)
    for d in AXIS_DIRS:
        adj |= nb[d]

    if exterior_only:
        labeled, _ = nd_label(~occ)
        cand = (labeled == labeled[0, 0, 0]) & adj
    else:
        cand = (~occ) & adj

    placed = np.zeros_like(occ)
    pyr, wed = _Collector(mn), _Collector(mn)

    if use_pyramids:
        for u, v, w in ORTHOGONAL_TRIPLES:
            cond = (
                cand & ~placed
                & nb[u] & nb[v] & nb[w]
                & ~nb[_neg(u)] & ~nb[_neg(v)] & ~nb[_neg(w)]
            )
            idx = np.argwhere(cond)
            if len(idx):
                pyr.add(idx, pyramid_rotation_matrix(u, v, w), cgrid[tuple((idx + np.array(u)).T)])
                placed |= cond

    if use_wedges:
        for u, v in ORTHOGONAL_PAIRS:
            diag = _shift(occ, _add(u, v))
            cond = cand & ~placed & nb[u] & nb[v] & diag & ~nb[_neg(u)] & ~nb[_neg(v)]
            idx = np.argwhere(cond)
            if len(idx):
                wed.add(idx, wedge_rotation_matrix(u, v), cgrid[tuple((idx + np.array(u)).T)])
                placed |= cond

    return wed.build(), pyr.build()


def detect_edge_rounding(coords, block_colors, use_edges, use_corners):
    """Rounds convex outer edges/corners by swapping blocks for wedges/pyramids.

    A block on a straight convex edge (two outward faces exposed, the edge continuing on
    both sides) becomes a wedge whose slope faces outward. A block on a convex 3-way
    corner becomes a pyramid. Only exterior surfaces are touched.

    Returns (keep_mask_for_blocks, wedges, pyramids).
    """
    keep = np.ones(len(coords), dtype=bool)
    if len(coords) == 0 or not (use_edges or use_corners):
        return keep, PartSet.empty(), PartSet.empty()

    occ, cgrid, mn, idx_t = _make_grids(coords, block_colors)
    labeled, _ = nd_label(~occ)
    ext = labeled == labeled[0, 0, 0]

    nb = {d: _shift(occ, d) for d in AXIS_DIRS}
    nbx = {d: _shift(ext, d) for d in AXIS_DIRS}

    placed = np.zeros_like(occ)
    pyr, wed = _Collector(mn), _Collector(mn)

    if use_corners:
        for u, v, w in ORTHOGONAL_TRIPLES:
            nu, nv, nw = _neg(u), _neg(v), _neg(w)
            cond = (
                occ & ~placed
                & nbx[u] & nbx[v] & nbx[w]
                & nb[nu] & nb[nv] & nb[nw]
                & ~_shift(occ, _add(u, v)) & ~_shift(occ, _add(u, w)) & ~_shift(occ, _add(v, w))
            )
            idx = np.argwhere(cond)
            if len(idx):
                pyr.add(idx, pyramid_rotation_matrix(nu, nv, nw), cgrid[tuple(idx.T)])
                placed |= cond

    if use_edges:
        for u, v in ORTHOGONAL_PAIRS:
            nu, nv = _neg(u), _neg(v)
            e_axis = 3 - int(np.flatnonzero(u)[0]) - int(np.flatnonzero(v)[0])
            ep = tuple(1 if i == e_axis else 0 for i in range(3))
            em = _neg(ep)
            cond = (
                occ & ~placed
                & nbx[u] & nbx[v] & ~_shift(occ, _add(u, v))
                & nb[nu] & nb[nv] & nb[ep] & nb[em]
            )
            idx = np.argwhere(cond)
            if len(idx):
                wed.add(idx, wedge_rotation_matrix(nu, nv), cgrid[tuple(idx.T)])
                placed |= cond

    return ~placed[idx_t], wed.build(), pyr.build()


# =============================================================================
# Preview mesh builders (vectorized PyVista)
# =============================================================================

def build_blocks_polydata(coords: np.ndarray, colors):
    """Builds cube geometry, culling faces hidden between neighbouring blocks."""
    n = len(coords)
    mn = coords.min(axis=0) - 1
    sh = coords - mn
    shape = tuple(int(s) for s in (sh.max(axis=0) + 2))
    grid = np.zeros(shape, dtype=bool)
    grid[tuple(sh.T)] = True

    visible = np.empty((n, 6), dtype=bool)
    for k, d in enumerate(CUBE_FACE_DIRS):
        visible[:, k] = ~grid[sh[:, 0] + d[0], sh[:, 1] + d[1], sh[:, 2] + d[2]]

    # Drop fully buried blocks so vertex memory scales with the surface only.
    keep = visible.any(axis=1)
    if not keep.all():
        coords, visible = coords[keep], visible[keep]
        if colors is not None:
            colors = colors[keep]
        n = len(coords)
        if n == 0:
            return pv.PolyData()

    verts = (coords[:, None, :].astype(np.float32) + CUBE_VERTS[None, :, :]).reshape(-1, 3)
    offsets = (np.arange(n, dtype=np.int32) * 8)[:, None, None]
    faces = np.broadcast_to(CUBE_FACES, (n, 6, 5)).copy()
    faces[:, :, 1:] += offsets
    mesh = pv.PolyData(verts, faces[visible].reshape(-1))
    if colors is not None:
        mesh.cell_data["rgb"] = np.repeat(colors, 6, axis=0)[visible.reshape(-1)]
    return mesh


def build_rotated_polydata(parts: PartSet, template_verts, template_faces, use_colors: bool):
    m = parts.count
    n_verts, n_faces = len(template_verts), len(template_faces)
    rotated = np.einsum("nij,kj->nki", parts.rots.astype(np.float32), template_verts)
    verts = (rotated + parts.coords[:, None, :].astype(np.float32)).reshape(-1, 3)
    offsets = (np.arange(m, dtype=np.int32) * n_verts)[:, None, None]
    faces = np.broadcast_to(template_faces, (m, n_faces, 4)).copy()
    faces[:, :, 1:] += offsets
    mesh = pv.PolyData(verts, faces.reshape(-1))
    if use_colors:
        mesh.cell_data["rgb"] = np.repeat(parts.colors, n_faces, axis=0)
    return mesh


# =============================================================================
# Stormworks XML export
# =============================================================================

def export_stormworks_xml(block_coords, block_colors, wedges: PartSet, pyramids: PartSet,
                          export_paint: bool, output_path: str) -> None:
    """Streams XML straight to disk (an in-memory tree explodes on huge vehicles)."""

    def part_line(part_id, xyz, rot_str, rgb):
        bc = f' bc="{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"' if export_paint else ""
        return (
            f'        <c d="{part_id}">\n'
            f'          <o r="{rot_str}" sc="6"{bc}>\n'
            f'            <vp x="{xyz[0]}" y="{xyz[1]}" z="{xyz[2]}" />\n'
            f"          </o>\n"
            f"        </c>\n"
        )

    id_rot = "1,0,0,0,1,0,0,0,1"
    flush_at = 20_000

    with open(output_path, "w", encoding="utf-8", newline="\n", buffering=1 << 20) as f:
        f.write("<?xml version='1.0' encoding='UTF-8'?>\n")
        f.write('<vehicle data_version="3" bodies_id="1">\n  <authors />\n  <bodies>\n')
        f.write('    <body unique_id="1">\n      <components>\n')

        buf: list[str] = []

        def push(line):
            buf.append(line)
            if len(buf) >= flush_at:
                f.write("".join(buf))
                buf.clear()

        for xyz, rgb in zip(np.asarray(block_coords).tolist(), np.asarray(block_colors).tolist()):
            push(part_line("01_block", xyz, id_rot, rgb))
        for part_id, ps in (("02_wedge", wedges), ("03_pyramid", pyramids)):
            for xyz, rot, rgb in zip(ps.coords.tolist(), ps.rots, ps.colors.tolist()):
                push(part_line(part_id, xyz, ",".join(map(str, rot.reshape(-1).tolist())), rgb))
        f.write("".join(buf))

        f.write("      </components>\n    </body>\n  </bodies>\n  <logic_node_links />\n</vehicle>\n")


# =============================================================================
# Model loading (incl. FBX fallbacks)
# =============================================================================

_BLENDER_SCRIPT = (
    "import bpy,sys\n"
    "a=sys.argv[sys.argv.index('--')+1:]\n"
    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
    "bpy.ops.import_scene.fbx(filepath=a[0])\n"
    "bpy.ops.export_scene.gltf(filepath=a[1],export_format='GLB')\n"
)


def _load_fbx_via_assimp_py(path: str):
    """Loads FBX natively using assimp-py and returns a list of (name, Trimesh) parts."""
    import assimp_py

    flags = (
        assimp_py.Process_Triangulate
        | assimp_py.Process_JoinIdenticalVertices
        | assimp_py.Process_PreTransformVertices
    )
    scene = assimp_py.ImportFile(path, flags)
    materials = getattr(scene, "materials", []) or []

    # Collision proxies and lower LODs would only add duplicate geometry.
    skip_tokens = ("lod1", "lod2", "lod3", "ucx_", "ubx_", "usp_", "collision", "collider", "proxy")
    seen_signatures = set()
    parts = []

    for i, m in enumerate(scene.meshes):
        name = (getattr(m, "name", "") or f"mesh_{i}").strip()
        verts = np.asarray(m.vertices, dtype=float)
        if verts.ndim == 1:
            if len(verts) % 3 != 0:
                continue
            verts = verts.reshape(-1, 3)
        if len(verts) == 0 or not m.indices:
            continue

        faces = np.asarray(m.indices, dtype=np.int64)
        if faces.ndim == 1:
            if len(faces) % 3 != 0:
                continue
            faces = faces.reshape(-1, 3)
        elif faces.shape[1] != 3:
            continue

        if any(tok in name.lower() for tok in skip_tokens):
            continue

        center = tuple(np.round(verts.mean(axis=0), 2))
        extents = tuple(np.round(verts.max(axis=0) - verts.min(axis=0), 2))
        sig = (len(verts), len(faces), center, extents)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)

        tm = trimesh.Trimesh(verts, faces, process=False)

        colors = None
        try:
            if m.colors and len(m.colors[0]):
                c = np.asarray(m.colors[0], dtype=float)
                if c.ndim == 1 and len(c) == len(verts) * 4:
                    c = c.reshape(-1, 4)
                elif c.ndim == 1 and len(c) == len(verts) * 3:
                    c = c.reshape(-1, 3)
                if c.ndim == 2 and len(c) == len(verts):
                    colors = (np.clip(c[:, :3], 0.0, 1.0) * 255).astype(np.uint8)
        except Exception:
            colors = None

        if colors is None:
            rgb = DEFAULT_COLOR
            try:
                mat_idx = getattr(m, "material_index", -1)
                if 0 <= mat_idx < len(materials):
                    diff = materials[mat_idx].get("COLOR_DIFFUSE")
                    if diff is not None:
                        rgb = (np.clip(np.asarray(diff[:3], dtype=float), 0.0, 1.0) * 255).astype(np.uint8)
            except Exception:
                pass
            colors = np.tile(rgb, (len(verts), 1))

        tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=colors)
        parts.append((name, tm))

    return parts or None


def _load_fbx_via_fbxloader(path: str):
    """Pure-Python fallback for binary FBX geometry (no materials/textures)."""
    from fbxloader import FBXLoader

    return FBXLoader(path).export_trimesh()


def _load_fbx_via_cli(path: str):
    """Converts the FBX to a temporary GLB with the assimp CLI or Blender, then loads it."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "converted.glb")
        cmds = []
        assimp = shutil.which("assimp")
        if assimp:
            cmds.append([assimp, "export", path, out])
        blender = shutil.which("blender")
        if blender:
            script = os.path.join(tmp, "conv.py")
            with open(script, "w", encoding="utf-8") as fh:
                fh.write(_BLENDER_SCRIPT)
            cmds.append([blender, "-b", "--python", script, "--", path, out])
        for cmd in cmds:
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=300)
                if os.path.isfile(out):
                    return trimesh.load(out)
            except Exception:
                if os.path.isfile(out):
                    os.remove(out)
    return None


def _load_fbx_via_pyassimp(path: str):
    """Reads the FBX with pyassimp, applying node transforms and keeping vertex/material colors."""
    import pyassimp
    from pyassimp.postprocess import aiProcess_JoinIdenticalVertices, aiProcess_Triangulate

    parts = []
    with pyassimp.load(path, processing=aiProcess_Triangulate | aiProcess_JoinIdenticalVertices) as scene:

        def material_rgb(mesh):
            try:
                props = mesh.material.properties
                diff = props.get("diffuse") or props.get(("diffuse", 0))
                if diff is not None:
                    return (np.clip(np.asarray(diff[:3], dtype=float), 0, 1) * 255).astype(np.uint8)
            except Exception:
                pass
            return DEFAULT_COLOR

        def walk(node, parent_tf):
            tf = parent_tf @ np.asarray(node.transformation, dtype=float)
            for m in node.meshes:
                verts = np.asarray(m.vertices, dtype=float)
                faces = np.asarray(m.faces, dtype=np.int64)
                if len(verts) == 0 or len(faces) == 0 or faces.shape[1] != 3:
                    continue
                tm = trimesh.Trimesh(verts, faces, process=False)
                colors = None
                try:
                    if len(m.colors) and len(m.colors[0]) == len(verts):
                        colors = (np.clip(np.asarray(m.colors[0])[:, :3], 0, 1) * 255).astype(np.uint8)
                except Exception:
                    colors = None
                if colors is None:
                    colors = np.tile(material_rgb(m), (len(verts), 1))
                tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=colors)
                tm.apply_transform(tf)
                name = getattr(m, "name", "") or getattr(node, "name", "") or f"mesh_{len(parts)}"
                parts.append((str(name), tm))
            for child in node.children:
                walk(child, tf)

        walk(scene.rootnode, np.eye(4))
    return parts or None


def _scene_to_parts(loaded, fallback_name: str):
    """Converts a trimesh Scene or Trimesh into a list of (name, Trimesh) tuples."""
    if isinstance(loaded, trimesh.Trimesh):
        return [(fallback_name, loaded)] if len(loaded.vertices) > 0 else []
    if isinstance(loaded, trimesh.Scene):
        parts = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
                tm = geom.copy()
                tm.apply_transform(transform)
                parts.append((str(node_name or geom_name), tm))
        return parts
    return []


def load_mesh_parts(path: str):
    """Loads a 3D file and returns a list of (name, Trimesh) parts."""
    fallback_name = os.path.splitext(os.path.basename(path))[0]
    if os.path.splitext(path)[1].lower() != ".fbx":
        return _scene_to_parts(trimesh.load(path), fallback_name)

    loaders = (
        ("assimp-py", _load_fbx_via_assimp_py),
        ("fbxloader", lambda p: _scene_to_parts(_load_fbx_via_fbxloader(p), fallback_name)),
        ("CLI (assimp/blender)", lambda p: _scene_to_parts(_load_fbx_via_cli(p), fallback_name)),
        ("pyassimp", _load_fbx_via_pyassimp),
    )

    errors = []
    for name, fn in loaders:
        try:
            parts = fn(path)
            if parts:
                print(f"[FBX] Loaded {len(parts)} part(s) with: {name}")
                return parts
        except ImportError:
            errors.append(f"{name}: not installed")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    detail = f"\n\nDetails: {'; '.join(errors)}" if errors else ""
    raise ValueError(
        "FBX support needs a loader. Install one of:\n"
        "  - pip install assimp-py  (recommended)\n"
        "  - pip install fbxloader  (binary FBX geometry only)\n"
        "  - the assimp CLI or Blender on PATH\n"
        f"Alternatively export the model as .glb or .obj.{detail}"
    )


# =============================================================================
# Background workers
# =============================================================================

class VoxelWorker(QThread):
    """Runs voxelization + smoothing off the UI thread. The result is stored on the object."""

    def __init__(self, mesh, params: BuildParams, cache):
        super().__init__()
        self.mesh = mesh
        self.params = params
        self.cache = cache
        self.result = None
        self.error = None

    def run(self):
        try:
            t0 = time.perf_counter()
            p = self.params
            key = p.vox_key()
            if self.cache is not None and self.cache[0] == key:
                coords, colors, notes = self.cache[1], self.cache[2], self.cache[3]
                reused = True
            else:
                coords, colors, notes, _ = voxelize_safe(
                    self.mesh, p.length, p.fit_axis, p.hollow, p.thickness,
                    p.min_island, p.rot, p.max_parts,
                    (p.level, p.tilt_x, p.tilt_z), p.flat_gap,
                    (p.smooth_strength, p.smooth_mode),
                )
                reused = False

            out_colors = quantize_colors(colors, p.palette)
            wedges, pyramids = detect_smoothing_parts(
                coords, out_colors, p.wedges, p.pyramids, p.ext_only
            )
            out_coords = coords
            if p.round_edges or p.round_corners:
                keep, r_wedges, r_pyramids = detect_edge_rounding(
                    coords, out_colors, p.round_edges, p.round_corners
                )
                out_coords, out_colors = coords[keep], out_colors[keep]
                wedges = PartSet.merge(wedges, r_wedges)
                pyramids = PartSet.merge(pyramids, r_pyramids)

            self.result = {
                "key": key,
                "coords": coords,      # unrounded voxels: what the cache stores
                "colors": colors,
                "blocks": (out_coords, out_colors),
                "wedges": wedges,
                "pyramids": pyramids,
                "reused": reused,
                "notes": notes,
                "elapsed": time.perf_counter() - t0,
            }
        except MemoryError:
            self.error = "Out of memory. Lower the size, enable Hollow Shell, or set a part budget."
        except Exception as exc:  # reported on the UI thread
            self.error = str(exc) or exc.__class__.__name__


class LoadWorker(QThread):
    """Loads named sub-meshes (and simplifies huge ones) without freezing the UI."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self.parts = []
        self.error = None
        self.notes: list[str] = []

    def run(self):
        try:
            parts = load_mesh_parts(self.path)
            if not parts:
                raise ValueError(
                    "The file does not contain a usable 3D mesh (point clouds and empty "
                    "scenes are not supported)."
                )
            cleaned = []
            for name, tm in parts:
                if len(tm.faces) > DECIMATE_ABOVE:
                    try:
                        before = len(tm.faces)
                        simplified = tm.simplify_quadric_decimation(face_count=DECIMATE_ABOVE // 2)
                        if len(simplified.faces) > 0:
                            tm = simplified
                            self.notes.append(f"Simplified '{name}': {before:,} → {len(tm.faces):,} faces.")
                    except Exception:
                        self.notes.append(f"'{name}' is very dense and could not be simplified.")
                cleaned.append((name, tm))
            self.parts = cleaned
        except MemoryError:
            self.error = "Out of memory while loading this file."
        except Exception as exc:
            self.error = str(exc) or exc.__class__.__name__


# =============================================================================
# Collapsible section widget
# =============================================================================

class CollapsibleSection(QFrame):
    """A bordered section with a clickable header that expands or collapses its content."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("collapsibleSection")
        self._title = title

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setObjectName("sectionHeader")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.toggled.connect(self._on_toggled)
        outer.addWidget(self.toggle_btn)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(2, 4, 2, 2)
        self.content_layout.setSpacing(4)
        outer.addWidget(self.content)

        self._on_toggled(expanded)

    def _on_toggled(self, expanded: bool):
        arrow = "▾" if expanded else "▸"
        self.toggle_btn.setText(f"{arrow}  {self._title}")
        self.content.setVisible(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_btn.isChecked()

    def set_expanded(self, expanded: bool):
        self.toggle_btn.setChecked(expanded)


# =============================================================================
# Styling
# =============================================================================

STYLE = """
QMainWindow, QWidget { background: #1b2027; color: #d8dee6; font-size: 12px; }
QGroupBox { border: 1px solid #2f3846; border-radius: 6px; margin-top: 10px; padding: 8px 6px 6px 6px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #7fc8f8; }
QGroupBox:disabled { color: #5d6877; }
QFrame#collapsibleSection { border: 1px solid #2f3846; border-radius: 6px; margin-top: 4px; }
QPushButton#sectionHeader {
    background: transparent; border: none; text-align: left;
    color: #7fc8f8; font-weight: 600; padding: 2px 4px;
}
QPushButton#sectionHeader:hover { color: #a7dbff; background: #232b36; }
QPushButton#sectionHeader:disabled { color: #5d6877; }
QPushButton { background: #2a3340; border: 1px solid #3a4658; border-radius: 5px; padding: 5px 8px; }
QPushButton:hover { background: #344052; }
QPushButton:pressed { background: #1f2833; }
QPushButton:disabled { color: #6b7684; background: #222a34; }
QPushButton#exportBtn { background: #1f7a4d; border-color: #2a9a62; font-weight: 700; font-size: 13px; }
QPushButton#exportBtn:hover { background: #26935d; }
QPushButton#exportBtn:disabled { background: #25302b; border-color: #2c3a33; color: #5f6f66; }
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QListWidget {
    background: #232b36; border: 1px solid #3a4658; border-radius: 4px; padding: 2px 4px;
}
QSlider::groove:horizontal { height: 4px; background: #34404f; border-radius: 2px; }
QSlider::handle:horizontal { background: #7fc8f8; width: 14px; margin: -5px 0; border-radius: 7px; }
QCheckBox::indicator { width: 14px; height: 14px; }
QScrollArea { border: none; }
QStatusBar { background: #151a20; }
QProgressBar { border: 1px solid #3a4658; border-radius: 4px; background: #232b36; max-height: 12px; }
QProgressBar::chunk { background: #7fc8f8; }
QLabel#hint { color: #8793a3; font-size: 11px; }
QLabel#desc { color: #8793a3; font-size: 10px; margin: 0 0 6px 2px; }
QLabel#warn { color: #ffd166; font-size: 11px; }
"""


# =============================================================================
# Main window
# =============================================================================

class StormworksConverterGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1320, 840)
        self.setAcceptDrops(True)

        # Model state
        self.base_mesh = None
        self.mesh_parts: list = []      # list of (name, trimesh.Trimesh)
        self._load_notes: list[str] = []
        self.model_name = "vehicle"
        self.rot_steps = [0, 0, 0]
        self.level = IDENTITY9

        # UI helpers
        self._desc_labels: list[QLabel] = []

        # Background work
        self._loader: Optional[LoadWorker] = None
        self._worker: Optional[VoxelWorker] = None
        self._pending = False
        self._vox_cache = None
        self._first_render = True

        # Build results
        self.block_coords = np.empty((0, 3), dtype=int)
        self.block_colors = np.empty((0, 3), dtype=np.uint8)
        self.wedges = PartSet.empty()
        self.pyramids = PartSet.empty()

        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(220)
        self.update_timer.timeout.connect(self.rebuild_voxels)

        self._setup_ui()
        self._setup_menu()
        self._load_settings()
        if self.ortho_cb.isChecked():
            self.plotter.enable_parallel_projection()
        self._show_welcome(True)
        self.statusBar().showMessage("Open or drag & drop a 3D model to begin.")

        icon_file = resource_path("icon.ico")
        if os.path.isfile(icon_file):
            self.setWindowIcon(QIcon(icon_file))

    # ------------------------------------------------------------------ UI

    def _setup_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        open_act = QAction("Open 3D Model...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self.open_model)
        file_menu.addAction(open_act)
        self.export_act = QAction("Export Stormworks XML...", self)
        self.export_act.setShortcut(QKeySequence("Ctrl+E"))
        self.export_act.setEnabled(False)
        self.export_act.triggered.connect(self.export_xml)
        file_menu.addAction(self.export_act)
        file_menu.addSeparator()
        quit_act = QAction("Quit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        view_menu = self.menuBar().addMenu("&View")
        reset_act = QAction("Reset Camera", self)
        reset_act.setShortcut(QKeySequence("Home"))
        reset_act.triggered.connect(self.reset_camera)
        view_menu.addAction(reset_act)
        view_menu.addSeparator()

        self.show_desc_act = QAction("Show Setting Descriptions", self)
        self.show_desc_act.setCheckable(True)
        self.show_desc_act.setChecked(True)
        self.show_desc_act.toggled.connect(self._toggle_descriptions)
        view_menu.addAction(self.show_desc_act)

    def _desc(self, text: str, layout):
        if not text:
            return None
        lbl = QLabel(text)
        lbl.setObjectName("desc")
        lbl.setWordWrap(True)
        layout.addWidget(lbl)
        self._desc_labels.append(lbl)
        return lbl

    def _toggle_descriptions(self, visible: bool):
        for lbl in self._desc_labels:
            lbl.setVisible(visible)

    def _checkbox(self, text, checked, slot, layout, desc=""):
        cb = QCheckBox(text)
        cb.setChecked(checked)
        cb.toggled.connect(slot)
        layout.addWidget(cb)
        self._desc(desc, layout)
        return cb

    def _spin_row(self, layout, label, spin, desc=""):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        spin.valueChanged.connect(self.schedule_rebuild)
        row.addWidget(spin)
        layout.addLayout(row)
        self._desc(desc, layout)
        return spin

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)

        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(0, 0, 6, 0)

        # 1. File ---------------------------------------------------------
        file_group = QGroupBox("1. Input Model")
        file_layout = QVBoxLayout(file_group)
        self.open_btn = QPushButton("Open 3D Model...")
        self.open_btn.clicked.connect(self.open_model)
        self.file_label = QLabel("No model loaded (drag & drop supported)")
        self.file_label.setWordWrap(True)
        self.mesh_info = QLabel("")
        self.mesh_info.setObjectName("hint")
        self.mesh_info.setWordWrap(True)
        file_layout.addWidget(self.open_btn)
        file_layout.addWidget(self.file_label)
        file_layout.addWidget(self.mesh_info)
        controls.addWidget(file_group)

        # 1b. Sub-meshes (shown for multi-part models like FBX/GLB)
        self.parts_group = QGroupBox("Sub-Meshes (Parts)")
        parts_layout = QVBoxLayout(self.parts_group)
        self.parts_filter = QLineEdit()
        self.parts_filter.setPlaceholderText("Filter parts (e.g. wheel, door, glass)...")
        self.parts_filter.setClearButtonEnabled(True)
        self.parts_filter.textChanged.connect(self._filter_parts_list)
        parts_layout.addWidget(self.parts_filter)

        btn_row = QHBoxLayout()
        for label, mode in (("All", "all"), ("None", "none"), ("Invert", "invert")):
            b = QPushButton(label)
            b.clicked.connect(lambda _, m=mode: self._bulk_toggle_parts(m))
            btn_row.addWidget(b)
        parts_layout.addLayout(btn_row)
        self._desc(
            "Check or uncheck individual sub-meshes to include in the build. All/None/Invert respects the filter.",
            parts_layout,
        )

        self.parts_list = QListWidget()
        self.parts_list.setMaximumHeight(170)
        self.parts_list.itemChanged.connect(self._on_parts_changed)
        parts_layout.addWidget(self.parts_list)
        self.parts_group.hide()
        controls.addWidget(self.parts_group)

        # 2. Orientation (collapsible) ------------------------------------
        self.rot_group = CollapsibleSection("2. Orientation", expanded=True)
        rot_layout = self.rot_group.content_layout

        rot_grid = QGridLayout()
        for i, label in enumerate(("Rot X 90°", "Rot Y 90°", "Rot Z 90°")):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _, a=i: self.rotate_axis(a))
            rot_grid.addWidget(btn, 0, i)
        zup = QPushButton("Z-up → Y-up")
        zup.clicked.connect(self.z_up_to_y_up)
        reset_rot = QPushButton("Reset")
        reset_rot.clicked.connect(self.reset_orientation)
        rot_grid.addWidget(zup, 1, 0, 1, 2)
        rot_grid.addWidget(reset_rot, 1, 2)
        rot_layout.addLayout(rot_grid)

        self.rot_label = QLabel("Rotation: X 0°  Y 0°  Z 0°")
        self.rot_label.setObjectName("hint")
        rot_layout.addWidget(self.rot_label)
        self._desc("Rotate the model in 90° steps. Use Z-up → Y-up for Blender exports.", rot_layout)

        level_btn = QPushButton("Auto-level (rest flat on ground)")
        level_btn.clicked.connect(self.auto_level)
        rot_layout.addWidget(level_btn)
        self._desc(
            "Finds the largest flat underside and tilts the model so it sits flat on the ground.",
            rot_layout,
        )

        tilt_row = QHBoxLayout()
        tilt_row.addWidget(QLabel("Fine tilt X / Z (°):"))
        self.tilt_x_spin = QDoubleSpinBox()
        self.tilt_z_spin = QDoubleSpinBox()
        for sp in (self.tilt_x_spin, self.tilt_z_spin):
            sp.setRange(-45.0, 45.0)
            sp.setSingleStep(0.5)
            sp.setDecimals(1)
            sp.valueChanged.connect(self.schedule_rebuild)
            tilt_row.addWidget(sp)
        rot_layout.addLayout(tilt_row)
        self._desc("Manual pitch (X) and roll (Z) adjustments in degrees for fine leveling.", rot_layout)

        self.level_label = QLabel("")
        self.level_label.setObjectName("hint")
        self.level_label.setWordWrap(True)
        rot_layout.addWidget(self.level_label)
        controls.addWidget(self.rot_group)

        # 3. Voxelization (collapsible) -----------------------------------
        self.vox_group = CollapsibleSection("3. Voxelization", expanded=True)
        vox_layout = self.vox_group.content_layout

        len_row = QHBoxLayout()
        len_row.addWidget(QLabel("Size (blocks):"))
        self.length_spin = QSpinBox()
        self.length_spin.setRange(8, 400)
        self.length_spin.setValue(45)
        len_row.addWidget(self.length_spin)
        vox_layout.addLayout(len_row)
        self.length_slider = QSlider(Qt.Orientation.Horizontal)
        self.length_slider.setRange(8, 400)
        self.length_slider.setValue(45)
        vox_layout.addWidget(self.length_slider)
        self.length_slider.valueChanged.connect(self.length_spin.setValue)
        self.length_spin.valueChanged.connect(self.length_slider.setValue)
        self.length_spin.valueChanged.connect(self.schedule_rebuild)
        self._desc("Target size in Stormworks blocks along the chosen axis (1 block = 0.25 m).", vox_layout)

        fit_row = QHBoxLayout()
        fit_row.addWidget(QLabel("Fit size to:"))
        self.fit_combo = QComboBox()
        self.fit_combo.addItems(["Longest axis", "Width (X)", "Height (Y)", "Length (Z)"])
        self.fit_combo.currentIndexChanged.connect(self.schedule_rebuild)
        fit_row.addWidget(self.fit_combo)
        vox_layout.addLayout(fit_row)
        self._desc("Which dimension the Size setting controls; other axes scale proportionally.", vox_layout)

        self.hollow_cb = self._checkbox(
            "Hollow shell (saves parts)", True, self.schedule_rebuild, vox_layout,
            "Removes interior blocks and keeps only the outer shell to cut down part count.",
        )
        self.thick_spin = QSpinBox()
        self.thick_spin.setRange(1, 6)
        self.thick_spin.setValue(1)
        self._spin_row(
            vox_layout, "Shell thickness:", self.thick_spin,
            "Wall thickness in blocks when Hollow shell is enabled.",
        )
        self.hollow_cb.toggled.connect(self.thick_spin.setEnabled)

        self.island_spin = QSpinBox()
        self.island_spin.setRange(0, 5000)
        self._spin_row(
            vox_layout, "Remove islands < N:", self.island_spin,
            "Deletes disconnected floating clusters smaller than N blocks (0 = off).",
        )

        self.budget_spin = QSpinBox()
        self.budget_spin.setRange(0, 5000)
        self.budget_spin.setValue(DEFAULT_PART_BUDGET // 1000)
        self._spin_row(
            vox_layout, "Part budget (thousands):", self.budget_spin,
            "Auto-lowers resolution if blocks exceed this limit to prevent crashes (0 = unlimited).",
        )

        self.flat_spin = QSpinBox()
        self.flat_spin.setRange(0, 10)
        self._spin_row(
            vox_layout, "Flatten base (gap ≤ N):", self.flat_spin,
            "Extends columns floating up to N blocks above the lowest point down to the ground (0 = off).",
        )

        self.notes_lbl = QLabel("")
        self.notes_lbl.setObjectName("warn")
        self.notes_lbl.setWordWrap(True)
        vox_layout.addWidget(self.notes_lbl)
        controls.addWidget(self.vox_group)

        # 4. Smoothing (collapsible) --------------------------------------
        self.smooth_group = CollapsibleSection("4. Smoothing", expanded=True)
        smooth_layout = self.smooth_group.content_layout
        self.ext_only_cb = self._checkbox(
            "Exterior-only smoothing", True, self.schedule_rebuild, smooth_layout,
            "Adds wedges and pyramids only on the outside surface, leaving hollow interiors clean.",
        )
        self.wedges_cb = self._checkbox(
            "Auto wedges (02_wedge)", True, self.schedule_rebuild, smooth_layout,
            "Fills stair-stepped concave edges with 1×1 wedges.",
        )
        self.pyramids_cb = self._checkbox(
            "Auto corners (03_pyramid)", True, self.schedule_rebuild, smooth_layout,
            "Fills concave 3-way inside corners with pyramids.",
        )

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(0, 6)
        self._spin_row(
            smooth_layout, "Smooth shape (adds blocks):", self.smooth_spin,
            "Add-only smoothing passes that fill notches and dents before hollowing (0 = off).",
        )

        self.smooth_mode_combo = QComboBox()
        self.smooth_mode_combo.addItems(["Fill notches & corners", "Close dents & gaps (stronger)"])
        self.smooth_mode_combo.currentIndexChanged.connect(self.schedule_rebuild)
        smooth_layout.addWidget(self.smooth_mode_combo)
        self._desc(
            "Fill notches plugs tight corners; Close dents bridges wider gaps via morphological closing.",
            smooth_layout,
        )

        self.round_edges_cb = self._checkbox(
            "Round convex edges (wedges)", False, self.schedule_rebuild, smooth_layout,
            "Replaces straight outer edge blocks with wedges for a beveled look.",
        )
        self.round_corners_cb = self._checkbox(
            "Round convex corners (pyramids)", False, self.schedule_rebuild, smooth_layout,
            "Replaces sharp outer 3-way corner blocks with pyramids. Works best with edge rounding on.",
        )
        controls.addWidget(self.smooth_group)

        # 5. Colors & viewport -------------------------------------------
        view_group = QGroupBox("5. Colors && Viewport")
        view_layout = QVBoxLayout(view_group)
        self.model_colors_cb = self._checkbox(
            "Paint with model colors (preview + export)", False, self.render_scene, view_layout,
            "Samples texture/vertex colors for each block. Uncheck to export an unpainted vehicle.",
        )
        self.palette_spin = QSpinBox()
        self.palette_spin.setRange(0, 64)
        self._spin_row(
            view_layout, "Limit paint colors (0 = all):", self.palette_spin,
            "Clusters paint down to N colors using k-means for a cleaner look in preview and export.",
        )
        self.edges_cb = self._checkbox(
            "Show block grid lines", True, self.render_scene, view_layout,
            "Draws dark outlines around individual blocks, wedges, and pyramids in the viewport.",
        )
        self.ortho_cb = self._checkbox(
            "Orthographic camera", False, self._toggle_ortho, view_layout,
            "Switches from perspective to flat parallel projection for checking alignment and proportions.",
        )
        self.ground_cb = self._checkbox(
            "Show ground plane", True, self.render_scene, view_layout,
            "Displays a translucent reference grid under the lowest blocks.",
        )

        cut_row = QHBoxLayout()
        cut_row.addWidget(QLabel("Cutaway (Y ≤):"))
        self.cut_lbl = QLabel("—")
        cut_row.addWidget(self.cut_lbl)
        view_layout.addLayout(cut_row)
        self.cut_slider = QSlider(Qt.Orientation.Horizontal)
        self.cut_slider.setRange(0, 0)
        self.cut_slider.valueChanged.connect(self._on_cut_changed)
        view_layout.addWidget(self.cut_slider)
        self._desc("Hides layers above this height to inspect hollow interiors (preview only).", view_layout)

        cam_grid = QGridLayout()
        for i, (name, fn) in enumerate((
            ("Iso", self.reset_camera), ("Front", lambda: self._view("xy")),
            ("Side", lambda: self._view("zy")), ("Top", lambda: self._view("xz")),
        )):
            b = QPushButton(name)
            b.clicked.connect(fn)
            cam_grid.addWidget(b, 0, i)
        view_layout.addLayout(cam_grid)
        self._desc("Snap the 3D viewport camera to standard viewing angles.", view_layout)
        controls.addWidget(view_group)

        # Stats -----------------------------------------------------------
        stats_group = QGroupBox("Live Stats")
        stats_form = QFormLayout(stats_group)
        self.blocks_lbl = QLabel("0")
        self.wedges_lbl = QLabel("0")
        self.pyramids_lbl = QLabel("0")
        self.total_lbl = QLabel("0")
        self.dims_lbl = QLabel("—")
        self.meters_lbl = QLabel("—")
        self.contact_lbl = QLabel("—")
        self.colors_lbl = QLabel("—")
        for name, lbl in (
            ("Blocks:", self.blocks_lbl), ("Wedges:", self.wedges_lbl),
            ("Pyramids:", self.pyramids_lbl), ("Total parts:", self.total_lbl),
            ("Size (blocks):", self.dims_lbl), ("Size (meters):", self.meters_lbl),
            ("Ground contact:", self.contact_lbl), ("Paint colors:", self.colors_lbl),
        ):
            stats_form.addRow(name, lbl)
        controls.addWidget(stats_group)
        controls.addStretch()

        self.export_btn = QPushButton("Export Stormworks XML...")
        self.export_btn.setObjectName("exportBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.setMinimumHeight(44)
        self.export_btn.clicked.connect(self.export_xml)
        controls.addWidget(self.export_btn)

        # Settings that only make sense once a model is loaded
        self._model_groups = (self.rot_group, self.vox_group, self.smooth_group)
        for g in self._model_groups:
            g.setEnabled(False)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(365)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        main_layout.addWidget(scroll)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1e242b")
        self.plotter.add_axes()
        main_layout.addWidget(self.plotter.interactor, stretch=1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(140)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)

    def _show_welcome(self, show: bool):
        try:
            if show:
                self.plotter.add_text(
                    "Drop a 3D model here or use File > Open\n"
                    "(.obj .stl .glb .gltf .ply .off .fbx)",
                    position="upper_edge", font_size=11, color="#8793a3", name="welcome",
                )
            else:
                self.plotter.remove_actor("welcome")
        except Exception:
            pass

    # ---------------------------------------------------- Settings persistence

    def _settings_items(self):
        return [
            ("length", self.length_spin, "value"),
            ("fit", self.fit_combo, "index"),
            ("hollow", self.hollow_cb, "check"),
            ("thick", self.thick_spin, "value"),
            ("island", self.island_spin, "value"),
            ("budget", self.budget_spin, "value"),
            ("flatgap", self.flat_spin, "value"),
            ("smooth", self.smooth_spin, "value"),
            ("smoothmode", self.smooth_mode_combo, "index"),
            ("palette", self.palette_spin, "value"),
            ("round_edges", self.round_edges_cb, "check"),
            ("round_corners", self.round_corners_cb, "check"),
            ("ground", self.ground_cb, "check"),
            ("ext_only", self.ext_only_cb, "check"),
            ("wedges", self.wedges_cb, "check"),
            ("pyramids", self.pyramids_cb, "check"),
            ("colors", self.model_colors_cb, "check"),
            ("edges", self.edges_cb, "check"),
            ("ortho", self.ortho_cb, "check"),
            ("show_descriptions", self.show_desc_act, "action"),
            ("sec_rot_expanded", self.rot_group, "section"),
            ("sec_vox_expanded", self.vox_group, "section"),
            ("sec_smooth_expanded", self.smooth_group, "section"),
        ]

    def _load_settings(self):
        s = QSettings("SMC", "StormworksConverter")
        for key, w, kind in self._settings_items():
            if not s.contains(key):
                continue
            w.blockSignals(True)
            try:
                if kind == "value":
                    w.setValue(int(s.value(key)))
                elif kind == "index":
                    w.setCurrentIndex(int(s.value(key)))
                elif kind == "section":
                    w.set_expanded(str(s.value(key)).lower() in ("true", "1"))
                else:
                    w.setChecked(str(s.value(key)).lower() in ("true", "1"))
            except Exception:
                pass
            w.blockSignals(False)
        self.length_slider.blockSignals(True)
        self.length_slider.setValue(self.length_spin.value())
        self.length_slider.blockSignals(False)
        self.thick_spin.setEnabled(self.hollow_cb.isChecked())
        self._toggle_descriptions(self.show_desc_act.isChecked())

    def _save_settings(self):
        s = QSettings("SMC", "StormworksConverter")
        for key, w, kind in self._settings_items():
            if kind == "value":
                s.setValue(key, w.value())
            elif kind == "index":
                s.setValue(key, w.currentIndex())
            elif kind == "section":
                s.setValue(key, w.is_expanded())
            else:
                s.setValue(key, w.isChecked())

    # --------------------------------------------------------- Drag & drop

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            self.load_path(urls[0].toLocalFile())

    # ------------------------------------------- Loading / parts / orientation

    def open_model(self):
        s = QSettings("SMC", "StormworksConverter")
        exts = " ".join(f"*{e}" for e in SUPPORTED)
        path, _ = QFileDialog.getOpenFileName(
            self, "Select 3D Model", str(s.value("last_open_dir", "")),
            f"3D Models ({exts});;All Files (*)",
        )
        if path:
            s.setValue("last_open_dir", os.path.dirname(path))
            self.load_path(path)

    def load_path(self, path: str):
        if self._loader is not None:
            self.statusBar().showMessage("Still loading the previous file, please wait...")
            return
        if not os.path.isfile(path):
            self.statusBar().showMessage("That is not a file.")
            return
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED:
            QMessageBox.warning(
                self, "Unsupported file",
                f"'{ext or os.path.basename(path)}' is not supported.\n\n"
                f"Supported formats: {', '.join(SUPPORTED)}",
            )
            return
        self._loader = LoadWorker(path)
        self._loader.finished.connect(self._on_loaded)
        self.progress.show()
        self.open_btn.setEnabled(False)
        self.statusBar().showMessage(f"Loading {os.path.basename(path)}...")
        self._loader.start()

    def _on_loaded(self):
        loader, self._loader = self._loader, None
        self.progress.hide()
        self.open_btn.setEnabled(True)
        loader.deleteLater()
        if loader.error:
            self.statusBar().showMessage("Load failed.")
            QMessageBox.critical(self, "Load Error", f"Failed to load model:\n\n{loader.error}")
            return

        self.mesh_parts = loader.parts
        self._load_notes = loader.notes
        self.model_name = os.path.splitext(os.path.basename(loader.path))[0]
        self.rot_steps = [0, 0, 0]
        self._update_rot_label()
        self.file_label.setText(os.path.basename(loader.path))
        self._show_welcome(False)
        for g in self._model_groups:
            g.setEnabled(True)

        self.parts_list.blockSignals(True)
        self.parts_list.clear()
        self.parts_filter.clear()
        for idx, (name, tm) in enumerate(self.mesh_parts):
            item = QListWidgetItem(f"{name}  ({len(tm.faces):,} faces)")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.parts_list.addItem(item)
        self.parts_list.blockSignals(False)
        self.parts_group.setVisible(len(self.mesh_parts) > 1)

        self._first_render = True
        self._on_parts_changed(immediate=True)

    def _filter_parts_list(self, text: str):
        needle = text.strip().lower()
        for row in range(self.parts_list.count()):
            item = self.parts_list.item(row)
            item.setHidden(bool(needle) and needle not in item.text().lower())

    def _bulk_toggle_parts(self, mode: str):
        """Applies All / None / Invert to the currently visible (filtered) items."""
        self.parts_list.blockSignals(True)
        for row in range(self.parts_list.count()):
            item = self.parts_list.item(row)
            if item.isHidden():
                continue
            checked = item.checkState() == Qt.CheckState.Checked
            new_checked = {"all": True, "none": False}.get(mode, not checked)
            item.setCheckState(Qt.CheckState.Checked if new_checked else Qt.CheckState.Unchecked)
        self.parts_list.blockSignals(False)
        self._on_parts_changed()

    def _on_parts_changed(self, *_, immediate: bool = False):
        selected = []
        for row in range(self.parts_list.count()):
            item = self.parts_list.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(self.mesh_parts[item.data(Qt.ItemDataRole.UserRole)][1])

        self._vox_cache = None
        if not selected:
            self.update_timer.stop()
            self.base_mesh = None
            self.mesh_info.setText("No sub-meshes selected.")
            self.notes_lbl.setText("")
            self.export_btn.setEnabled(False)
            self.export_act.setEnabled(False)
            self._set_results(
                np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=np.uint8),
                PartSet.empty(), PartSet.empty(),
            )
            return

        self.base_mesh = selected[0] if len(selected) == 1 else trimesh.util.concatenate(selected)
        mesh = self.base_mesh
        wt = "watertight" if mesh.is_watertight else "NOT watertight (fill may be incomplete)"
        extra = "".join(f"\n{n}" for n in self._load_notes)
        self.mesh_info.setText(
            f"{len(selected)}/{len(self.mesh_parts)} parts · "
            f"{len(mesh.vertices):,} verts · {len(mesh.faces):,} faces · {wt}{extra}"
        )
        self.export_btn.setEnabled(True)
        self.export_act.setEnabled(True)

        if immediate:
            self.rebuild_voxels()
        else:
            self.schedule_rebuild()

    def _update_rot_label(self):
        x, y, z = (r * 90 for r in self.rot_steps)
        self.rot_label.setText(f"Rotation: X {x}°  Y {y}°  Z {z}°")
        self._clear_level()  # a new orientation invalidates any previous auto-level

    def _clear_level(self):
        self.level = IDENTITY9
        for sp in (self.tilt_x_spin, self.tilt_z_spin):
            sp.blockSignals(True)
            sp.setValue(0.0)
            sp.blockSignals(False)
        self.level_label.setText("")

    def auto_level(self):
        if self.base_mesh is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.level, angle = compute_level_matrix(self.base_mesh.vertices, self.rot_steps)
        except Exception as exc:
            QMessageBox.warning(self, "Auto-level", f"Could not find a flat base:\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        for sp in (self.tilt_x_spin, self.tilt_z_spin):
            sp.blockSignals(True)
            sp.setValue(0.0)
            sp.blockSignals(False)
        if angle < 0.5:
            self.level_label.setText("Model already rests flat on its largest underside.")
        else:
            self.level_label.setText(f"Corrected a {angle:.1f}° tilt so the base sits flat.")
        self.rebuild_voxels()

    def _rotate_steps(self, axis_idx: int, delta: int):
        if self.base_mesh is None:
            return
        self.rot_steps[axis_idx] = (self.rot_steps[axis_idx] + delta) % 4
        self._update_rot_label()
        self.schedule_rebuild()

    def rotate_axis(self, axis_idx: int):
        self._rotate_steps(axis_idx, 1)

    def z_up_to_y_up(self):
        self._rotate_steps(0, 3)

    def reset_orientation(self):
        if self.base_mesh is None:
            return
        self.rot_steps = [0, 0, 0]
        self._update_rot_label()
        self.schedule_rebuild()

    # ------------------------------------------------ Build pipeline (threaded)

    def _params(self) -> BuildParams:
        return BuildParams(
            length=self.length_spin.value(),
            fit_axis=self.fit_combo.currentIndex() - 1,
            hollow=self.hollow_cb.isChecked(),
            thickness=self.thick_spin.value(),
            min_island=self.island_spin.value(),
            rot=tuple(self.rot_steps),
            wedges=self.wedges_cb.isChecked(),
            pyramids=self.pyramids_cb.isChecked(),
            ext_only=self.ext_only_cb.isChecked(),
            max_parts=self.budget_spin.value() * 1000,
            level=self.level,
            tilt_x=float(self.tilt_x_spin.value()),
            tilt_z=float(self.tilt_z_spin.value()),
            flat_gap=self.flat_spin.value(),
            smooth_strength=self.smooth_spin.value(),
            smooth_mode=self.smooth_mode_combo.currentIndex(),
            palette=self.palette_spin.value(),
            round_edges=self.round_edges_cb.isChecked(),
            round_corners=self.round_corners_cb.isChecked(),
        )

    def schedule_rebuild(self, *_):
        if self.base_mesh is not None:
            self.update_timer.start()

    def _is_building(self) -> bool:
        return self._worker is not None or self.update_timer.isActive()

    def rebuild_voxels(self):
        if self.base_mesh is None:
            return
        if self._worker is not None:
            self._pending = True
            return
        self._worker = VoxelWorker(self.base_mesh, self._params(), self._vox_cache)
        self._worker.finished.connect(self._on_worker_finished)
        self.progress.show()
        self.statusBar().showMessage("Building...")
        self._worker.start()

    def _on_worker_finished(self):
        worker, self._worker = self._worker, None
        self.progress.hide()
        if worker is None:
            return
        worker.deleteLater()

        # Settings or the selected parts changed while building: this result is stale.
        if self._pending or worker.mesh is not self.base_mesh:
            self._pending = False
            self.rebuild_voxels()
            return
        if worker.error:
            self.statusBar().showMessage("Build failed.")
            QMessageBox.critical(self, "Build Error", f"Voxelization failed:\n\n{worker.error}")
            return

        res = worker.result
        self._vox_cache = (res["key"], res["coords"], res["colors"], res["notes"])
        self._set_results(*res["blocks"], res["wedges"], res["pyramids"])
        self.notes_lbl.setText("\n".join(res["notes"]))

        msg = f"Built in {res['elapsed']:.2f}s" + (" (voxels reused)" if res["reused"] else "")
        if res["notes"]:
            msg += "  |  " + res["notes"][-1]
        self.statusBar().showMessage(msg)

    def _set_results(self, coords, colors, wedges: PartSet, pyramids: PartSet):
        self.block_coords, self.block_colors = coords, colors
        self.wedges, self.pyramids = wedges, pyramids
        self._update_stats()
        self._update_cut_range()
        self.render_scene()

    # ------------------------------------------------------ Stats / cutaway

    def _all_points(self):
        parts = [a for a in (self.block_coords, self.wedges.coords, self.pyramids.coords) if len(a)]
        return np.vstack(parts) if parts else None

    def _update_stats(self):
        nb, nw, npy = len(self.block_coords), self.wedges.count, self.pyramids.count
        total = nb + nw + npy
        self.blocks_lbl.setText(f"{nb:,}")
        self.wedges_lbl.setText(f"{nw:,}")
        self.pyramids_lbl.setText(f"{npy:,}")
        color, suffix = "#d8dee6", ""
        if total >= PART_HEAVY:
            color, suffix = "#ff6b6b", "  (very heavy)"
        elif total >= PART_WARN:
            color, suffix = "#ffd166", "  (heavy)"
        self.total_lbl.setText(f"{total:,}{suffix}")
        self.total_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

        self.colors_lbl.setText(
            f"{len(np.unique(self.block_colors, axis=0)):,}" if len(self.block_colors) else "—"
        )

        bc = self.block_coords
        if len(bc):
            contact = int((bc[:, 1] == bc[:, 1].min()).sum())
            footprint = len(np.unique(bc[:, [0, 2]], axis=0))
            self.contact_lbl.setText(f"{contact:,} blocks ({100 * contact / max(footprint, 1):.0f}% of footprint)")
        else:
            self.contact_lbl.setText("—")

        pts = self._all_points()
        if pts is not None:
            span = pts.max(axis=0) - pts.min(axis=0) + 1
            self.dims_lbl.setText(f"{span[0]} × {span[1]} × {span[2]}")
            m = span * BLOCK_METERS
            self.meters_lbl.setText(f"{m[0]:.1f} × {m[1]:.1f} × {m[2]:.1f} m")
        else:
            self.dims_lbl.setText("—")
            self.meters_lbl.setText("—")

    def _update_cut_range(self):
        pts = self._all_points()
        slider = self.cut_slider
        slider.blockSignals(True)
        if pts is None:
            slider.setRange(0, 0)
            self.cut_lbl.setText("—")
        else:
            lo, hi = int(pts[:, 1].min()), int(pts[:, 1].max())
            # Must be read before the range changes, or a rebuilt model would start cut off.
            was_full = slider.value() >= slider.maximum()
            slider.setRange(lo, hi)
            if was_full or self._first_render:
                slider.setValue(hi)
            self.cut_lbl.setText("off" if slider.value() >= hi else str(slider.value()))
        slider.blockSignals(False)

    def _on_cut_changed(self, value):
        self.cut_lbl.setText("off" if value >= self.cut_slider.maximum() else str(value))
        self.render_scene()

    # ------------------------------------------------------------ Rendering

    def render_scene(self, *_):
        show_edges = self.edges_cb.isChecked()
        use_paint = self.model_colors_cb.isChecked()
        cut_active = self.cut_slider.value() < self.cut_slider.maximum()
        ymax = self.cut_slider.value()

        def draw_actor(name, mesh, fallback_color, edge_color):
            if mesh is None:
                try:
                    self.plotter.remove_actor(name)
                except Exception:
                    pass
                return
            if use_paint:
                self.plotter.add_mesh(
                    mesh, name=name, scalars="rgb", rgb=True,
                    show_edges=show_edges, edge_color="#263238", reset_camera=False,
                )
            else:
                self.plotter.add_mesh(
                    mesh, name=name, color=fallback_color,
                    show_edges=show_edges, edge_color=edge_color, reset_camera=False,
                )

        bc, bcol = self.block_coords, self.block_colors
        wedges, pyramids = self.wedges, self.pyramids
        if cut_active:
            m = bc[:, 1] <= ymax
            bc, bcol = bc[m], bcol[m]
            wedges = wedges.where(wedges.coords[:, 1] <= ymax)
            pyramids = pyramids.where(pyramids.coords[:, 1] <= ymax)

        b_mesh = build_blocks_polydata(bc, bcol if use_paint else None) if len(bc) else None
        w_mesh = build_rotated_polydata(wedges, WEDGE_VERTS, WEDGE_FACES, use_paint) if wedges.count else None
        p_mesh = build_rotated_polydata(pyramids, PYRAMID_VERTS, PYRAMID_FACES, use_paint) if pyramids.count else None

        draw_actor("blocks", b_mesh, "#cfd8dc", "#37474f")
        draw_actor("wedges", w_mesh, "#26c6da", "#004d40")
        draw_actor("pyramids", p_mesh, "#ffb74d", "#e65100")
        self._draw_ground()

        if self._first_render and len(self.block_coords) > 0:
            self.reset_camera()
            self._first_render = False
        else:
            self.plotter.render()

    def _draw_ground(self):
        if not self.ground_cb.isChecked() or len(self.block_coords) == 0:
            try:
                self.plotter.remove_actor("ground")
            except Exception:
                pass
            return
        lo = self.block_coords.min(axis=0)
        hi = self.block_coords.max(axis=0)
        size = int(np.ceil(max(hi[0] - lo[0], hi[2] - lo[2]) + 8))
        res = min(size, 200)
        plane = pv.Plane(
            center=((lo[0] + hi[0]) / 2.0, lo[1] - 0.5, (lo[2] + hi[2]) / 2.0),
            direction=(0, 1, 0), i_size=size, j_size=size,
            i_resolution=res, j_resolution=res,
        )
        self.plotter.add_mesh(
            plane, name="ground", color="#4a90d9", opacity=0.22,
            show_edges=True, edge_color="#6fb1ea", reset_camera=False, pickable=False,
        )

    def _toggle_ortho(self, checked):
        if checked:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.plotter.render()

    def _view(self, plane: str):
        getattr(self.plotter, f"view_{plane}")()
        self.plotter.reset_camera()

    def reset_camera(self):
        self.plotter.view_isometric()
        self.plotter.reset_camera()

    # --------------------------------------------------------------- Export

    def export_xml(self):
        total = len(self.block_coords) + self.wedges.count + self.pyramids.count
        if total == 0:
            QMessageBox.warning(self, "Nothing to export", "The model has no parts yet.")
            return
        if self._is_building():
            QMessageBox.information(
                self, "Still building",
                "The preview is still updating. Please try again in a moment so the "
                "export matches what you see.",
            )
            return
        if total > PART_EXPORT_CONFIRM:
            ans = QMessageBox.question(
                self, "Very large vehicle",
                f"This vehicle has {total:,} parts. Stormworks may load it very slowly or "
                f"fail. Export anyway?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        s = QSettings("SMC", "StormworksConverter")
        sw_dir = os.path.expandvars(r"%AppData%\Stormworks\data\vehicles")
        start_dir = str(s.value("last_export_dir", "")) or (sw_dir if os.path.isdir(sw_dir) else "")
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Stormworks Vehicle XML",
            os.path.join(start_dir, f"{self.model_name}.xml"), "Stormworks Vehicle (*.xml)",
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".xml"):
            out_path += ".xml"

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            export_stormworks_xml(
                self.block_coords, self.block_colors, self.wedges, self.pyramids,
                export_paint=self.model_colors_cb.isChecked(), output_path=out_path,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export Error", f"Failed to save XML:\n\n{exc}")
            return
        QApplication.restoreOverrideCursor()
        s.setValue("last_export_dir", os.path.dirname(out_path))
        self.statusBar().showMessage(f"Exported to {out_path}")
        QMessageBox.information(
            self, "Export Complete",
            f"Saved {len(self.block_coords):,} blocks, {self.wedges.count:,} wedges "
            f"and {self.pyramids.count:,} pyramids to:\n{out_path}",
        )

    def closeEvent(self, event):
        self._save_settings()
        for thread in (self._worker, self._loader):
            if thread is not None:
                thread.wait(5000)
        self.plotter.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = StormworksConverterGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()