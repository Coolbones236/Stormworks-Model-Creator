<<<<<<< Updated upstream
Stormworks Model Converter (SMC)Convert 3D models (.obj, .stl, .glb, .gltf, .ply, .off, .fbx) into ready-to-import Stormworks: Build and Rescue vehicle XML files with live 3D preview, sub-mesh toggling, automatic wedge/pyramid smoothing, and paint sampling.FeaturesMulti-Format & Native FBX Import — Drag-and-drop or browse for .obj, .stl, .glb, .gltf, .ply, .off, and .fbx models. Automatically skips lower LODs and collision proxies on FBX imports.Sub-Mesh Checklist — Toggle individual parts (wheels, doors, glass, etc.) on multi-part models with a live search filter and All / None / Invert bulk actions.Orientation & Auto-Leveling — Rotate in 90° increments, fix Blender Z-up exports to Stormworks Y-up, auto-level the model flat onto its largest underside, and dial in fine X/Z tilt adjustments.Smart Voxelization & Memory Guards — Scale by Stormworks block count (1 block = 0.25 m) along any axis, hollow out interiors with configurable wall thickness, remove small floating islands, and flatten stepped bases. Built-in dense-grid caps, automatic mesh decimation for ultra-dense files, and a configurable part budget prevent out-of-memory crashes.Automatic Smoothing & Edge Rounding — Fills concave staircases and 3-way corners with 02_wedge and 03_pyramid parts (with an exterior-only option), supports add-only voxel smoothing, and can bevel convex outer edges and corners.Paint Sampling & Quantization — Samples texture or vertex colors for preview and XML export, with optional k-means palette reduction (1–64 colors).Interactive 3D Viewport — Powered by PyVista with a Y-axis cutaway slider, orthographic projection toggle, ground reference plane, camera presets (Iso, Front, Side, Top), and live part/dimension stats.Streaming XML Export — Streams vehicle XML directly to disk so very large builds export cleanly without spiking memory.Clean, Persistent UI — Inline descriptions beneath every setting (toggleable under View → Show Setting Descriptions), collapsible Orientation, Voxelization, and Smoothing sections, and automatic preference saving via QSettings.InstallationCore DependenciesRequires Python 3.9+ and the following packages:pip install PyQt6 pyvista pyvistaqt trimesh numpy scipy
Optional FBX SupportTo load .fbx files, install any one of the following (tried in order):assimp-py (recommended):pip install assimp-py
fbxloader (pure Python, binary FBX geometry only):pip install fbxloader
assimp CLI or Blender available on your system PATHpyassimp (requires the native assimp shared library)UsageRun the application:python SMC.py
Load a model via File → Open 3D Model... (Ctrl+O) or drag and drop a file into the window.(Optional) Filter & toggle sub-meshes if your file contains multiple parts.Orient & level the model (click Z-up → Y-up for Blender exports, or Auto-level to rest the underside flat on the ground).Tune voxelization & smoothing — adjust block size, enable Hollow shell, and toggle wedges, pyramids, or convex rounding while watching the live stats.Export via Export Stormworks XML... (Ctrl+E). On Windows, the save dialog defaults to your Stormworks vehicles folder (%AppData%\Stormworks\data\vehicles) when available.Controls & Settings ReferenceSectionKey Settings1. Input Model & Sub-MeshesDrag-and-drop loader, mesh stats (verts, faces, watertight status), part search filter, and All / None / Invert toggles.2. Orientation90° X/Y/Z rotation buttons, Z-up → Y-up, Auto-level, and Fine tilt X / Z (°).3. VoxelizationSize (blocks) (8–400), Fit size to axis, Hollow shell & Shell thickness, Remove islands, Part budget, and Flatten base.4. SmoothingExterior-only smoothing, Auto wedges (02_wedge), Auto corners (03_pyramid), Smooth shape passes/mode, and Round convex edges / corners.5. Colors & ViewportPaint with model colors, Limit paint colors (0–64), Show block grid lines, Orthographic camera, Show ground plane, Cutaway (Y ≤) slider, and camera angle presets.Keyboard ShortcutsShortcutActionCtrl+OOpen 3D ModelCtrl+EExport Stormworks XMLHomeReset Camera (Isometric)Ctrl+QQuitTips for Best ResultsKeep part counts Stormworks-friendly: Stats turn yellow above 30,000 parts and red above 60,000. Keep Hollow shell enabled for large vehicles.Non-watertight meshes: If the mesh info warns NOT watertight, interior filling may be incomplete. Enabling Smooth shape (e.g., Close dents & gaps) or repairing holes in Blender first helps produce a solid shell.Cleaner paint jobs: Textured models often sample thousands of subtle shades. Setting Limit paint colors to 8–16 gives a crisp, Stormworks-native look.
=======
# Stormworks Model Creator

<p align="center">
  <img src="logo.svg" width="144" height="144" alt="Stormworks Model Converter Logo" />
</p>

<h1 align="center">Stormworks Model Converter (SMC)</h1>

<p align="center">
  Convert 3D models (<code>.obj</code>, <code>.stl</code>, <code>.glb</code>, <code>.gltf</code>, <code>.ply</code>, <code>.off</code>, <code>.fbx</code>) into ready-to-import <strong>Stormworks: Build and Rescue</strong> vehicle XML files with live 3D preview, sub-mesh toggling, automatic wedge/pyramid smoothing, and paint sampling.
</p>

---

## Features

- **Multi-Format & Native FBX Import** — Drag-and-drop or browse for `.obj`, `.stl`, `.glb`, `.gltf`, `.ply`, `.off`, and `.fbx` models. Automatically skips lower LODs and collision proxies on FBX imports.
- **Sub-Mesh Checklist** — Toggle individual parts (wheels, doors, glass, etc.) on multi-part models with a live search filter and `All` / `None` / `Invert` bulk actions.
- **Orientation & Auto-Leveling** — Rotate in 90° increments, fix Blender `Z-up` exports to Stormworks `Y-up`, auto-level the model flat onto its largest underside, and dial in fine X/Z tilt adjustments.
- **Smart Voxelization & Memory Guards** — Scale by Stormworks block count (`1 block = 0.25 m`) along any axis, hollow out interiors with configurable wall thickness, remove small floating islands, and flatten stepped bases. Built-in dense-grid caps, automatic mesh decimation for ultra-dense files, and a configurable part budget prevent out-of-memory crashes.
- **Automatic Smoothing & Edge Rounding** — Fills concave staircases and 3-way corners with `02_wedge` and `03_pyramid` parts (with an exterior-only option), supports add-only voxel smoothing, and can bevel convex outer edges and corners.
- **Paint Sampling & Quantization** — Samples texture or vertex colors for preview and XML export, with optional k-means palette reduction (`1–64` colors).
- **Interactive 3D Viewport** — Powered by PyVista with a Y-axis cutaway slider, orthographic projection toggle, ground reference plane, camera presets (`Iso`, `Front`, `Side`, `Top`), and live part/dimension stats.
- **Streaming XML Export** — Streams vehicle XML directly to disk so very large builds export cleanly without spiking memory.
- **Clean, Persistent UI** — Inline descriptions beneath every setting (toggleable under **View → Show Setting Descriptions**), collapsible **Orientation**, **Voxelization**, and **Smoothing** sections, and automatic preference saving via `QSettings`.

---

## Installation

### Core Dependencies

Requires Python 3.9+ and the following packages:

```bash
pip install PyQt6 pyvista pyvistaqt trimesh numpy scipy
```

### Optional FBX Support

To load `.fbx` files, install **any one** of the following (tried in order):

1. **`assimp-py` (recommended):**
   ```bash
   pip install assimp-py
   ```
2. **`fbxloader`** (pure Python, binary FBX geometry only):
   ```bash
   pip install fbxloader
   ```
3. **`assimp` CLI or Blender** available on your system `PATH`
4. **`pyassimp`** (requires the native `assimp` shared library)

---

## Usage

Run the application:

```bash
python SMC.py
```

1. **Load a model** via **File → Open 3D Model...** (`Ctrl+O`) or drag and drop a file into the window.
2. *(Optional)* **Filter & toggle sub-meshes** if your file contains multiple parts.
3. **Orient & level** the model (click **Z-up → Y-up** for Blender exports, or **Auto-level** to rest the underside flat on the ground).
4. **Tune voxelization & smoothing** — adjust block size, enable **Hollow shell**, and toggle wedges, pyramids, or convex rounding while watching the live stats.
5. **Export** via **Export Stormworks XML...** (`Ctrl+E`). On Windows, the save dialog defaults to your Stormworks vehicles folder (`%AppData%\Stormworks\data\vehicles`) when available.

---

## Controls & Settings Reference

| Section | Key Settings |
| :--- | :--- |
| **1. Input Model & Sub-Meshes** | Drag-and-drop loader, mesh stats (verts, faces, watertight status), part search filter, and `All` / `None` / `Invert` toggles. |
| **2. Orientation** | 90° X/Y/Z rotation buttons, `Z-up → Y-up`, **Auto-level**, and **Fine tilt X / Z (°)**. |
| **3. Voxelization** | **Size (blocks)** (`8–400`), **Fit size to** axis, **Hollow shell** & **Shell thickness**, **Remove islands**, **Part budget**, and **Flatten base**. |
| **4. Smoothing** | **Exterior-only smoothing**, **Auto wedges (`02_wedge`)**, **Auto corners (`03_pyramid`)**, **Smooth shape** passes/mode, and **Round convex edges / corners**. |
| **5. Colors & Viewport** | **Paint with model colors**, **Limit paint colors** (`0–64`), **Show block grid lines**, **Orthographic camera**, **Show ground plane**, **Cutaway (Y ≤)** slider, and camera angle presets. |

### Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+O` | Open 3D Model |
| `Ctrl+E` | Export Stormworks XML |
| `Home` | Reset Camera (Isometric) |
| `Ctrl+Q` | Quit |

---

## Tips for Best Results

- **Keep part counts Stormworks-friendly:** Stats turn yellow above `30,000` parts and red above `60,000`. Keep **Hollow shell** enabled for large vehicles.
- **Non-watertight meshes:** If the mesh info warns `NOT watertight`, interior filling may be incomplete. Enabling **Smooth shape** (e.g., *Close dents & gaps*) or repairing holes in Blender first helps produce a solid shell.
- **Cleaner paint jobs:** Textured models often sample thousands of subtle shades. Setting **Limit paint colors** to `8–16` gives a crisp, Stormworks-native look.
>>>>>>> Stashed changes
