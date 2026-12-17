<p align="center">
  <img src="SMCicon.jpg" width="160" height="160" alt="Stormworks Model Converter Logo" />
</p>

<h1 align="center">Stormworks Model Converter (SMC)</h1>

<p align="center">
  Convert 3D models (<code>.obj</code>, <code>.stl</code>, <code>.glb</code>, <code>.gltf</code>, <code>.ply</code>, <code>.off</code>, <code>.fbx</code>) into ready-to-import <strong>Stormworks: Build and Rescue</strong> vehicle XML files with live 3D preview, sub-mesh toggling, automatic wedge/pyramid smoothing, and paint sampling.
</p>

---

## Features

- **Multi-Format & Native FBX Import** — Drag-and-drop or browse for `.obj`, `.stl`, `.glb`, `.gltf`, `.ply`, `.off`, and `.fbx` models. Automatically filters lower LODs, collision proxies, and duplicate sub-meshes on FBX imports.
- **Sub-Mesh Checklist** — Toggle individual parts (wheels, doors, glass, interior, etc.) on multi-part models with a live search filter and `All` / `None` / `Invert` bulk actions.
- **Orientation & Auto-Leveling** — Rotate in 90° increments, fix Blender `Z-up` exports to Stormworks `Y-up`, auto-level the model flat onto its largest underside, and dial in fine X/Z tilt adjustments.
- **Smart Voxelization & Memory Guards** — Scale by Stormworks block count (`1 block = 0.25 m`) along any axis, hollow out interiors with configurable wall thickness, remove small floating islands, and flatten stepped bases. Built-in dense-grid caps, automatic mesh decimation for ultra-dense files, and a configurable part budget prevent out-of-memory crashes.
- **Automatic Smoothing & Edge Rounding** — Fills concave staircases and 3-way corners with `02_wedge` and `03_pyramid` parts (with an exterior-only option), supports add-only voxel smoothing, and can bevel convex outer edges and corners.
- **Paint Sampling & Quantization** — Samples texture or vertex colors for preview and XML export, with optional k-means palette reduction (`1–64` colors).
- **Interactive 3D Viewport** — Powered by PyVista with a Y-axis cutaway slider, orthographic projection toggle, ground reference plane, camera presets (`Iso`, `Front`, `Side`, `Top`), and live part/dimension stats.
- **Streaming XML Export & Persistent Settings** — Streams vehicle XML directly to disk for large builds and automatically saves UI preferences via `QSettings`.

---

## Visual Preview

<img width="2559" height="1439" alt="StormworksModelCreator" src="https://github.com/user-attachments/assets/470377ef-93ae-4485-af69-f03d5c816055" />

---

## Installation

### Core Dependencies

Requires Python 3.9+ and the following packages:

```bash
pip install PyQt6 pyvista pyvistaqt trimesh numpy scipy pillow
```

---

### 🐼 About Obinyx Labs

This project is developed and maintained by **[Obinyx Labs](https://obinyxlabs.com)** — an independent solo studio building purposeful automation tools, security utilities, and interactive software.

*Engineered with a purpose.*

* 🌐 **Website:** [obinyxlabs.com](https://obinyxlabs.com)
* 📫 **Contact:** [contact@obinyxlabs.com](mailto:contact@obinyxlabs.com)

### 📄 License
See [`LICENSE`](License.md). If you distribute builds, note that they bundle FFmpeg libraries, which carry their own license terms.

