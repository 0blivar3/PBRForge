# PBRForge

**PBRForge** is an open-source desktop tool for authoring game-ready PBR texture sets.

## Current milestone — interactive 3D PBR preview

- Import PNG, JPEG, BMP, TIFF, TGA and WebP source textures, including lossless 16-bit grayscale height/displacement data.
- Procedural Height generation: luminance, grayscale, edge and combined modes, with contrast, brightness, detail, blur and inversion controls.
- Tangent-space Normal Map generation with strength, pre-blur and OpenGL (Y+) / DirectX (Y−) conventions. A generated Height map can be used as the normal source; the 3D shader respects the selected green-channel convention.
- Procedural Roughness estimation: detail, brightness and local-contrast methods, with contrast, brightness, detail, blur, gamma and inversion controls.
- Interactive 2D preview with mouse-wheel zoom, drag-to-pan and fit-to-window.
- Real OpenGL 3.3 3D material viewport using GLSL and a Cook–Torrance / GGX lighting model.
- Procedural Plane, Cube, Sphere, closed Cylinder and Torus preview meshes with orthonormal, handed tangent frames.
- Tangent-space normal mapping and Albedo / Normal / Roughness / Metallic / AO texture slots.
- Orbit camera (left-drag), zoom (wheel), UV tiling, light intensity and default roughness/metallic controls.
- Diagnostic display modes for Normal, Roughness, Metallic and AO maps.
- RGB, Red, Green, Blue and Alpha channel inspection.
- Source / Result / Side-by-side comparison.
- 3×3 texture tiling preview.
- Undo / Redo history for generated texture-map states (bounded history).
- Portable .pbrforge project archives.
- PNG, TGA and TIFF texture export with a MaterialInfo.json manifest.
- Background generation worker to keep image processing off the GUI thread.

> Procedural Height and Roughness are estimates derived from the input image, not physically measured material data. Review and adjust generated maps artistically.

## Requirements

- Python 3.12+
- Windows 10/11 (the application code is cross-platform and can also run on macOS/Linux)

## Install

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS / Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Tests

```bash
pytest -q
```

A .pbrforge file is a ZIP archive containing a versioned JSON manifest and PNG texture resources. The source image is stored separately from generated maps.

## Roadmap

HDRI environment lighting, custom OBJ/GLB/GLTF model import, advanced scene lighting controls, Metallic/AO/Opacity generation, painting, channel packing, seamless tools, batch processing and engine profiles remain future milestones.
