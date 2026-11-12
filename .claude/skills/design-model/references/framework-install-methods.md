---
name: Framework Install Methods
description: Reference for debugging install_framework.py failures. Covers detectron2, mmdetection, torchvision, and generic fallback strategies.
---

# Framework Install Methods

When `install_framework.py` fails and the JSON output contains `"installed": false`, use this reference to diagnose the failure and choose an alternative install path. The tables below document every known install method per framework and platform, plus common failure modes and their fixes.

---

## detectron2

Detectron2 has custom C++ / CUDA extensions, making installation platform-sensitive. The script tries methods top-to-bottom; this table shows all available methods including ones the script may skip (e.g., compiler-required methods when no compiler is detected).

**Wheel URL pattern:**
```
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu{VER}/torch{VER}/index.html
```
Example: `cu121/torch2.4/index.html`

| Platform | Method | Command | Prerequisites | Notes |
|---|---|---|---|---|
| Linux | prebuilt wheel | `pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu{CUDA}/torch{TORCH}/index.html` | Matching torch + CUDA versions | Fastest. Fails if no wheel exists for this torch/CUDA combo. Check the index page manually if pip reports "no matching distribution." |
| Linux | source build (`--no-build-isolation`) | `pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git` | `g++`, CUDA toolkit, torch already installed | Builds custom ops from source. Requires `g++` (apt install build-essential). |
| Windows | prebuilt wheel | Same URL pattern as Linux | Matching torch + CUDA versions | Wheels are less reliably published for Windows. Check index page. |
| Windows | source build (`--no-build-isolation`) | `pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git` | Visual Studio Build Tools (`cl.exe` on PATH), CUDA toolkit | Must run from a "Developer Command Prompt" or have `vcvarsall.bat` sourced so `cl.exe` is on PATH. |
| Windows | no custom ops | Same source build command with env `DETECTRON2_FORCE_NO_CUSTOM_OPS=1` | None beyond pip + torch | Skips C++ extension compilation entirely. Slightly slower inference (Python fallback for deformable conv, NMS). Viable for training. |
| macOS | source build (`--no-build-isolation`) | `pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git` | Xcode Command Line Tools (`clang++`) | No prebuilt wheels for macOS. CPU-only unless using MPS. |

---

## Why `--no-build-isolation`?

When pip builds a package from source, it normally creates an isolated virtual environment for the build, installing build dependencies from scratch. For detectron2 (and similar packages that link against PyTorch's C++ libraries at build time), this is fatal: the isolated build env installs a *different* copy of torch, and the compiled extensions link against the wrong `libtorch.so`. At import time, symbol mismatches cause segfaults or `undefined symbol` errors.

`--no-build-isolation` tells pip to use the *current* environment's packages during the build. Since torch is already installed, detectron2's `setup.py` finds the correct `libtorch.so` and links against it. This is the standard approach for any package that does `from torch.utils.cpp_extension import BuildExtension` in its build system.

---

## Common Failure Modes

- **`cl.exe not found` / `error: Microsoft Visual C++ 14.0 or greater is required`** (Windows) -- Visual Studio Build Tools are not installed or `cl.exe` is not on PATH. Fix: install "Desktop development with C++" workload from VS Build Tools, or use the `no_custom_ops` method with `DETECTRON2_FORCE_NO_CUSTOM_OPS=1`.

- **CUDA version mismatch** (`RuntimeError: The detected CUDA version (X.Y) mismatches the version that was used to compile PyTorch (A.B)`) -- The system CUDA toolkit version differs from the CUDA version torch was compiled with. Fix: install the matching CUDA toolkit, or reinstall torch for your system's CUDA version. The wheel URL's `cu{VER}` must match `torch.version.cuda`.

- **No matching wheel** (`ERROR: Could not find a version that satisfies the requirement detectron2`) -- The prebuilt wheel index does not have a wheel for your torch + CUDA combination. Common when using very new or very old torch versions. Fix: fall through to source build, or pin torch to a version with published wheels (check the index page HTML directly).

- **`nvcc not found`** during source build -- CUDA toolkit is installed but `nvcc` is not on PATH. Fix: add CUDA bin directory to PATH (e.g., `/usr/local/cuda/bin`), or set `CUDA_HOME` environment variable.

- **`pip succeeded but import failed`** -- pip reports success but `import detectron2` fails. Usually means the build silently skipped extensions. Check stderr for warnings. Reinstall with verbose: `pip install -v --no-build-isolation ...`.

- **`undefined symbol` or segfault on import** -- Built against wrong torch. Uninstall detectron2, ensure only one torch is installed, reinstall with `--no-build-isolation`.

- **Timeout (600s)** -- Source build can take 10+ minutes on slow machines. Re-run manually with longer timeout, or use prebuilt wheel.

---

## mmdetection / mmdet

| Method | Command | Notes |
|---|---|---|
| pip + openmim (recommended) | `pip install openmim && mim install mmdet` | openmim resolves compatible mmcv version automatically. Preferred for first attempt. |
| pip direct | `pip install mmdet` | Works if mmcv-full / mmcv is already installed with correct version. Fails with `ModuleNotFoundError: mmcv` if not. |

**Key dependency**: mmdet requires `mmcv` (or `mmcv-full` for older versions). Version compatibility is strict. If `pip install mmdet` fails on import, install the matching mmcv first:
```
pip install mmcv==2.x.x  # check mmdet's requirements for exact version
```

---

## torchvision

| Method | Command | Notes |
|---|---|---|
| standard pip | `pip install torchvision` | Automatically selects the correct build for the installed torch + CUDA. |

**Key note**: torchvision version must match torch version. If you installed torch from a specific index (e.g., `--index-url https://download.pytorch.org/whl/cu121`), install torchvision from the same index to avoid version conflicts.

---

## Generic Framework Fallback

When a framework is not in the install registry, or all registry methods have failed, follow these steps in order:

1. **Check PyPI directly**: `pip install {framework}`. Many frameworks are pure Python or ship prebuilt wheels for all platforms.

2. **Check for alternative package names**: Some frameworks have different pip names than import names (e.g., `pip install opencv-python` but `import cv2`). Search PyPI or the framework's README for the correct pip name.

3. **Check the framework's official install docs**: Look for platform-specific instructions, conda commands, or system dependencies that must be installed first. Many imaging frameworks require system libs (e.g., `libgl1-mesa-glx` for OpenCV on headless Linux).

4. **Try conda/mamba**: Some packages with compiled extensions are easier to install via conda: `conda install -c conda-forge {framework}`. This handles system library dependencies automatically.

5. **Build from source**: Clone the repo and install in development mode:
   ```
   git clone https://github.com/{org}/{framework}.git
   cd {framework}
   pip install --no-build-isolation -e .
   ```
   Use `--no-build-isolation` if the package links against torch (see explanation above).

If all five steps fail, the framework cannot be installed in this environment. Set `fallback: "reimplement"` in the result and consider reimplementing the needed components without the framework dependency.
