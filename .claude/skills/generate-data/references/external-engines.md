# External Simulation Engines — Installation & Dependency Guide

This reference documents installation, dependency checking, and auto-install protocols
for external simulation engines used by the generate-data skill.

---

## Supported Engines

### HOOMD-blue (simulation_type: hoomd_md)

**What it is**: GPU-accelerated molecular dynamics engine for particle simulations
(Lennard-Jones fluids, colloidal systems, polymers, self-assembly).

**Required packages**: `hoomd>=4.0`, `gsd`

**Dependency check**:
```bash
python -c "import hoomd; print(f'HOOMD {hoomd.version.version}')"
python -c "import gsd.hoomd; print('GSD OK')"
```

**Installation options**:

| Method | Command | Notes |
|---|---|---|
| Conda (recommended) | `conda install -c conda-forge hoomd gsd` | Pre-built, includes CPU+GPU |
| Conda GPU-specific | `conda install -c conda-forge hoomd=*=*gpu*` | Force GPU build |
| Source build | See hoomd-blue.readthedocs.io | Needed for custom GPU arch or MPI |
| GSD only | `pip install gsd` | If only reading .gsd files |

**Version notes**:
- HOOMD v4 has a significantly different API from v3 (different class names, init patterns)
- The reference templates target v4 API — v3 users must adapt
- GSD package is usually included with HOOMD conda install

**Platform notes**:
- macOS: CPU-only via conda (no CUDA). Good for development/testing.
- Linux: Full GPU support via conda or source build.
- HPC clusters: May need source build for specific CUDA toolkit versions.

---

### oxDNA (simulation_type: oxdna)

**What it is**: Coarse-grained simulation engine for DNA and RNA nanotechnology
(origami, hybridization, melting).

**Required packages**: `oxpy` (preferred) or `oxDNA-analysis-tools`

**Dependency check**:
```bash
# Primary: oxpy Python bindings (full simulation API)
python -c "import oxpy; print('oxpy OK')"

# Fallback: analysis tools only (can parse trajectories but not run simulations)
python -c "import oxDNA_analysis_tools; print('OAT OK')"
```

**Installation options**:

| Method | Command | Notes |
|---|---|---|
| Source build (oxpy) | `cmake -DPython=ON ..; make; make install` | Full Python bindings, can run simulations |
| Pip (analysis tools) | `pip install oxDNA-analysis-tools` | Trajectory parsing only, no simulation |
| Conda (analysis tools) | `conda install -c conda-forge oxdna-analysis-tools` | Same as pip, no simulation |

**Version notes**:
- oxpy requires building oxDNA from source with `-DPython=ON -DOxpySystemInstall=ON`
- Python 3.9+ required (3.11+ recommended)
- CMake may select wrong Python — use `-DPYTHON_EXECUTABLE=$(which python)` if needed

**Platform notes**:
- Requires C++14 compiler (g++ or clang)
- CUDA optional (for GPU acceleration)
- macOS: Works with clang, CPU-only typically
- Linux HPC: May need module loads for cmake, gcc, cuda

---

## Auto-Install Protocol

When the generate-data skill detects a missing dependency, follow this protocol:

### Step 1: Detect

```bash
python -c "import <package>" 2>&1
```

If the import fails, the engine is not installed.

### Step 2: Report

Print a clear message:
```
<ENGINE> not found. Required packages: <list>
```

### Step 3: Propose

Show the recommended install command based on the engine:
```
Recommended install command:
  conda install -c conda-forge hoomd gsd
```

### Step 4: Confirm

Ask the user: "Run this install command? [y/n]"

Do NOT auto-install without confirmation.

### Step 5: Install (if confirmed)

Run the install command. Handle both conda and pip environments:
- If in a conda environment: prefer `conda install`
- If in a venv/pip environment: prefer `pip install` (if available via pip)
- For oxpy: cannot auto-install (requires source build). Print build instructions and STOP.

### Step 6: Verify

Re-run the dependency check. If it passes, continue. If it still fails:
- Print the error
- Link to official installation docs
- STOP and ask user to install manually

### Environment Detection

```bash
# Check if conda is available
conda info --envs 2>&1

# Check if we're in a conda env
echo $CONDA_DEFAULT_ENV

# Check if we're in a venv
echo $VIRTUAL_ENV
```

---

## Performance Notes

### Simulation Time Estimates

| Engine | Problem Size | Device | Approximate Time |
|---|---|---|---|
| HOOMD-blue | 500 particles, 100k steps | GPU | ~30 seconds |
| HOOMD-blue | 500 particles, 100k steps | CPU | ~5 minutes |
| HOOMD-blue | 10k particles, 1M steps | GPU | ~10 minutes |
| oxDNA | 40 nucleotides, 1M steps | CPU | ~5 minutes |
| oxDNA | 1000 nucleotides, 1M steps | CPU | ~2 hours |

### When to Recommend SLURM for Simulation

- More than 50 trajectories needed AND each takes >5 minutes
- GPU required but not available locally
- Total simulation time exceeds 1 hour

Note: SLURM simulation support is planned for v2. In v1, simulations run locally only.
