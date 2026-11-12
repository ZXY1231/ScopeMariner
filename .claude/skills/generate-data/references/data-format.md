# HDF5 Data Format Reference

This pipeline supports two data formats, auto-detected by the validation script.

## Format 1: Tracking

Used by `brownian_tracking` simulation type.

### File Structure

```
/images          float32  [N, T, H, W]              Rendered microscopy images
/positions       float32  [N, T, max_particles, 3]   Ground-truth (x, y, z) in nm
/existence       float32  [N, T, max_particles]      1.0 = particle exists, 0.0 = empty slot
/num_particles   int32    [N, T]                     Actual particle count per frame
```

Where:
- `N` = number of samples (trajectories)
- `T` = number of time frames per trajectory
- `H, W` = image height and width in pixels (e.g., 24x24)
- `max_particles` = maximum particle slots (padded with zeros)

### Coordinate Systems

- Image space: origin top-left, units pixels
- Physical space (positions): units nanometers (nm)
- Conversion: `position_nm = position_pixels * pixel_size`

### Existence Mask

- `existence[n, t, i] = 1.0` -> slot `i` has a real particle at time `t`
- `existence[n, t, i] = 0.0` -> slot `i` is padding
- Invariant: `num_particles[n, t] == sum(existence[n, t, :])`

---

## Format 2: Classification

Used by `multi_modal_classification` simulation type.

### File Structure

```
/images       float32  [N, C, T, H, W]   Per-particle crops (C channels, T frames)
/labels       int64    [N]                Class index (0 to K-1)
/class_names  string   [K]               Human-readable class names
```

Where:
- `N` = number of samples (per-particle crops)
- `C` = number of channels (e.g., 2 for scattering + fluorescence)
- `T` = number of temporal frames (at highest frame rate)
- `H, W` = crop height and width in pixels (e.g., 32x32)
- `K` = number of classes

### Channel Convention

- Channel 0: scattering (iSCAT) signal
- Channel 1: fluorescence signal
- Additional channels can be added for other modalities

### Temporal Alignment

When channels have different frame rates (e.g., scattering 100fps, fluorescence 10fps), the lower-rate channel is upsampled (frame repetition) to match T.

### Class Labels

Integer labels from 0 to K-1. The `class_names` dataset maps indices to human-readable names (e.g., "PS_15nm", "Au_50nm").

---

## Format 3: Coordinates (MD Simulations)

Used by `hoomd_md` and `oxdna` simulation types, or any external MD engine adapter.

### File Structure

```
/coordinates    float32  [N, T, M, D]    Particle positions per frame (D=2 or 3)
/types          int32    [N, M]          Particle type indices (optional)
/box            float32  [D]             Simulation box dimensions (optional)
/features       float32  [N, T, M, F]   Per-particle features (optional)
/labels         varies   [N, ...]        Task-dependent labels (optional)
/energies       float32  [N, T]          System energy per frame (optional)
```

Where:
- `N` = number of samples (independent trajectories)
- `T` = number of time frames per trajectory
- `M` = number of particles (max slots, consistent across samples)
- `D` = spatial dimension (2 or 3)
- `F` = number of per-particle features (velocities, forces, etc.)

### Coordinate Systems

- Units depend on the simulation engine:
  - HOOMD-blue: reduced units (sigma, epsilon) or SI
  - oxDNA: oxDNA length units (~0.85 nm per unit)
- Box dimensions stored in `/box` for validation (periodic boundary checks)

### Static vs Temporal

- `[N, T, M, D]` for trajectory data (temporal)
- `[N, M, D]` for single-snapshot data (static, no temporal dimension)

### When to Use This Format

- Model operates on particle coordinates directly (graph neural networks, point clouds)
- Regression tasks (predict energy, forces, radial distribution function)
- Classification tasks on molecular configurations (phase identification, folding state)

### When NOT to Use This Format

- If the model needs rendered images, use Format 1 (Tracking) or Format 2 (Classification)
- The preprocess script should render coordinates → images and output Format 1 or 2 instead

---

## Common Requirements

Both formats must satisfy:
1. No NaN or Inf values in any array
2. Image values are non-negative
3. At least 10 samples in each split for meaningful training
4. Train/val split at sample level (not frame level) to prevent data leakage
5. Typical split: 80% train, 20% validation
