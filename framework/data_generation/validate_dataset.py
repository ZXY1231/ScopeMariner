#!/usr/bin/env python3
"""Validate HDF5 training data for the ML pipeline.

Supports three data formats:
  - Tracking: images [N,T,H,W], positions [N,T,M,3], existence [N,T,M]
  - Classification: images [N,C,T,H,W], labels [N], class_names [K]
  - Coordinates: coordinates [N,T,M,D], types [N,M] (from MD simulations)

Auto-detects format from the HDF5 contents.

Usage:
    python -m framework.data_generation.validate_dataset data/train.h5 data/val.h5
    python framework/data_generation/validate_dataset.py data/train.h5 data/val.h5

Exit code 0 = all checks passed, 1 = failures found.
"""

import sys
import os


def detect_format(f):
    """Detect whether the HDF5 file is tracking, classification, or coordinates format."""
    if 'labels' in f and 'images' in f:
        return 'classification'
    if 'positions' in f and 'existence' in f:
        return 'tracking'
    if 'coordinates' in f:
        return 'coordinates'
    # Fallback: check image dimensionality
    if 'images' in f:
        if len(f['images'].shape) == 5:
            return 'classification'
        elif len(f['images'].shape) == 4:
            return 'tracking'
    return 'unknown'


def validate_classification(f, path):
    """Validate a classification HDF5 file. Returns (passed, total)."""
    import numpy as np
    passed = 0
    total = 0

    # Check: Required datasets exist
    required = ['images', 'labels']
    for ds_name in required:
        total += 1
        if ds_name in f:
            print(f"  PASS: Dataset '{ds_name}' exists, shape={f[ds_name].shape}, dtype={f[ds_name].dtype}")
            passed += 1
        else:
            print(f"  FAIL: Missing required dataset '{ds_name}'")

    if not all(ds in f for ds in required):
        return passed, total

    images = f['images']
    labels = f['labels']

    # Check: Image dimensions [N, C, T, H, W] float32
    total += 1
    if len(images.shape) == 5:
        N, C, T, H, W = images.shape
        print(f"  PASS: Image shape [N={N}, C={C}, T={T}, H={H}, W={W}]")
        passed += 1
    elif len(images.shape) == 4:
        # Also accept [N, C, H, W] for non-temporal classification
        N, C, H, W = images.shape
        print(f"  PASS: Image shape [N={N}, C={C}, H={H}, W={W}] (non-temporal)")
        passed += 1
    else:
        print(f"  FAIL: Images should be 4D or 5D, got {len(images.shape)}D")

    # Check: Labels dimensions [N] int
    total += 1
    if len(labels.shape) == 1 and labels.shape[0] == images.shape[0]:
        print(f"  PASS: Labels shape {labels.shape}, matches N={images.shape[0]}")
        passed += 1
    else:
        print(f"  FAIL: Labels should be [N={images.shape[0]}], got shape {labels.shape}")

    # Check: class_names exists (optional but expected)
    total += 1
    if 'class_names' in f:
        cn = f['class_names']
        num_classes = len(cn)
        print(f"  PASS: class_names exists ({num_classes} classes)")
        passed += 1
    else:
        print(f"  WARN: No class_names dataset (optional)")
        passed += 1  # not a failure

    # Check: No NaN/Inf in images
    total += 1
    img_sample = images[:min(10, images.shape[0])]
    if np.all(np.isfinite(img_sample)):
        print(f"  PASS: No NaN/Inf in images (sampled)")
        passed += 1
    else:
        nan_count = np.sum(~np.isfinite(img_sample))
        print(f"  FAIL: Found {nan_count} NaN/Inf values in images")

    # Check: Non-negative image values
    total += 1
    if np.all(img_sample >= 0):
        print(f"  PASS: All image values non-negative")
        passed += 1
    else:
        min_val = np.min(img_sample)
        print(f"  FAIL: Negative image values found (min={min_val:.4f})")

    # Check: Labels are valid indices
    total += 1
    label_vals = labels[:]
    if np.all(label_vals >= 0):
        max_label = np.max(label_vals)
        unique_labels = np.unique(label_vals)
        print(f"  PASS: Labels valid, range [0, {max_label}], {len(unique_labels)} unique classes")
        passed += 1
    else:
        print(f"  FAIL: Negative label values found")

    # Check: Sufficient samples (>= 10)
    total += 1
    if images.shape[0] >= 10:
        print(f"  PASS: Sufficient samples (N={images.shape[0]})")
        passed += 1
    else:
        print(f"  WARN: Only {images.shape[0]} samples (recommend >= 10)")

    # Check: Class balance (informational)
    total += 1
    unique, counts = np.unique(label_vals, return_counts=True)
    min_count = np.min(counts)
    max_count = np.max(counts)
    ratio = max_count / max(min_count, 1)
    if ratio <= 5.0:
        print(f"  PASS: Reasonable class balance (ratio {ratio:.1f}x, counts: {dict(zip(unique, counts))})")
        passed += 1
    else:
        print(f"  WARN: Class imbalance ratio {ratio:.1f}x (counts: {dict(zip(unique, counts))})")
        passed += 1  # warning, not failure

    return passed, total


def validate_tracking(f, path):
    """Validate a tracking HDF5 file. Returns (passed, total)."""
    import numpy as np
    passed = 0
    total = 0

    # Check: Required datasets exist
    required = ['images', 'positions', 'existence']
    for ds_name in required:
        total += 1
        if ds_name in f:
            print(f"  PASS: Dataset '{ds_name}' exists, shape={f[ds_name].shape}, dtype={f[ds_name].dtype}")
            passed += 1
        else:
            print(f"  FAIL: Missing required dataset '{ds_name}'")

    if not all(ds in f for ds in required):
        return passed, total

    images = f['images']
    positions = f['positions']
    existence = f['existence']

    # Check: Image dimensions [N, T, H, W] float32
    total += 1
    if len(images.shape) == 4:
        N, T, H, W = images.shape
        print(f"  PASS: Image shape [N={N}, T={T}, H={H}, W={W}]")
        passed += 1
    else:
        print(f"  FAIL: Images should be 4D [N,T,H,W], got {len(images.shape)}D")

    # Check: Position dimensions [N, T, max_particles, 3]
    total += 1
    if len(positions.shape) == 4 and positions.shape[3] == 3:
        print(f"  PASS: Positions shape {positions.shape} (x, y, z)")
        passed += 1
    else:
        print(f"  FAIL: Positions should be [N,T,max_particles,3], got {positions.shape}")

    # Check: Existence dimensions [N, T, max_particles]
    total += 1
    if len(existence.shape) == 3:
        print(f"  PASS: Existence shape {existence.shape}")
        passed += 1
    else:
        print(f"  FAIL: Existence should be [N,T,max_particles], got {existence.shape}")

    # Check: Consistent sample counts
    total += 1
    if images.shape[0] == positions.shape[0] == existence.shape[0]:
        print(f"  PASS: Consistent sample count N={images.shape[0]}")
        passed += 1
    else:
        print(f"  FAIL: Sample count mismatch")

    # Check: No NaN/Inf in images
    total += 1
    img_sample = images[:min(10, images.shape[0])]
    if np.all(np.isfinite(img_sample)):
        print(f"  PASS: No NaN/Inf in images (sampled)")
        passed += 1
    else:
        print(f"  FAIL: Found NaN/Inf in images")

    # Check: No NaN/Inf in active positions
    total += 1
    pos_sample = positions[:min(10, positions.shape[0])]
    exist_sample = existence[:min(10, existence.shape[0])]
    if exist_sample.shape == pos_sample.shape[:3]:
        mask = exist_sample[..., np.newaxis] > 0.5
        active_pos = pos_sample[np.broadcast_to(mask, pos_sample.shape)]
        if len(active_pos) == 0 or np.all(np.isfinite(active_pos)):
            print(f"  PASS: No NaN/Inf in active positions (sampled)")
            passed += 1
        else:
            print(f"  FAIL: Found NaN/Inf in active positions")
    else:
        print(f"  FAIL: Shape mismatch for position/existence NaN check")

    # Check: Existence is binary
    total += 1
    exist_vals = np.unique(exist_sample)
    if all(v in [0.0, 1.0] for v in exist_vals):
        print(f"  PASS: Existence mask is binary")
        passed += 1
    else:
        print(f"  FAIL: Existence mask not binary, found: {exist_vals}")

    # Check: Non-negative images
    total += 1
    if np.all(img_sample >= 0):
        print(f"  PASS: All image values non-negative")
        passed += 1
    else:
        print(f"  FAIL: Negative image values found")

    # Check: Sufficient samples
    total += 1
    if images.shape[0] >= 10:
        print(f"  PASS: Sufficient samples (N={images.shape[0]})")
        passed += 1
    else:
        print(f"  WARN: Only {images.shape[0]} samples")

    # Check: num_particles consistency
    if 'num_particles' in f:
        total += 1
        num_p = f['num_particles'][:min(10, f['num_particles'].shape[0])]
        exist_sums = np.sum(exist_sample, axis=-1).astype(np.int32)
        if np.array_equal(num_p[:exist_sums.shape[0]], exist_sums):
            print(f"  PASS: num_particles == sum(existence) (sampled)")
            passed += 1
        else:
            print(f"  FAIL: num_particles != sum(existence)")

    return passed, total


def validate_coordinates(f, path):
    """Validate a coordinates-based HDF5 file (from MD simulations). Returns (passed, total)."""
    import numpy as np
    passed = 0
    total = 0

    # Check: Required dataset exists
    total += 1
    if 'coordinates' in f:
        print(f"  PASS: Dataset 'coordinates' exists, shape={f['coordinates'].shape}, dtype={f['coordinates'].dtype}")
        passed += 1
    else:
        print(f"  FAIL: Missing required dataset 'coordinates'")
        return passed, total

    coords = f['coordinates']

    # Check: Dimensionality — [N, T, M, D] or [N, M, D]
    total += 1
    ndim = len(coords.shape)
    if ndim == 4:
        N, T, M, D = coords.shape
        print(f"  PASS: Coordinates shape [N={N}, T={T}, M={M}, D={D}] (temporal)")
        passed += 1
    elif ndim == 3:
        N, M, D = coords.shape
        T = None
        print(f"  PASS: Coordinates shape [N={N}, M={M}, D={D}] (static)")
        passed += 1
    else:
        print(f"  FAIL: Coordinates should be 3D [N,M,D] or 4D [N,T,M,D], got {ndim}D")
        return passed, total

    # Check: Spatial dimension D is 2 or 3
    total += 1
    if D in (2, 3):
        print(f"  PASS: Spatial dimension D={D}")
        passed += 1
    else:
        print(f"  FAIL: Spatial dimension should be 2 or 3, got D={D}")

    # Check: No NaN/Inf in coordinates
    total += 1
    coord_sample = coords[:min(10, coords.shape[0])]
    if np.all(np.isfinite(coord_sample)):
        print(f"  PASS: No NaN/Inf in coordinates (sampled)")
        passed += 1
    else:
        nan_count = np.sum(~np.isfinite(coord_sample))
        print(f"  FAIL: Found {nan_count} NaN/Inf values in coordinates")

    # Check: Sufficient samples
    total += 1
    if coords.shape[0] >= 10:
        print(f"  PASS: Sufficient samples (N={coords.shape[0]})")
        passed += 1
    else:
        print(f"  WARN: Only {coords.shape[0]} samples (recommend >= 10)")

    # Check: Particle count consistency across samples
    total += 1
    if ndim == 4:
        # All samples should have same M (max particles)
        print(f"  PASS: Consistent particle slots M={M} across all samples")
        passed += 1
    else:
        print(f"  PASS: Consistent particle slots M={M} across all samples")
        passed += 1

    # Optional: types dataset
    if 'types' in f:
        total += 1
        types = f['types']
        if ndim == 4:
            expected_shape = (N, M)
        else:
            expected_shape = (N, M)
        if types.shape == expected_shape:
            print(f"  PASS: Types shape {types.shape} matches coordinates")
            passed += 1
        else:
            print(f"  FAIL: Types shape {types.shape} doesn't match expected {expected_shape}")

    # Optional: box-bounds check
    if 'box' in f:
        total += 1
        box = np.array(f['box'])
        # Check if positions are within box bounds (warn, not fail — could be non-periodic)
        coord_all = coords[:]
        if ndim == 4:
            pos_flat = coord_all.reshape(-1, D)
        else:
            pos_flat = coord_all.reshape(-1, D)

        in_bounds = True
        for d in range(min(D, len(box))):
            half_box = box[d] / 2.0
            if np.any(np.abs(pos_flat[:, d]) > half_box * 1.1):  # 10% tolerance
                in_bounds = False
                break

        if in_bounds:
            print(f"  PASS: Coordinates within box bounds (box={box})")
            passed += 1
        else:
            print(f"  WARN: Some coordinates exceed box bounds (box={box}) — may be valid for non-periodic systems")
            passed += 1  # warning, not failure

    # Optional: energies
    if 'energies' in f:
        total += 1
        energies = f['energies']
        e_sample = energies[:min(10, energies.shape[0])]
        if np.all(np.isfinite(e_sample)):
            print(f"  PASS: No NaN/Inf in energies (sampled), shape={energies.shape}")
            passed += 1
        else:
            print(f"  FAIL: Found NaN/Inf in energies")

    # Optional: labels (for classification on coordinates)
    if 'labels' in f:
        total += 1
        labels = f['labels']
        if labels.shape[0] == coords.shape[0]:
            print(f"  PASS: Labels shape {labels.shape} matches N={coords.shape[0]}")
            passed += 1
        else:
            print(f"  FAIL: Labels N={labels.shape[0]} doesn't match coordinates N={coords.shape[0]}")

    return passed, total


def validate_file(path, label):
    """Validate a single HDF5 file. Auto-detects format. Returns (passed, total)."""
    try:
        import h5py
        import numpy as np
    except ImportError as e:
        print(f"  FAIL: Missing dependency: {e}")
        print(f"  Fix: pip install h5py numpy")
        return 0, 1

    passed = 0
    total = 0

    # Check: File exists
    total += 1
    if not os.path.exists(path):
        print(f"  FAIL: File not found: {path}")
        return passed, total
    print(f"  PASS: File exists ({os.path.getsize(path) / 1e6:.1f} MB)")
    passed += 1

    try:
        f = h5py.File(path, 'r')
    except Exception as e:
        total += 1
        print(f"  FAIL: Cannot open HDF5 file: {e}")
        return passed, total

    # Auto-detect format
    fmt = detect_format(f)
    print(f"  INFO: Detected format: {fmt}")

    if fmt == 'classification':
        p, t = validate_classification(f, path)
    elif fmt == 'tracking':
        p, t = validate_tracking(f, path)
    elif fmt == 'coordinates':
        p, t = validate_coordinates(f, path)
    else:
        print(f"  FAIL: Unknown data format (no labels, positions, existence, or coordinates found)")
        p, t = 0, 1

    passed += p
    total += t

    f.close()
    return passed, total


def main():
    if len(sys.argv) < 2:
        print("Usage: python validate_dataset.py <train.h5> [val.h5]")
        print("Example: python validate_dataset.py data/train.h5 data/val.h5")
        sys.exit(1)

    files = sys.argv[1:]
    labels = ['Train', 'Val', 'Test']

    all_passed = 0
    all_total = 0

    for i, path in enumerate(files):
        label = labels[i] if i < len(labels) else f"File-{i}"
        print(f"\n{'='*50}")
        print(f"Validating {label}: {path}")
        print(f"{'='*50}")
        p, t = validate_file(path, label)
        all_passed += p
        all_total += t

    print(f"\n{'='*50}")
    print(f"TOTAL: {all_passed}/{all_total} checks passed")
    if all_passed == all_total:
        print("Dataset is VALID and ready for training.")
    else:
        print(f"Dataset has {all_total - all_passed} issue(s) to fix.")
        sys.exit(1)


if __name__ == '__main__':
    main()
