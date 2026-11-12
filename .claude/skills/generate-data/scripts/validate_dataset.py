#!/usr/bin/env python3
"""Validate HDF5 training data — thin wrapper around framework validator.

Usage:
    python .claude/skills/generate-data/scripts/validate_dataset.py data/train.h5 data/val.h5

The canonical implementation lives at framework/data_generation/validate_dataset.py.
This wrapper exists for backward compatibility with skill references.
"""

import sys
import os

# Add project root to path so we can import framework module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from framework.data_generation.validate_dataset import main

if __name__ == '__main__':
    main()
