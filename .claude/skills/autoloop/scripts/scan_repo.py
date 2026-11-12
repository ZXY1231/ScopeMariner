#!/usr/bin/env python3
"""Scan an ML repository to detect training entrypoints, metrics, and structure.

Outputs JSON with everything the autoloop skill needs to generate
an autoloop.md configuration.
"""

import ast
import json
import os
import re
import sys
from pathlib import Path


# Patterns that indicate a training loop
TRAINING_PATTERNS = [
    r'loss\.backward\(\)',
    r'optimizer\.step\(\)',
    r'model\.train\(\)',
    r'\.zero_grad\(\)',
    r'for\s+epoch\s+in\s+range',
    r'num_epochs',
    r'training_loop',
    r'train_one_epoch',
]

# Patterns that indicate metric reporting
METRIC_PATTERNS = [
    # print/log statements with common metric names
    (r'print\(.*\b(val_loss|val_bpb|val_acc|val_f1|val_recall|val_precision|val_rmse|val_mae)\b.*\)', 'print'),
    (r'print\(.*\b(test_loss|test_acc|test_f1|test_recall|test_precision|test_rmse)\b.*\)', 'print'),
    (r'print\(.*\b(accuracy|f1_score|recall|precision|rmse|mae|auc|dice|iou)\b.*\)', 'print'),
    (r'logging?\.\w+\(.*\b(val_loss|val_acc|val_f1|loss|accuracy)\b.*\)', 'logging'),
    (r'wandb\.log\(\{.*\b(val_loss|val_acc|val_f1|loss|accuracy)\b.*\}\)', 'wandb'),
    (r'writer\.add_scalar\(.*\b(val_loss|val_acc|loss)\b.*\)', 'tensorboard'),
    # Key-value style output
    (r'print\(f["\'].*:\s*\{.*\}', 'fstring'),
    (r"(val_bpb|val_loss|val_acc|peak_vram_mb|training_seconds):\s", 'kv_output'),
]

# Patterns that indicate time budget support
TIME_BUDGET_PATTERNS = [
    r'time_budget',
    r'time_limit',
    r'TIME_BUDGET',
    r'max_time',
    r'wall_time',
    r'--time[_-]budget',
    r'--time[_-]limit',
    r'--max[_-]time',
]

# Patterns for read-only files (data loading, eval, utils)
READONLY_INDICATORS = [
    r'class\s+\w*Dataset\w*',
    r'class\s+\w*DataLoader\w*',
    r'def\s+evaluate',
    r'def\s+load_data',
    r'def\s+preprocess',
    r'def\s+tokenize',
]

# Patterns for editable files (model, training)
EDITABLE_INDICATORS = [
    r'class\s+\w*(Model|Net|Network|Transformer|CNN|RNN|GAN|VAE)\w*',
    r'def\s+forward\(',
    r'nn\.Module',
    r'nn\.Linear|nn\.Conv',
    r'def\s+train',
    r'optimizer\s*=',
    r'criterion\s*=',
    r'loss_fn\s*=',
]

# Directories to skip
SKIP_DIRS = {
    '.git', '__pycache__', '.venv', 'venv', 'node_modules', '.claude',
    'wandb', 'runs', 'logs', 'checkpoints', 'results', '.mypy_cache',
    '.pytest_cache', 'dist', 'build', 'egg-info',
    'framework',  # Skip framework templates — only scan user's problem/ code
}


def find_python_files(root: str) -> list[Path]:
    """Find all Python files, skipping irrelevant directories."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune skipped directories
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.')]
        for f in filenames:
            if f.endswith('.py') and not f.startswith('.'):
                files.append(Path(dirpath) / f)
    return files


def score_training_entrypoint(filepath: Path) -> dict:
    """Score how likely a file is to be a training entrypoint."""
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return {'path': str(filepath), 'score': 0, 'signals': []}

    signals = []
    score = 0

    # Check for training patterns
    for pattern in TRAINING_PATTERNS:
        if re.search(pattern, content):
            signals.append(f'training: {pattern}')
            score += 2

    # Check for __main__ block
    if re.search(r'if\s+__name__\s*==\s*["\']__main__["\']', content):
        signals.append('has __main__')
        score += 3

    # Check for argparse
    if re.search(r'argparse|ArgumentParser|add_argument', content):
        signals.append('has argparse')
        score += 1

    # Filename hints
    name = filepath.name.lower()
    if name in ('train.py', 'training.py', 'main.py', 'run.py'):
        signals.append(f'training filename: {name}')
        score += 5
    elif 'train' in name:
        signals.append(f'train in filename: {name}')
        score += 3

    # Check for import of training frameworks
    if re.search(r'import\s+torch|from\s+torch', content):
        score += 1
    if re.search(r'import\s+tensorflow|from\s+tensorflow|import\s+keras', content):
        score += 1

    return {
        'path': str(filepath.relative_to(Path.cwd())),
        'score': score,
        'signals': signals,
    }


def extract_metrics(filepath: Path) -> list[dict]:
    """Extract metric reporting patterns from a file."""
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return []

    metrics = []
    for pattern, source in METRIC_PATTERNS:
        for match in re.finditer(pattern, content):
            line = match.group(0)
            # Try to extract the metric name
            metric_names = re.findall(
                r'\b(val_loss|val_bpb|val_acc|val_f1|val_recall|val_precision|'
                r'val_rmse|val_mae|test_loss|test_acc|test_f1|accuracy|f1_score|'
                r'recall|precision|rmse|mae|auc|dice|iou|loss|peak_vram_mb|'
                r'training_seconds|val_bpb)\b',
                line
            )
            for name in metric_names:
                metrics.append({
                    'name': name,
                    'source': source,
                    'pattern': line.strip()[:120],
                    'file': str(filepath.relative_to(Path.cwd())),
                })

    return metrics


def classify_file(filepath: Path) -> str:
    """Classify a file as 'editable', 'readonly', or 'unknown'."""
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return 'unknown'

    editable_score = sum(1 for p in EDITABLE_INDICATORS if re.search(p, content))
    readonly_score = sum(1 for p in READONLY_INDICATORS if re.search(p, content))

    if editable_score > readonly_score:
        return 'editable'
    elif readonly_score > editable_score:
        return 'readonly'
    return 'unknown'


def check_time_budget(filepath: Path) -> bool:
    """Check if a file already has time budget support."""
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return False
    return any(re.search(p, content) for p in TIME_BUDGET_PATTERNS)


def check_argparse(filepath: Path) -> bool:
    """Check if a file uses argparse."""
    try:
        content = filepath.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return False
    return bool(re.search(r'argparse|ArgumentParser', content))


def detect_hardware() -> dict:
    """Detect available hardware: GPU, CPU cores, disk space."""
    import shutil
    hw = {
        'gpu_available': False,
        'gpu_name': None,
        'gpu_vram_gb': 0,
        'cpu_cores': os.cpu_count() or 1,
        'system': sys.platform,
        'disk_free_gb': round(shutil.disk_usage('.').free / 1e9, 1),
    }
    try:
        import torch
        if torch.cuda.is_available():
            hw['gpu_available'] = True
            hw['gpu_name'] = torch.cuda.get_device_name(0)
            hw['gpu_vram_gb'] = round(
                torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            hw['gpu_available'] = True
            hw['gpu_name'] = 'Apple MPS'
            hw['gpu_vram_gb'] = 0  # MPS shares system RAM
    except ImportError:
        pass
    return hw


def scan_dependencies(filepath: Path) -> dict:
    """Extract third-party imports from a file and check which are missing."""
    stdlib = {
        'abc', 'argparse', 'ast', 'bisect', 'collections', 'contextlib',
        'copy', 'csv', 'dataclasses', 'datetime', 'enum', 'functools',
        'glob', 'gzip', 'hashlib', 'importlib', 'inspect', 'io',
        'itertools', 'json', 'logging', 'math', 'multiprocessing', 'os',
        'pathlib', 'pickle', 'platform', 'pprint', 'queue', 'random',
        're', 'shlex', 'shutil', 'signal', 'socket', 'string', 'struct',
        'subprocess', 'sys', 'tempfile', 'textwrap', 'threading', 'time',
        'traceback', 'typing', 'unittest', 'urllib', 'uuid', 'warnings',
    }
    required = set()
    try:
        source = filepath.read_text(encoding='utf-8', errors='ignore')
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split('.')[0]
                    if top not in stdlib:
                        required.add(top)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split('.')[0]
                    if top not in stdlib:
                        required.add(top)
    except Exception:
        pass

    missing = []
    for pkg in sorted(required):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    return {'required': sorted(required), 'missing': missing}


def guess_run_command(entrypoint: str) -> str:
    """Guess the run command based on the entrypoint."""
    # Check for pyproject.toml with uv
    if Path('pyproject.toml').exists():
        try:
            content = Path('pyproject.toml').read_text()
            if 'uv' in content or Path('uv.lock').exists():
                return f'uv run {entrypoint}'
        except Exception:
            pass

    # Check for requirements.txt / setup.py
    return f'python {entrypoint}'


def detect_metric_direction(metric_name: str) -> str:
    """Guess whether lower or higher is better for a metric."""
    lower_is_better = {'loss', 'val_loss', 'test_loss', 'rmse', 'val_rmse',
                       'mae', 'val_mae', 'val_bpb', 'mse', 'error'}
    higher_is_better = {'accuracy', 'val_acc', 'test_acc', 'f1', 'val_f1',
                        'recall', 'val_recall', 'precision', 'val_precision',
                        'auc', 'dice', 'iou', 'f1_score'}

    name_lower = metric_name.lower()
    if name_lower in lower_is_better or 'loss' in name_lower or 'error' in name_lower:
        return 'lower'
    if name_lower in higher_is_better or 'acc' in name_lower or 'f1' in name_lower:
        return 'higher'
    return 'unknown'


def main():
    root = Path.cwd()

    # Find all Python files
    py_files = find_python_files(str(root))

    if not py_files:
        result = {
            'status': 'error',
            'message': 'No Python files found in this repository.',
            'entrypoints': [],
            'metrics': [],
        }
        print(json.dumps(result, indent=2))
        return

    # Score entrypoints
    entrypoint_scores = [score_training_entrypoint(f) for f in py_files]
    entrypoint_scores.sort(key=lambda x: x['score'], reverse=True)

    # Filter to likely entrypoints (score > 3)
    entrypoints = [e for e in entrypoint_scores if e['score'] > 3]

    # Extract metrics from all files
    all_metrics = []
    for f in py_files:
        all_metrics.extend(extract_metrics(f))

    # Deduplicate metrics by name
    seen_metrics = set()
    unique_metrics = []
    for m in all_metrics:
        if m['name'] not in seen_metrics:
            seen_metrics.add(m['name'])
            m['direction'] = detect_metric_direction(m['name'])
            unique_metrics.append(m)

    # Classify files
    editable = []
    readonly = []
    for f in py_files:
        rel = str(f.relative_to(root))
        classification = classify_file(f)
        if classification == 'editable':
            editable.append(rel)
        elif classification == 'readonly':
            readonly.append(rel)

    # Check best entrypoint for time budget and argparse
    best_entry = entrypoints[0]['path'] if entrypoints else None
    has_time_budget = False
    has_argparse = False
    run_command = 'python train.py'

    if best_entry:
        entry_path = root / best_entry
        has_time_budget = check_time_budget(entry_path)
        has_argparse = check_argparse(entry_path)
        run_command = guess_run_command(best_entry)

    # Primary metric: prefer val_ prefixed, then pick most common
    primary_metric = None
    for m in unique_metrics:
        if m['name'].startswith('val_'):
            primary_metric = m
            break
    if not primary_metric and unique_metrics:
        primary_metric = unique_metrics[0]

    # Build grep pattern for the primary metric
    grep_pattern = None
    if primary_metric:
        grep_pattern = f"^{primary_metric['name']}:"
        # Try to build from the actual print pattern
        if primary_metric['source'] == 'kv_output':
            grep_pattern = f"^{primary_metric['name']}:"
        elif primary_metric['source'] == 'fstring':
            grep_pattern = primary_metric['name']

    # Detect hardware
    hardware = detect_hardware()

    # Scan dependencies from best entrypoint
    dependencies = {'required': [], 'missing': []}
    if best_entry:
        dependencies = scan_dependencies(root / best_entry)

    result = {
        'status': 'ok',
        'entrypoints': entrypoints[:5],  # Top 5
        'best_entrypoint': best_entry,
        'metrics': unique_metrics,
        'primary_metric': primary_metric,
        'grep_pattern': grep_pattern,
        'editable_candidates': editable,
        'readonly_candidates': readonly,
        'has_time_budget': has_time_budget,
        'has_argparse': has_argparse,
        'run_command': run_command,
        'total_python_files': len(py_files),
        'hardware': hardware,
        'dependencies': dependencies,
    }

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
