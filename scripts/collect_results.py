#!/usr/bin/env python3
"""
collect_results.py — Extract training metrics from SLURM logs into compact JSON.

Part of the automated results retrieval pipeline. Called after a SLURM job
completes (typically by the agent via direct submission).

Input:  Path to a completed experiment script (with TASK metadata headers)
Output: results/EXP-XXX_JOBID.json in the repo directory

Uses only Python stdlib (json, re, os, sys, datetime) — no extra packages needed.

Usage:
    python3 scripts/collect_results.py --script /path/to/completed/exp-001_foo.sh --repo_dir /path/to/repo
    python3 scripts/collect_results.py --script /path/to/completed/exp-001_foo.sh  # uses cwd as repo_dir
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone


# -- NaN/Inf-safe float conversion --

_NAN_INF_PATTERN = re.compile(r'^[+-]?(nan|inf)$', re.IGNORECASE)


def _safe_float(s):
    """Convert a string to float, handling nan/inf/NaN/Inf/-inf."""
    s = s.strip()
    if _NAN_INF_PATTERN.match(s):
        return float(s.lower())
    return float(s)


def _is_finite(value):
    """Check if a float value is finite (not NaN and not Inf)."""
    import math
    return math.isfinite(value)


# -- YAML loading (for configurable metric patterns) --

try:
    import yaml as _yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


def _load_yaml(path):
    """Load YAML file. Uses PyYAML if available, else json fallback."""
    if _HAS_YAML:
        with open(path, 'r', encoding='utf-8') as f:
            return _yaml.safe_load(f)
    # Fallback: try the assembler's simple parser
    assembler_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'framework', 'claude_protocol', 'assemble_claude_md.py')
    if os.path.isfile(assembler_path):
        import importlib.util
        spec = importlib.util.spec_from_file_location('assembler', assembler_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.load_yaml(path)
    raise ImportError("PyYAML not installed and assembler fallback not found. "
                      "Install PyYAML or use default patterns.")


# -- Configurable metric patterns --

_N_PATTERN = r'([\d.eE+-]+|[Nn]a[Nn]|[+-]?[Ii]nf)'

# Default patterns matching the default log format.
# When no problem_definition.yaml is provided, these are used.
_DEFAULT_METRIC_DEFS = [
    {
        'name': 'train_loss',
        'pattern': r'Train Loss:\s*{N}\s*\(MSE:\s*{N}\)',
        'fields': ['train_loss', 'train_mse'],
    },
    {
        'name': 'val_loss',
        'pattern': r'Val Loss:\s*{N}\s*\(MSE:\s*{N}\)',
        'fields': ['val_loss', 'val_mse'],
    },
    {
        'name': 'task_metrics',
        'pattern': r'\[TASK\]\s*Precision:\s*{N},\s*Recall:\s*{N},\s*F1:\s*{N},\s*RMSE:\s*{N}(?:,\s*RMSE_nm:\s*{N})?',
        'fields': ['precision', 'recall', 'f1', 'matched_rmse', 'matched_rmse_nm'],
    },
    {
        'name': 'lr_grad',
        'pattern': r'LR:\s*{N},\s*GradNorm:\s*{N}',
        'fields': ['lr', 'grad_norm'],
    },
    {
        'name': 'gpu_mem',
        'pattern': r'\[GPU\]\s*Mem:\s*{N}GB,\s*Reserved:\s*{N}GB',
        'fields': ['gpu_mem_gb', 'gpu_reserved_gb'],
    },
    {
        'name': 'exist_diag',
        'pattern': r'\[EXIST DIAG\]\s*P\(exist\|GT=1\)={N},\s*P\(exist\|GT=0\)={N},\s*ratio={N},\s*verdict=(\w+)',
        'fields': ['prob_gt_positive', 'prob_gt_negative', 'separation_ratio'],
        'extra_fields': ['verdict'],
        'nested_key': 'exist_diag',
    },
]

_DEFAULT_EPOCH_PATTERN = r'.*Epoch\s+(\d+)(?:\s+\[[^\]]+\])?\s*:\s*$'
_DEFAULT_BEST_MODEL_PATTERN = r'Saved best model:\s*(\S+),\s*val_loss:\s*([\d.]+)'
_DEFAULT_CURRICULUM_PATTERN = r'\[CURRICULUM\]\s*Epoch\s+(\d+):\s*sequence length\s+(\d+)'


def _compile_metric_patterns(metric_defs=None):
    """Compile metric pattern definitions into ready-to-use regex objects."""
    if metric_defs is None:
        metric_defs = _DEFAULT_METRIC_DEFS

    compiled = []
    for mdef in metric_defs:
        pattern_str = mdef['pattern'].replace('{{N}}', _N_PATTERN).replace('{N}', _N_PATTERN)
        compiled.append({
            'name': mdef['name'],
            'regex': re.compile(pattern_str),
            'fields': list(mdef['fields']),
            'extra_fields': list(mdef.get('extra_fields', [])),
            'nested_key': mdef.get('nested_key', None),
        })
    return compiled


_DEFAULT_COMPILED_PATTERNS = None


def _get_default_patterns():
    """Lazily compile and cache default metric patterns."""
    global _DEFAULT_COMPILED_PATTERNS
    if _DEFAULT_COMPILED_PATTERNS is None:
        _DEFAULT_COMPILED_PATTERNS = _compile_metric_patterns()
    return _DEFAULT_COMPILED_PATTERNS


def load_log_format(yaml_path):
    """Load log format configuration from a problem_definition.yaml file.

    Returns a dict with:
        - 'patterns': compiled metric patterns
        - 'epoch_pattern': compiled epoch regex
        - 'best_model_pattern': compiled best-model regex
        - 'curriculum_pattern': compiled curriculum regex
    """
    config = _load_yaml(yaml_path)
    log_fmt = config.get('log_format', {})

    # Metric patterns
    yaml_metrics = log_fmt.get('metrics', [])
    if yaml_metrics:
        patterns = _compile_metric_patterns(yaml_metrics)
    else:
        patterns = _get_default_patterns()

    # Epoch pattern
    ep = log_fmt.get('epoch_pattern', _DEFAULT_EPOCH_PATTERN)
    epoch_re = re.compile(r'.*' + ep if not ep.startswith('.*') else ep)

    # Best model pattern
    bp = log_fmt.get('best_model_pattern', _DEFAULT_BEST_MODEL_PATTERN)
    best_re = re.compile(bp)

    # Curriculum pattern
    cp = log_fmt.get('curriculum_pattern', _DEFAULT_CURRICULUM_PATTERN)
    curriculum_re = re.compile(cp)

    return {
        'patterns': patterns,
        'epoch_pattern': epoch_re,
        'best_model_pattern': best_re,
        'curriculum_pattern': curriculum_re,
    }


# -- Stderr classification --

_STDERR_PATTERNS = [
    ('fatal', re.compile(r'oom_kill|oom-kill|Out of memory|OOM Killed', re.IGNORECASE)),
    ('fatal', re.compile(r'CUDA out of memory', re.IGNORECASE)),
    ('fatal', re.compile(r'Segmentation fault|segfault|SIGSEGV', re.IGNORECASE)),
    ('fatal', re.compile(r'DUE TO TIME LIMIT', re.IGNORECASE)),
    ('fatal', re.compile(r'Bus error|SIGBUS', re.IGNORECASE)),
    ('error', re.compile(r'RuntimeError|RuntimeWarning.*error', re.IGNORECASE)),
    ('error', re.compile(r'CUDA error|cudaError', re.IGNORECASE)),
    ('error', re.compile(r'Traceback \(most recent call last\)')),
    ('error', re.compile(r'^\s*(KeyError|IndexError|ValueError|TypeError|AttributeError|FileNotFoundError)', re.IGNORECASE)),
    ('error', re.compile(r'NCCL error|NCCL WARN', re.IGNORECASE)),
    ('warning', re.compile(r'UserWarning|DeprecationWarning|FutureWarning', re.IGNORECASE)),
    ('warning', re.compile(r'Warning:', re.IGNORECASE)),
]

_STDERR_BENIGN = [
    re.compile(r'^\+'),
    re.compile(r'^(hostname|nproc|free|pwd|Mem:)', re.IGNORECASE),
    re.compile(r'^\s*$'),
    re.compile(r'^cp:|^chmod:|^mkdir:', re.IGNORECASE),
    re.compile(r'^\[.*\]\s*$'),
    re.compile(r'^(STARTED|FINISHED):', re.IGNORECASE),
]


def classify_stderr(stderr_lines):
    """Classify each stderr line by severity."""
    result = {
        'counts': {'fatal': 0, 'error': 0, 'warning': 0, 'benign': 0},
        'fatal': [],
        'errors': [],
        'warnings': [],
        'worst_severity': 'none',
    }
    if not stderr_lines:
        return result

    severity_rank = {'fatal': 4, 'error': 3, 'warning': 2, 'benign': 1, 'none': 0}
    worst = 'none'

    for line in stderr_lines:
        line_stripped = line.strip()
        if not line_stripped:
            result['counts']['benign'] += 1
            continue
        if any(p.search(line_stripped) for p in _STDERR_BENIGN):
            result['counts']['benign'] += 1
            continue
        classified = False
        for severity, pattern in _STDERR_PATTERNS:
            if pattern.search(line_stripped):
                result['counts'][severity] += 1
                if severity == 'fatal':
                    result['fatal'].append(line_stripped)
                elif severity == 'error':
                    result['errors'].append(line_stripped)
                elif severity == 'warning':
                    result['warnings'].append(line_stripped)
                if severity_rank[severity] > severity_rank[worst]:
                    worst = severity
                classified = True
                break
        if not classified:
            result['counts']['benign'] += 1

    result['worst_severity'] = worst
    return result


def read_script_metadata(script_path):
    """Read #TASK_* and #SBATCH metadata from a completed experiment script."""
    metadata = {}
    sbatch_output = None
    sbatch_error = None

    with open(script_path, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            m = re.match(r'^#TASK_(\w+)\s+(.*)', line)
            if m:
                metadata[m.group(1)] = m.group(2).strip()
            m_out = re.match(r'^#SBATCH\s+(?:-o|--output[= ])\s*(\S+)', line)
            if m_out:
                sbatch_output = m_out.group(1)
            m_err = re.match(r'^#SBATCH\s+(?:-e|--error[= ])\s*(\S+)', line)
            if m_err:
                sbatch_error = m_err.group(1)

    return metadata, sbatch_output, sbatch_error


def resolve_log_path(sbatch_output_template, job_id):
    """Replace %j in SBATCH -o template with actual job ID."""
    if not sbatch_output_template or not job_id:
        return None
    return sbatch_output_template.replace('%j', str(job_id))


def parse_stderr_log(err_path, tail_lines=100):
    """Read the SLURM stderr (.err) file and return its tail."""
    result = {'stderr_tail': [], 'stderr_line_count': 0}
    if not err_path or not os.path.isfile(err_path):
        return result
    with open(err_path, 'r', errors='replace') as f:
        lines = f.readlines()
    lines = [l.rstrip('\n') for l in lines]
    result['stderr_line_count'] = len(lines)
    result['stderr_tail'] = lines[-tail_lines:] if len(lines) >= tail_lines else lines[:]
    return result


def detect_timeout(log_lines):
    """Detect SLURM TIMEOUT cancellation from log lines."""
    for line in log_lines:
        if re.search(r'DUE TO TIME LIMIT', line):
            return True
        if re.search(r'CANCELLED.*TIME', line, re.IGNORECASE):
            return True
    return False


def _match_epoch_metrics(line, data, parse_warnings=None, patterns=None):
    """Try to match epoch metric patterns against a log line.

    Args:
        line: A single log line to match against.
        data: Dict to store extracted metrics into.
        parse_warnings: Optional list to append non-finite value warnings.
        patterns: Compiled metric patterns (from _compile_metric_patterns).
                  If None, uses the default patterns.
    """
    if patterns is None:
        patterns = _get_default_patterns()

    matched = False

    for pdef in patterns:
        m = pdef['regex'].search(line)
        if m:
            groups = m.groups()

            if pdef['nested_key']:
                # Store numeric fields in a nested dict
                target = {}
                for i, field in enumerate(pdef['fields']):
                    if i < len(groups) and groups[i] is not None:
                        val = _safe_float(groups[i])
                        target[field] = val
                        if not _is_finite(val) and parse_warnings is not None:
                            parse_warnings.append(f"Non-finite value for {field}: {groups[i]}")
                # Extra non-numeric fields (e.g., verdict)
                num_numeric = len(pdef['fields'])
                for j, extra_field in enumerate(pdef['extra_fields']):
                    idx = num_numeric + j
                    if idx < len(groups) and groups[idx] is not None:
                        target[extra_field] = groups[idx]
                data[pdef['nested_key']] = target
            else:
                # Store fields directly in data dict
                for i, field in enumerate(pdef['fields']):
                    if i < len(groups) and groups[i] is not None:
                        val = _safe_float(groups[i])
                        data[field] = val
                        if not _is_finite(val) and parse_warnings is not None:
                            parse_warnings.append(f"Non-finite value for {field}: {groups[i]}")

            matched = True

    return matched


def parse_slurm_log(log_path, log_format=None):
    """Parse a SLURM log file and extract per-epoch training metrics.

    Args:
        log_path: Path to the SLURM stdout log file.
        log_format: Optional dict from load_log_format() with compiled patterns.
                    If None, uses default patterns.
    """
    parse_warnings = []
    result = {
        'epochs': [],
        'best_model_saves': [],
        'error_tail': [],
        'raw_line_count': 0,
        'curriculum_info': [],
    }

    if not os.path.isfile(log_path):
        result['error'] = f'Log file not found: {log_path}'
        return result

    with open(log_path, 'r', errors='replace') as f:
        lines = f.readlines()

    result['raw_line_count'] = len(lines)
    lines = [l.rstrip('\n') for l in lines]

    # Use configured or default patterns
    metric_patterns = log_format['patterns'] if log_format else None
    epoch_re = log_format['epoch_pattern'] if log_format else re.compile(_DEFAULT_EPOCH_PATTERN)
    best_re = log_format['best_model_pattern'] if log_format else re.compile(_DEFAULT_BEST_MODEL_PATTERN)
    curriculum_re = log_format['curriculum_pattern'] if log_format else re.compile(_DEFAULT_CURRICULUM_PATTERN)

    current_epoch = None

    for line in lines:
        m_epoch = epoch_re.match(line)
        if m_epoch:
            if current_epoch is not None:
                result['epochs'].append(current_epoch)
            current_epoch = {'epoch': int(m_epoch.group(1))}
            continue

        if current_epoch is not None:
            _match_epoch_metrics(line, current_epoch, parse_warnings, metric_patterns)

        m_best = best_re.search(line)
        if m_best:
            result['best_model_saves'].append({
                'path': m_best.group(1),
                'val_loss': float(m_best.group(2)),
            })

        m_curr = curriculum_re.search(line)
        if m_curr:
            result['curriculum_info'].append({
                'epoch': int(m_curr.group(1)),
                'sequence_length': int(m_curr.group(2)),
            })

    if current_epoch is not None:
        result['epochs'].append(current_epoch)

    result['error_tail'] = lines[-30:] if len(lines) >= 30 else lines[:]
    result['log_head'] = lines[:10]
    result['timeout_detected'] = detect_timeout(lines)

    if parse_warnings:
        result['parse_warnings'] = parse_warnings

    return result


def build_results_json(metadata, log_data, log_path, stderr_data=None):
    """Build the final results JSON structure."""
    experiment_id = metadata.get('EXPERIMENT', 'UNKNOWN')
    job_id = metadata.get('SLURM_JOBID', 'UNKNOWN')

    epochs = log_data.get('epochs', [])
    epochs_completed = len(epochs)

    expected_epochs_str = metadata.get('EPOCHS', None)
    expected_epochs = int(expected_epochs_str) if expected_epochs_str and expected_epochs_str.isdigit() else None

    timeout_from_stdout = log_data.get('timeout_detected', False)
    timeout_from_stderr = False
    if stderr_data and stderr_data.get('stderr_tail'):
        timeout_from_stderr = detect_timeout(stderr_data['stderr_tail'])
    timeout_detected = timeout_from_stdout or timeout_from_stderr

    exit_code_str = metadata.get('exit_code', None)
    if exit_code_str is not None:
        exit_code = int(exit_code_str) if exit_code_str.isdigit() else -1
    else:
        exit_code = 0 if epochs_completed > 0 else -1

    if 'FAILED' in metadata:
        status = 'failed'
        m_exit = re.search(r'exit=(\d+)', metadata.get('FAILED', ''))
        if m_exit:
            exit_code = int(m_exit.group(1))
    elif timeout_detected:
        status = 'timeout'
    elif 'COMPLETED' in metadata:
        status = 'completed'
        exit_code = 0
    elif exit_code == 0 and epochs_completed > 0:
        status = 'completed'
    else:
        status = 'failed'

    training_incomplete = False
    if expected_epochs is not None and epochs_completed < expected_epochs:
        training_incomplete = True

    result = {
        'experiment_id': experiment_id,
        'job_id': job_id,
        'status': status,
        'exit_code': exit_code,
        'collected_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'),
        'epochs_completed': epochs_completed,
        'log_line_count': log_data.get('raw_line_count', 0),
    }

    if expected_epochs is not None:
        result['expected_epochs'] = expected_epochs
    if timeout_detected:
        result['timeout'] = True
    if training_incomplete:
        result['training_incomplete'] = True

    # Best epoch (lowest val_loss)
    epochs_with_val = [e for e in epochs if 'val_loss' in e]
    if epochs_with_val:
        best = min(epochs_with_val, key=lambda e: e['val_loss'])
        best_epoch_entry = {
            'epoch': best['epoch'],
            'val_loss': best.get('val_loss'),
            'recall': best.get('recall'),
            'f1': best.get('f1'),
            'matched_rmse': best.get('matched_rmse'),
        }
        if 'matched_rmse_nm' in best:
            best_epoch_entry['matched_rmse_nm'] = best['matched_rmse_nm']
        result['best_epoch'] = best_epoch_entry

    # Final epoch
    if epochs:
        final = epochs[-1]
        final_entry = {'epoch': final['epoch']}
        for key in ['train_loss', 'val_loss', 'precision', 'recall', 'f1',
                     'matched_rmse', 'matched_rmse_nm', 'lr', 'grad_norm', 'gpu_mem_gb']:
            if key in final:
                final_entry[key] = final[key]
        if 'train_loss' in final and 'val_loss' in final and final['train_loss'] > 0:
            final_entry['overfit_ratio'] = round(final['val_loss'] / final['train_loss'], 2)
        if 'exist_diag' in final:
            final_entry['exist_diag'] = final['exist_diag']
        result['final_epoch'] = final_entry

    # Epoch history
    if epochs:
        history = []
        for e in epochs:
            entry = {'epoch': e['epoch']}
            for key in ['train_loss', 'val_loss', 'f1', 'matched_rmse', 'matched_rmse_nm', 'gpu_mem_gb']:
                if key in e:
                    entry[key] = e[key]
            if 'train_loss' in e and 'val_loss' in e and e['train_loss'] > 0:
                entry['overfit_ratio'] = round(e['val_loss'] / e['train_loss'], 2)
            if 'exist_diag' in e:
                entry['exist_verdict'] = e['exist_diag']['verdict']
            history.append(entry)
        result['epoch_history'] = history

    # GPU peak memory summary
    gpu_mems = [e.get('gpu_mem_gb') for e in epochs if 'gpu_mem_gb' in e]
    if gpu_mems:
        result['gpu_peak_mem_gb'] = round(max(gpu_mems), 2)

    # Error and stderr tails
    if status in ('failed', 'timeout'):
        result['error_tail'] = log_data.get('error_tail', [])
    else:
        result['error_tail'] = []

    if stderr_data and stderr_data.get('stderr_tail'):
        result['stderr_tail'] = stderr_data['stderr_tail']
        result['stderr_classification'] = classify_stderr(stderr_data['stderr_tail'])
    else:
        result['stderr_tail'] = []

    if log_data.get('parse_warnings'):
        result['parse_warnings'] = log_data['parse_warnings']

    if 'error' in log_data:
        result['log_parse_error'] = log_data['error']

    return result


def write_pipeline_issue(repo_dir, source, severity, category, message):
    """Append a structured issue to pipeline_issues.json."""
    issues_path = os.path.join(repo_dir, 'pipeline_issues.json')
    existing = {'issues': []}
    if os.path.isfile(issues_path):
        try:
            with open(issues_path, 'r') as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = {'issues': []}

    existing['issues'].append({
        'timestamp': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'source': source,
        'severity': severity,
        'category': category,
        'message': message,
        'resolved': False,
    })

    with open(issues_path, 'w') as f:
        json.dump(existing, f, indent=2)


def _find_log_file(sbatch_template, job_id, slurm_log_dir, repo_dir,
                   experiment_id=None):
    """Search multiple candidate paths for a SLURM log file."""
    if not sbatch_template or not job_id:
        return None

    basename = os.path.basename(sbatch_template).replace('%j', str(job_id))
    candidates = []

    # 1. Direct SBATCH path
    direct = resolve_log_path(sbatch_template, job_id)
    if direct:
        candidates.append(direct)

    # 2. --slurm_log_dir override
    if slurm_log_dir:
        candidates.append(os.path.join(slurm_log_dir, basename))

    # 3. Repo logs/ directory
    candidates.append(os.path.join(repo_dir, 'logs', basename))

    # 4. Repo root
    candidates.append(os.path.join(repo_dir, basename))

    # Deduplicate
    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    for path in unique:
        if os.path.isfile(path):
            return path

    return unique[0] if unique else None


def main():
    parser = argparse.ArgumentParser(
        description='Extract training metrics from SLURM logs into compact JSON.')
    parser.add_argument('--script', required=True,
                        help='Path to the completed experiment script')
    parser.add_argument('--repo_dir', default=None,
                        help='Path to the repo directory (default: cwd)')
    parser.add_argument('--slurm_log_dir', default=None,
                        help='Override directory to search for SLURM logs')
    parser.add_argument('--problem_yaml', default=None,
                        help='Path to problem_definition.yaml for custom log format')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print JSON to stdout instead of writing file')
    args = parser.parse_args()

    repo_dir = args.repo_dir or os.getcwd()
    results_dir = os.path.join(repo_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Load custom log format if provided
    log_format = None
    yaml_path = args.problem_yaml
    if yaml_path is None:
        # Auto-detect problem_definition.yaml in standard locations
        for candidate in [
            os.path.join(repo_dir, 'problem', 'problem_definition.yaml'),
            os.path.join(repo_dir, 'problem_definition.yaml'),
        ]:
            if os.path.isfile(candidate):
                yaml_path = candidate
                break

    if yaml_path and os.path.isfile(yaml_path):
        try:
            log_format = load_log_format(yaml_path)
        except Exception as e:
            print(f'Warning: Could not load log format from {yaml_path}: {e}',
                  file=sys.stderr)
            print('Falling back to default patterns.', file=sys.stderr)

    if not os.path.isfile(args.script):
        print(f'Error: Script not found: {args.script}', file=sys.stderr)
        sys.exit(1)

    metadata, sbatch_output, sbatch_error = read_script_metadata(args.script)
    experiment_id = metadata.get('EXPERIMENT', 'UNKNOWN')
    job_id = metadata.get('SLURM_JOBID')

    if not job_id:
        print(f'Error: No #TASK_SLURM_JOBID found in {args.script}', file=sys.stderr)
        sys.exit(1)

    log_path = _find_log_file(sbatch_output, job_id, args.slurm_log_dir, repo_dir,
                              experiment_id=experiment_id)
    err_path = _find_log_file(sbatch_error, job_id, args.slurm_log_dir, repo_dir,
                              experiment_id=experiment_id)

    if log_path and os.path.isfile(log_path):
        log_data = parse_slurm_log(log_path, log_format=log_format)
    else:
        log_data = {
            'epochs': [], 'best_model_saves': [], 'error_tail': [],
            'raw_line_count': 0, 'timeout_detected': False,
            'error': f'Log file not found: {log_path}',
        }
        write_pipeline_issue(repo_dir, 'collect_results.py', 'error', 'log_missing',
                             f'SLURM log not found for {experiment_id} (job {job_id}).')

    stderr_data = parse_stderr_log(err_path)

    if 'FAILED' in metadata:
        m_exit = re.search(r'exit=(\d+)', metadata.get('FAILED', ''))
        if m_exit:
            metadata['exit_code'] = m_exit.group(1)
    elif 'COMPLETED' in metadata:
        metadata['exit_code'] = '0'

    results = build_results_json(metadata, log_data, log_path, stderr_data)

    safe_exp_id = re.sub(r'[^A-Za-z0-9_-]', '', experiment_id)
    safe_job_id = re.sub(r'[^0-9]', '', str(job_id))
    output_filename = f'{safe_exp_id}_{safe_job_id}.json'
    output_path = os.path.join(results_dir, output_filename)

    if args.dry_run:
        print(json.dumps(results, indent=2))
        print(f'\n(dry run -- would write to {output_path})', file=sys.stderr)
    else:
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Results written: {output_path}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
