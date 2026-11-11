#!/usr/bin/env python3
"""
Assemble CLAUDE.md from framework protocol parts + problem_definition.yaml.

This script reads the generic protocol components from framework/claude_protocol/
and the problem-specific configuration from problem/problem_definition.yaml,
then generates a complete CLAUDE.md file.

Usage:
    python framework/claude_protocol/assemble_claude_md.py
    python framework/claude_protocol/assemble_claude_md.py --problem problem/problem_definition.yaml
    python framework/claude_protocol/assemble_claude_md.py --output CLAUDE.md
"""

import argparse
import json
import os
import sys

# Use PyYAML if available, otherwise fall back to a simple parser
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def _simple_yaml_load(path):
    """Minimal YAML parser for when PyYAML is not installed.

    Handles the subset of YAML used by problem_definition.yaml:
    - Top-level keys
    - Nested dicts
    - Lists of dicts
    - Strings, numbers, booleans
    - Multi-line strings (| and >)
    - Comments (#)

    This is intentionally limited. Install PyYAML for full support.
    """
    import re

    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    # For the simple parser, we'll use a JSON intermediate.
    # Convert YAML-like structure to nested dicts by parsing indentation.
    lines = content.split('\n')
    result = {}
    stack = [(0, result)]  # (indent_level, current_dict)
    current_key = None
    multiline_mode = None  # None, '|', or '>'
    multiline_indent = 0
    multiline_buffer = []

    def _convert_value(s):
        s = s.strip()
        if s == '' or s == '~' or s == 'null':
            return None
        if s == 'true':
            return True
        if s == 'false':
            return False
        # Try int
        try:
            return int(s)
        except ValueError:
            pass
        # Try float
        try:
            return float(s)
        except ValueError:
            pass
        # Strip quotes
        if (s.startswith('"') and s.endswith('"')) or \
           (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        return s

    def _parse_inline_list(s):
        """Parse [a, b, c] inline list."""
        s = s.strip()
        if not (s.startswith('[') and s.endswith(']')):
            return None
        inner = s[1:-1].strip()
        if not inner:
            return []
        items = []
        # Simple split by comma, handling quoted strings
        current = ''
        in_quotes = False
        quote_char = None
        brace_depth = 0
        for ch in inner:
            if ch in ('"', "'") and brace_depth == 0:
                if not in_quotes:
                    in_quotes = True
                    quote_char = ch
                elif ch == quote_char:
                    in_quotes = False
                current += ch
            elif ch == '{':
                brace_depth += 1
                current += ch
            elif ch == '}':
                brace_depth -= 1
                current += ch
            elif ch == ',' and not in_quotes and brace_depth == 0:
                items.append(_convert_value(current))
                current = ''
            else:
                current += ch
        if current.strip():
            items.append(_convert_value(current))
        return items

    def _parse_inline_dict(s):
        """Parse {key: val, key: val} inline dict."""
        s = s.strip()
        if not (s.startswith('{') and s.endswith('}')):
            return None
        inner = s[1:-1].strip()
        if not inner:
            return {}
        result = {}
        # Split by comma at top level
        parts = []
        current = ''
        depth = 0
        in_quotes = False
        quote_char = None
        for ch in inner:
            if ch in ('"', "'"):
                if not in_quotes:
                    in_quotes = True
                    quote_char = ch
                elif ch == quote_char:
                    in_quotes = False
                current += ch
            elif ch in ('{', '['):
                depth += 1
                current += ch
            elif ch in ('}', ']'):
                depth -= 1
                current += ch
            elif ch == ',' and depth == 0 and not in_quotes:
                parts.append(current.strip())
                current = ''
            else:
                current += ch
        if current.strip():
            parts.append(current.strip())

        for part in parts:
            if ':' in part:
                k, v = part.split(':', 1)
                k = k.strip().strip('"').strip("'")
                v = v.strip()
                # Check if value is itself a list or dict
                if v.startswith('['):
                    result[k] = _parse_inline_list(v)
                elif v.startswith('{'):
                    result[k] = _parse_inline_dict(v)
                else:
                    result[k] = _convert_value(v)
        return result

    def _flush_multiline():
        nonlocal multiline_mode, multiline_buffer, current_key
        if multiline_mode and current_key:
            # Find the target dict
            _, target = stack[-1]
            if multiline_mode == '|':
                text = '\n'.join(multiline_buffer)
            else:  # '>'
                text = ' '.join(multiline_buffer)
            if isinstance(target, dict):
                target[current_key] = text + '\n'
            multiline_mode = None
            multiline_buffer = []

    for line in lines:
        stripped = line.lstrip()

        # Skip pure comment lines
        if stripped.startswith('#') and multiline_mode is None:
            continue

        # Handle multiline strings
        if multiline_mode is not None:
            indent = len(line) - len(line.lstrip())
            if indent > multiline_indent and stripped:
                multiline_buffer.append(stripped)
                continue
            elif not stripped:
                multiline_buffer.append('')
                continue
            else:
                _flush_multiline()
                # Fall through to process this line normally

        if not stripped:
            continue

        # Calculate indent
        indent = len(line) - len(line.lstrip())

        # Remove inline comments (but not inside strings)
        comment_pos = -1
        in_str = False
        str_char = None
        for i, ch in enumerate(stripped):
            if ch in ('"', "'"):
                if not in_str:
                    in_str = True
                    str_char = ch
                elif ch == str_char:
                    in_str = False
            elif ch == '#' and not in_str:
                comment_pos = i
                break
        if comment_pos > 0:
            stripped = stripped[:comment_pos].rstrip()

        # List item
        if stripped.startswith('- '):
            item_content = stripped[2:].strip()

            # Find the parent list
            while len(stack) > 1 and stack[-1][0] >= indent:
                stack.pop()

            _, parent = stack[-1]
            if isinstance(parent, dict) and current_key:
                if current_key not in parent:
                    parent[current_key] = []
                target_list = parent[current_key]
                if not isinstance(target_list, list):
                    target_list = [target_list]
                    parent[current_key] = target_list

                # Check if inline dict
                if item_content.startswith('{'):
                    d = _parse_inline_dict(item_content)
                    if d is not None:
                        target_list.append(d)
                    else:
                        target_list.append(_convert_value(item_content))
                elif ':' in item_content and not item_content.startswith('"'):
                    # key: value item in list
                    k, v = item_content.split(':', 1)
                    k = k.strip().strip('"').strip("'")
                    v = v.strip()
                    if v.startswith('['):
                        new_item = {k: _parse_inline_list(v)}
                    elif v.startswith('{'):
                        new_item = {k: _parse_inline_dict(v)}
                    elif v:
                        new_item = {k: _convert_value(v)}
                    else:
                        new_item = {k: None}
                    target_list.append(new_item)
                    stack.append((indent + 2, new_item))
                    current_key = k
                else:
                    target_list.append(_convert_value(item_content))
            continue

        # Key: value pair
        if ':' in stripped:
            colon_pos = stripped.index(':')
            key = stripped[:colon_pos].strip().strip('"').strip("'")
            value = stripped[colon_pos + 1:].strip()

            # Pop stack to correct indent level
            while len(stack) > 1 and stack[-1][0] >= indent:
                stack.pop()

            _, parent = stack[-1]
            if not isinstance(parent, dict):
                continue

            current_key = key

            if value == '' or value is None:
                # Nested dict or list (determined by next line)
                parent[key] = {}
                stack.append((indent, parent[key]))
            elif value == '|' or value == '>':
                multiline_mode = value
                multiline_indent = indent
                multiline_buffer = []
            elif value.startswith('['):
                parent[key] = _parse_inline_list(value)
            elif value.startswith('{'):
                d = _parse_inline_dict(value)
                parent[key] = d if d is not None else _convert_value(value)
            else:
                parent[key] = _convert_value(value)

    _flush_multiline()
    return result


def load_yaml(path):
    """Load YAML file, using PyYAML if available."""
    if HAS_YAML:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    else:
        return _simple_yaml_load(path)


def load_protocol_part(framework_dir, filename):
    """Load a protocol markdown file."""
    path = os.path.join(framework_dir, 'claude_protocol', filename)
    if not os.path.isfile(path):
        print(f"Warning: Protocol part not found: {path}", file=sys.stderr)
        return ""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def build_project_overview(config):
    """Build the Project Overview section from problem config."""
    project = config.get('project', {})
    name = project.get('name', 'Untitled Project')
    description = project.get('description', '').strip()
    branch = project.get('branch', 'main')

    return f"""## Project Overview

**Goal**: {description}

**Branch**: `{branch}`"""


def build_milestone_table(config):
    """Build the Milestone Metric Thresholds table."""
    milestones = config.get('milestones', [])
    if not milestones:
        return ""

    lines = [
        "### Milestone Metric Thresholds",
        "",
        "| Milestone | Metric | Threshold | Must Pass? |",
        "|-----------|--------|-----------|------------|",
    ]
    for ms in milestones:
        ms_id = ms.get('id', '?')
        for metric in ms.get('metrics', []):
            name = metric.get('metric', '?')
            threshold = metric.get('threshold', '?')
            required = metric.get('required', True)
            must_pass = "YES" if required else "NO (stretch)"
            lines.append(f"| {ms_id} | {name} | {threshold} | {must_pass} |")

    return '\n'.join(lines)


def build_metric_extraction_rows(config):
    """Build problem-specific metric extraction rows for the decision table."""
    milestones = config.get('milestones', [])
    rows = []
    seen_metrics = set()

    for ms in milestones:
        for metric in ms.get('metrics', []):
            name = metric.get('metric', '')
            if name in seen_metrics:
                continue
            seen_metrics.add(name)

            # Map common metric names to JSON paths
            path_map = {
                'f1': 'best_epoch.f1',
                'recall': 'best_epoch.recall',
                'precision': 'best_epoch.precision',
                'overfit_ratio': 'final_epoch.overfit_ratio',
                'matched_rmse': 'best_epoch.matched_rmse',
                'matched_rmse_nm': 'best_epoch.matched_rmse_nm',
                'accuracy': 'best_epoch.accuracy',
                'iou': 'best_epoch.iou',
                'dice': 'best_epoch.dice',
                'mse': 'best_epoch.mse',
                'rmse': 'best_epoch.rmse',
                'r2': 'best_epoch.r2',
                'map': 'best_epoch.map',
            }
            json_path = path_map.get(name, f'best_epoch.{name}')

            desc_map = {
                'f1': 'Detection F1 score',
                'recall': 'Detection completeness',
                'precision': 'Detection precision',
                'overfit_ratio': 'Generalization health',
                'matched_rmse': 'Localization accuracy',
                'matched_rmse_nm': 'Localization accuracy (nm)',
                'accuracy': 'Classification accuracy',
                'iou': 'Segmentation IoU',
                'dice': 'Segmentation Dice score',
                'mse': 'Mean squared error',
                'rmse': 'Root mean squared error',
                'r2': 'R-squared coefficient',
                'map': 'Mean average precision',
            }
            description = desc_map.get(name, name)

            rows.append(f"| {name} | `{json_path}` | {description} |")

    return rows


def build_hyperparameter_bounds(config):
    """Build the hyperparameter bounds table."""
    bounds = config.get('hyperparameter_bounds', {})
    if not bounds:
        return ""

    lines = [
        "**d) Hyperparameter Bounds** — agent can adjust within these bounds without approval:",
        "",
        "| Parameter | Min | Max | Step |",
        "|-----------|-----|-----|------|",
    ]
    for param, spec in bounds.items():
        min_val = spec.get('min', '?')
        max_val = spec.get('max', '?')
        step = spec.get('step', '?')
        lines.append(f"| {param} | {min_val} | {max_val} | {step} |")

    return '\n'.join(lines)


def build_critical_files_table(config):
    """Build the Critical Files table."""
    files = config.get('critical_files', [])

    # Always include framework scripts
    framework_files = [
        {"file": "scripts/generate_slurm_script.py", "purpose": "SLURM script generator", "when": "When changing HPC config"},
    ]

    all_files = files + framework_files

    lines = [
        "## Critical Files",
        "",
        "| File | Purpose | When to Edit |",
        "|------|---------|--------------|",
    ]
    for f in all_files:
        lines.append(f"| `{f['file']}` | {f['purpose']} | {f['when']} |")

    return '\n'.join(lines)


def build_problem_analysis_section(config):
    """Build the Problem Analysis section from the verified analysis in YAML."""
    analysis = config.get('problem_analysis', {})
    if not analysis:
        return ""

    # Check if any field has content (not just empty strings)
    has_content = any(
        v and str(v).strip()
        for v in analysis.values()
        if isinstance(v, str)
    )
    if not has_content:
        return ""

    sections = ["## Problem Analysis (verified by researcher)", ""]

    field_labels = {
        'what_is_measured': 'What is being measured/detected',
        'what_makes_it_hard': 'What makes this problem hard',
        'key_inductive_biases': 'Key inductive biases the model needs',
        'ideal_training_data': 'What ideal training data contains',
        'approach_summary': 'Approach summary',
    }

    for key, label in field_labels.items():
        value = analysis.get(key, '')
        if value and str(value).strip():
            sections.append(f"**{label}**: {str(value).strip()}")
            sections.append("")

    return '\n'.join(sections)


def build_architecture_section(config):
    """Build the Architecture Summary section."""
    model = config.get('model', {})
    notes = model.get('architecture_notes', '')
    losses = model.get('loss_components', [])

    sections = []

    if notes:
        sections.append("## Architecture Summary")
        sections.append("")
        sections.append("```")
        sections.append(notes.strip())
        sections.append("```")

    if losses:
        sections.append("")
        sections.append("## Loss Components")
        sections.append("")
        sections.append("| Loss | Weight | Purpose |")
        sections.append("|------|--------|---------|")
        for loss in losses:
            sections.append(f"| {loss['name']} | {loss['weight_name']} | {loss['purpose']} |")

    return '\n'.join(sections)


def build_quality_gates(config, template):
    """Fill in the quality gates template with problem-specific values."""
    model = config.get('model', {})
    model_file = model.get('file', 'model.py')
    smoke_cmd = model.get('smoke_test_command', f'python {model_file} --num_epochs 1 --batch_size 4')

    # Extract args from smoke test command
    parts = smoke_cmd.split()
    # Find args after the model file
    smoke_args = ''
    for i, p in enumerate(parts):
        if p.endswith('.py') and i > 0:
            smoke_args = ' '.join(parts[i + 1:])
            break
    if not smoke_args:
        smoke_args = '--num_epochs 1 --batch_size 4'

    result = template.replace('{{MODEL_FILE}}', model_file)
    result = result.replace('{{SMOKE_TEST_ARGS}}', smoke_args)
    return result


def assemble_claude_md(config, framework_dir):
    """Assemble the complete CLAUDE.md from parts and config."""
    project = config.get('project', {})
    name = project.get('name', 'Untitled Project')

    # Load protocol parts
    base = load_protocol_part(framework_dir, 'base_protocol.md')
    decision_tables = load_protocol_part(framework_dir, 'decision_tables.md')
    quality_gates_template = load_protocol_part(framework_dir, 'quality_gates.md')
    slurm_workflow = load_protocol_part(framework_dir, 'slurm_workflow.md')
    gpu_monitoring = load_protocol_part(framework_dir, 'gpu_monitoring.md')

    # Build problem-specific sections
    overview = build_project_overview(config)
    problem_analysis = build_problem_analysis_section(config)
    milestones = build_milestone_table(config)
    hp_bounds = build_hyperparameter_bounds(config)
    critical_files = build_critical_files_table(config)
    architecture = build_architecture_section(config)
    quality_gates = build_quality_gates(config, quality_gates_template)
    domain_notes = config.get('domain_notes', '').strip()

    # Add problem-specific metric rows to decision table
    extra_metric_rows = build_metric_extraction_rows(config)
    if extra_metric_rows:
        # Insert after the base metrics in the decision table
        insert_marker = "| Error Tail |"
        if insert_marker in decision_tables:
            parts = decision_tables.split(insert_marker)
            error_tail_line = insert_marker + parts[1].split('\n')[0]
            remaining = '\n'.join(parts[1].split('\n')[1:])
            metric_rows = '\n'.join(extra_metric_rows)
            decision_tables = parts[0] + metric_rows + '\n' + error_tail_line + '\n' + remaining

    # Assemble the full document
    sections = [
        f"# CLAUDE.md - {name}",
        "",
        f"> **Agent Instructions**: This file is the executable research protocol for **Claude Code** (the LLM implementation agent). It defines the complete autonomous workflow for developing a deep learning system. Core rules, decision tables, and operating procedures are here.",
        "",
        "---",
        "",
        overview,
        "",
    ]

    # Include Problem Analysis if present (gives downstream agents deep understanding)
    if problem_analysis:
        sections.extend([problem_analysis, ""])

    sections.extend([
        "---",
        "",
        base,
        "",
        decision_tables,
        "",
        milestones,
        "",
        hp_bounds,
        "",
        slurm_workflow,
        "",
        gpu_monitoring,
        "",
        "---",
        "",
        critical_files,
        "",
        architecture,
        "",
        quality_gates,
        "",
        "## Known Issues",
        "",
        "| Severity | Issue | Key Detail |",
        "|----------|-------|------------|",
        "| *(populated during experiment campaign)* | | |",
        "",
        "---",
        "",
    ])

    if domain_notes:
        sections.append(domain_notes)
        sections.append("")

    return '\n'.join(sections)


def generate_experiments_json(config):
    """Generate experiments-plan.json from problem_definition.yaml."""
    project = config.get('project', {})
    experiments = config.get('experiments', [])
    milestones = config.get('milestones', [])

    # Convert milestones to JSON format
    json_milestones = []
    for ms in milestones:
        json_ms = {
            "id": ms["id"],
            "title": ms["title"],
            "metrics": []
        }
        for metric in ms.get("metrics", []):
            json_metric = {
                "metric": metric["metric"],
                "threshold": metric["threshold"]
            }
            json_ms["metrics"].append(json_metric)
        json_milestones.append(json_ms)

    # Convert experiments to JSON format
    json_experiments = []
    for exp in experiments:
        json_exp = {
            "id": exp["id"],
            "title": exp["title"],
            "description": exp.get("description", ""),
            "priority": exp["priority"],
            "passes": False,
            "status": "approved",
            "dependencies": exp.get("dependencies", []),
            "milestone": exp.get("milestone", ""),
        }

        # Acceptance criteria
        ac = exp.get("acceptance_criteria", [])
        if ac:
            json_exp["acceptanceCriteria"] = ac

        # Metric threshold
        mt = exp.get("metric_threshold")
        if mt:
            json_exp["metricThreshold"] = mt

        # Config
        cfg = exp.get("config")
        if cfg:
            json_exp["config"] = cfg

        # Task type
        tt = exp.get("task_type")
        if tt:
            json_exp["taskType"] = tt

        # Per-experiment model file (optional override of project default)
        mf = exp.get("model_file")
        if mf:
            json_exp["model_file"] = mf

        json_experiments.append(json_exp)

    return {
        "project": project.get("name", "Untitled"),
        "description": project.get("description", "").strip(),
        "milestones": json_milestones,
        "experiments": json_experiments,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Assemble CLAUDE.md from framework protocol + problem definition')
    parser.add_argument('--problem', default='problem/problem_definition.yaml',
                        help='Path to problem_definition.yaml')
    parser.add_argument('--framework_dir', default=None,
                        help='Path to framework/ directory (auto-detected if omitted)')
    parser.add_argument('--output', default='CLAUDE.md',
                        help='Output path for assembled CLAUDE.md')
    parser.add_argument('--experiments_json', default=None,
                        help='Also generate experiments-plan.json at this path')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print to stdout instead of writing files')
    args = parser.parse_args()

    # Auto-detect framework_dir
    if args.framework_dir:
        framework_dir = args.framework_dir
    else:
        # Try relative to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        framework_dir = os.path.dirname(script_dir)
        if not os.path.isdir(os.path.join(framework_dir, 'claude_protocol')):
            # Try relative to cwd
            framework_dir = 'framework'

    # Load problem definition
    if not os.path.isfile(args.problem):
        print(f"Error: Problem definition not found: {args.problem}", file=sys.stderr)
        sys.exit(1)

    config = load_yaml(args.problem)

    # Assemble CLAUDE.md
    claude_md = assemble_claude_md(config, framework_dir)

    if args.dry_run:
        print(claude_md)
        print(f"\n--- (dry run, would write to {args.output}) ---", file=sys.stderr)
    else:
        with open(args.output, 'w', encoding='utf-8', newline='\n') as f:
            f.write(claude_md)
        print(f"Generated: {args.output}")

    # Optionally generate experiments-plan.json
    if args.experiments_json:
        experiments = generate_experiments_json(config)
        if args.dry_run:
            print(json.dumps(experiments, indent=2))
            print(f"\n--- (dry run, would write to {args.experiments_json}) ---",
                  file=sys.stderr)
        else:
            with open(args.experiments_json, 'w', encoding='utf-8', newline='\n') as f:
                json.dump(experiments, f, indent=2)
                f.write('\n')
            print(f"Generated: {args.experiments_json}")


if __name__ == '__main__':
    main()
