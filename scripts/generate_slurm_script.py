#!/usr/bin/env python3
"""
Generate experiment-specific SLURM scripts from the experiment plan JSON.

Usage:
    python scripts/generate_slurm_script.py experiments-plan.json --exp_id EXP-001

Output:
    scripts/exp-001_<title_slug>.sh
"""

import argparse
import json
import os
import re
import shlex
import sys

try:
    import yaml as _yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


# -- Default configuration --

_DEFAULT_CLI_MAP = {
    "batch_size": "--batch_size",
    "num_epochs": "--num_epochs",
    "learning_rate": "--learning_rate",
    "dropout": "--dropout",
}

_DEFAULT_MODEL_FILE = "problem/model.py"

_DEFAULT_SLURM_CONFIG = {
    "partition": "",          # "" = cluster default partition
    "short_partition": "",    # optional: used when partition is "" and walltime is short
    "long_partition": "",     # optional: used when partition is "" and walltime is long
    "short_partition_max_hours": 4,
    "qos": "",                # "" = no QoS line
    "time_limit": "0-12:00:00",
    "gpu_type": "",           # "" = any GPU type
    "gpu_count": 1,
    "gpu_constraint": "",
    "mem": "32G",
    "cores": 8,
    "output_base": "logs",
    "env_setup": "",
}


def _parse_time_limit_hours(time_limit):
    """Parse SLURM time limit string (d-hh:mm:ss or hh:mm:ss) to total hours."""
    try:
        parts = time_limit.split('-')
        if len(parts) == 2:
            days = int(parts[0])
            hms = parts[1]
        else:
            days = 0
            hms = parts[0]
        hms_parts = hms.split(':')
        if len(hms_parts) == 3:
            h, m, s = [int(x) for x in hms_parts]
        elif len(hms_parts) == 2:
            # SLURM interprets 2-part as mm:ss (not hh:mm)
            m, s = [int(x) for x in hms_parts]
            h = 0
        else:
            raise ValueError(f"unexpected HMS format: {hms}")
        return days * 24 + h + m / 60 + s / 3600
    except (ValueError, IndexError):
        print(f"Warning: Could not parse time_limit '{time_limit}', "
              f"treating it as a long job.", file=sys.stderr)
        return 999  # treated as a long job


def auto_select_partition(time_limit, explicit_partition,
                          short_partition="", long_partition="",
                          short_max_hours=4):
    """Select the partition for a job.

    If explicit_partition is non-empty, it is returned as-is. Otherwise the
    optional, user-configured short/long partitions are used: short_partition
    when the walltime is below short_max_hours, long_partition otherwise.
    Returns "" when nothing is configured (the cluster default partition is used).
    """
    if explicit_partition:
        return explicit_partition
    total_hours = _parse_time_limit_hours(time_limit)
    return short_partition if total_hours < short_max_hours else long_partition


def load_problem_config(yaml_path):
    """Load model file, CLI map, and SLURM config from problem_definition.yaml."""
    if _HAS_YAML:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = _yaml.safe_load(f)
    else:
        # Fallback: try the assembler's simple parser
        assembler_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'framework', 'claude_protocol', 'assemble_claude_md.py')
        if os.path.isfile(assembler_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location('assembler', assembler_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            config = mod.load_yaml(yaml_path)
        else:
            raise ImportError("PyYAML not installed and assembler fallback not found.")

    result = {
        'model_file': config.get('model', {}).get('file', _DEFAULT_MODEL_FILE),
        'cli_map': config.get('cli_map', _DEFAULT_CLI_MAP),
        'slurm': {**_DEFAULT_SLURM_CONFIG, **config.get('slurm', {})},
    }
    return result


def slugify(title: str) -> str:
    """Convert experiment title to filesystem-safe slug."""
    slug = title.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug[:60]


def find_experiment(experiments: list, exp_id: str) -> dict:
    """Find an experiment by ID."""
    for exp in experiments:
        if exp["id"] == exp_id:
            return exp
    return None


def build_config_overrides(exp: dict, cli_map: dict = None) -> str:
    """Build CLI argument overrides from experiment config.

    Args:
        exp: Experiment dict from experiments-plan.json.
        cli_map: Mapping from config keys to CLI flags.
                 If None, uses the default map.
    """
    config = exp.get("config", {})
    if not config:
        return "", ""

    if cli_map is None:
        cli_map = _DEFAULT_CLI_MAP

    args = []
    for key, value in config.items():
        if key in cli_map:
            args.append(f"{cli_map[key]} {shlex.quote(str(value))}")

    unmapped = {k: v for k, v in config.items() if k not in cli_map}
    comment = ""
    if unmapped:
        comment = "\n# Experiment-specific config (apply manually in code):\n"
        for k, v in unmapped.items():
            safe_v = str(v).replace('\n', '\\n').replace('\r', '\\r')
            comment += f"#   {k} = {safe_v}\n"

    return " ".join(args), comment


def generate_script(plan: dict, exp_id: str, output_dir: str = "scripts",
                    model_file: str = None, config: dict = None,
                    cli_map: dict = None) -> str:
    """Generate a SLURM script for the given experiment.

    Args:
        plan: The experiment plan JSON dict
        exp_id: Experiment ID (e.g., "EXP-001")
        output_dir: Output directory for scripts
        model_file: Override model file to run
        config: Optional SLURM config overrides (partition, gpu_type, etc.)
        cli_map: Optional CLI argument mapping from problem_definition.yaml
    """
    exp = find_experiment(plan["experiments"], exp_id)
    if exp is None:
        print(f"Error: Experiment {exp_id} not found in plan.", file=sys.stderr)
        sys.exit(1)

    config = config or {}

    exp_num = exp_id.replace("EXP-", "")
    slug = slugify(exp["title"])
    filename = f"exp-{exp_num}_{slug}.sh"
    filepath = os.path.join(output_dir, filename)

    cli_args, config_comment = build_config_overrides(exp, cli_map=cli_map)

    safe_title = re.sub(r'[^\w\s\-.,()/:]+', '', exp.get("title", "unknown"))
    safe_title = safe_title.replace('\n', ' ').replace('\r', '')[:120]

    if model_file is None:
        model_file = exp.get("model_file")
    if model_file is None:
        model_file = _DEFAULT_MODEL_FILE

    # SLURM configuration with sensible defaults
    time_limit = config.get("time_limit", "0-12:00:00")
    gpu_type = config.get("gpu_type", "")
    gpu_count = config.get("gpu_count", 1)
    mem = config.get("mem", "32G")
    cores = config.get("cores", 8)
    output_base = config.get("output_base", "logs")

    # New fields for direct submission
    qos = config.get("qos", "")
    gpu_constraint = config.get("gpu_constraint", "")
    env_setup = config.get("env_setup", "").strip()

    # Partition: explicit value, else optional short/long auto-select, else cluster default
    partition = auto_select_partition(
        time_limit, config.get("partition", ""),
        config.get("short_partition", ""), config.get("long_partition", ""),
        config.get("short_partition_max_hours", 4))

    # Build conditional parts for template (site-specific lines only when set)
    partition_line = f"#SBATCH -p {partition}\n" if partition else ""
    qos_line = f"#SBATCH -q {qos}\n" if qos else ""
    gpu_spec = f"{gpu_type}:{gpu_count}" if gpu_type else f"{gpu_count}"
    constraint_line = f"#SBATCH -C {gpu_constraint}\n" if gpu_constraint else ""
    env_block = env_setup if env_setup else (
        "# WARNING: No env_setup in problem_definition.yaml\n"
        "# With --export=NONE, Python will not be available"
    )

    python_cmd = f"python {model_file}"
    if cli_args:
        python_cmd += f" {cli_args}"

    task_epochs = int(exp.get('config', {}).get('num_epochs', 40))

    script = f"""#!/bin/bash
{partition_line}{qos_line}#SBATCH -N 1
#SBATCH -c {cores}
#SBATCH -t {time_limit}
#SBATCH -o {output_base}/{exp_id}/slurm.%j.out
#SBATCH -e {output_base}/{exp_id}/slurm.%j.err
#SBATCH --export=NONE
#SBATCH -G {gpu_spec}
{constraint_line}#SBATCH --mem={mem}

#TASK_PRIORITY {int(exp['priority'])}
#TASK_EXPERIMENT {exp_id}
#TASK_DESCRIPTION {safe_title}
#TASK_EPOCHS {task_epochs}

# Node diagnostics
echo hostname: $(hostname)
echo    nproc: $(nproc)
echo     free: $(free -h)

# Load environment
{env_block}

# cd to repo directory
cd $SLURM_SUBMIT_DIR

set -x
echo STARTED: $(date)

# Create output directory
mkdir -p {output_base}/{exp_id}

{config_comment}
# Run experiment: {exp_id} - {safe_title}
{python_cmd}
PYTHON_EXIT=$?
echo "PYTHON_EXIT_CODE=$PYTHON_EXIT"

echo FINISHED: $(date)
exit $PYTHON_EXIT
"""

    os.makedirs(output_dir, exist_ok=True)
    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)

    if not env_setup:
        print(f"Warning: slurm.env_setup is empty. With --export=NONE, "
              f"the job will have no Python environment.", file=sys.stderr)

    print(f"Generated: {filepath}")
    return filepath


def main():
    parser = argparse.ArgumentParser(
        description="Generate experiment-specific SLURM scripts"
    )
    parser.add_argument(
        "plan_json",
        help="Path to experiments-plan.json",
    )
    parser.add_argument(
        "--exp_id",
        required=True,
        help="Experiment ID (e.g., EXP-001)",
    )
    parser.add_argument(
        "--output_dir",
        default="scripts",
        help="Output directory for SLURM scripts (default: scripts/)",
    )
    parser.add_argument(
        "--model_file",
        default=None,
        help="Model Python file to run (default: from YAML or problem/model.py)",
    )
    parser.add_argument(
        "--problem_yaml",
        default=None,
        help="Path to problem_definition.yaml for model file, CLI map, and SLURM config",
    )
    args = parser.parse_args()

    with open(args.plan_json, "r", encoding="utf-8") as f:
        plan = json.load(f)

    # Load config from YAML if provided or auto-detected
    model_file = args.model_file
    cli_map = None
    slurm_config = None

    yaml_path = args.problem_yaml
    if yaml_path is None:
        # Auto-detect
        for candidate in ['problem/problem_definition.yaml', 'problem_definition.yaml']:
            if os.path.isfile(candidate):
                yaml_path = candidate
                break

    if yaml_path and os.path.isfile(yaml_path):
        try:
            problem_config = load_problem_config(yaml_path)
            if model_file is None:
                model_file = problem_config['model_file']
            cli_map = problem_config['cli_map']
            slurm_config = problem_config['slurm']
        except Exception as e:
            print(f"Warning: Could not load {yaml_path}: {e}", file=sys.stderr)

    generate_script(plan, args.exp_id, args.output_dir, model_file,
                    config=slurm_config, cli_map=cli_map)


if __name__ == "__main__":
    main()
