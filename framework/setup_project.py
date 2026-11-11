#!/usr/bin/env python3
"""
Interactive setup wizard for the LLM-Autonomous ML Framework.

Creates a problem_definition.yaml, generates CLAUDE.md and experiments-plan.json,
and copies the appropriate model template.

Usage:
    python framework/setup_project.py
    python framework/setup_project.py --non-interactive --name "My Project" --type segmentation
"""

import argparse
import json
import os
import shutil
import sys


# -- Problem type definitions --

PROBLEM_TYPES = {
    'segmentation': {
        'description': 'Pixel-level labeling (e.g., cell segmentation, tissue regions)',
        'template': 'segmentation.py',
        'default_metrics': [
            {'metric': 'f1', 'threshold': '>0.70', 'required': True},
            {'metric': 'recall', 'threshold': '>0.80', 'required': True},
        ],
        'milestones': [
            {
                'id': 'MS-001', 'title': 'Segmentation Quality',
                'metrics': [
                    {'metric': 'f1', 'threshold': '>0.70', 'required': True},
                    {'metric': 'recall', 'threshold': '>0.80', 'required': True},
                ],
            },
            {
                'id': 'MS-002', 'title': 'Generalization',
                'metrics': [{'metric': 'overfit_ratio', 'threshold': '<3.0', 'required': True}],
            },
        ],
    },
    'detection': {
        'description': 'Object detection (e.g., cell counting, particle finding)',
        'template': 'detection.py',
        'default_metrics': [
            {'metric': 'f1', 'threshold': '>0.70', 'required': True},
            {'metric': 'recall', 'threshold': '>0.80', 'required': True},
        ],
        'milestones': [
            {
                'id': 'MS-001', 'title': 'Detection Quality',
                'metrics': [
                    {'metric': 'f1', 'threshold': '>0.70', 'required': True},
                    {'metric': 'recall', 'threshold': '>0.80', 'required': True},
                ],
            },
            {
                'id': 'MS-002', 'title': 'Generalization',
                'metrics': [{'metric': 'overfit_ratio', 'threshold': '<3.0', 'required': True}],
            },
        ],
    },
    'classification': {
        'description': 'Image classification (e.g., phenotype, disease state)',
        'template': 'classification.py',
        'default_metrics': [
            {'metric': 'f1', 'threshold': '>0.80', 'required': True},
        ],
        'milestones': [
            {
                'id': 'MS-001', 'title': 'Classification Accuracy',
                'metrics': [
                    {'metric': 'f1', 'threshold': '>0.80', 'required': True},
                ],
            },
            {
                'id': 'MS-002', 'title': 'Generalization',
                'metrics': [{'metric': 'overfit_ratio', 'threshold': '<3.0', 'required': True}],
            },
        ],
    },
    'regression': {
        'description': 'Continuous value prediction (e.g., concentration, intensity)',
        'template': 'regression.py',
        'default_metrics': [
            {'metric': 'rmse', 'threshold': '<0.10', 'required': True},
        ],
        'milestones': [
            {
                'id': 'MS-001', 'title': 'Prediction Accuracy',
                'metrics': [
                    {'metric': 'rmse', 'threshold': '<0.10', 'required': True},
                ],
            },
            {
                'id': 'MS-002', 'title': 'Generalization',
                'metrics': [{'metric': 'overfit_ratio', 'threshold': '<3.0', 'required': True}],
            },
        ],
    },
}

# Default experiments for any problem type
DEFAULT_EXPERIMENTS = [
    {
        'id': 'EXP-001',
        'title': 'Baseline Training',
        'description': 'Train the model with default hyperparameters. Establish baseline metrics.',
        'priority': 1,
        'milestone': 'MS-001',
        'dependencies': [],
        'acceptance_criteria': [
            'Model trains without errors for configured epochs',
            'All metrics are computed and logged',
            'Results JSON is generated with complete epoch history',
        ],
        'config': {'batch_size': 32, 'num_epochs': 40, 'learning_rate': 0.0001},
    },
    {
        'id': 'EXP-002',
        'title': 'Learning Rate Sweep',
        'description': 'Evaluate learning rates from 1e-5 to 1e-3.',
        'priority': 2,
        'milestone': 'MS-001',
        'dependencies': ['EXP-001'],
        'acceptance_criteria': [
            'At least 3 learning rates evaluated',
            'Best LR identified by val_loss',
        ],
        'config': {'batch_size': 32, 'num_epochs': 40, 'learning_rate': 0.0001},
    },
    {
        'id': 'EXP-003',
        'title': 'Regularization',
        'description': 'Add dropout to reduce overfitting. Target overfit ratio < 3.0.',
        'priority': 3,
        'milestone': 'MS-002',
        'dependencies': ['EXP-001'],
        'acceptance_criteria': [
            'Overfit ratio < 3.0',
            'No significant regression in primary metric',
        ],
        'config': {'batch_size': 32, 'num_epochs': 40, 'learning_rate': 0.0001, 'dropout': 0.1},
    },
    {
        'id': 'EXP-004',
        'title': 'Final Evaluation',
        'description': 'Run the best model on the test set. Compare against baselines.',
        'priority': 4,
        'milestone': 'MS-001',
        'dependencies': ['EXP-002', 'EXP-003'],
        'task_type': 'analysis',
        'acceptance_criteria': [
            'Test set metrics computed',
            'All milestone thresholds assessed',
        ],
    },
]

# Default log format that all templates use
DEFAULT_LOG_FORMAT = {
    'epoch_pattern': r'Epoch\s+(\d+)(?:\s+\[[^\]]+\])?\s*:\s*$',
    'best_model_pattern': r'Saved best model:\s*(\S+),\s*val_loss:\s*([\d.]+)',
    'metrics': [
        {
            'name': 'train_loss',
            'pattern': r'Train Loss:\s*{{N}}\s*\(MSE:\s*{{N}}\)',
            'fields': ['train_loss', 'train_mse'],
        },
        {
            'name': 'val_loss',
            'pattern': r'Val Loss:\s*{{N}}\s*\(MSE:\s*{{N}}\)',
            'fields': ['val_loss', 'val_mse'],
        },
        {
            'name': 'task_metrics',
            'pattern': r'\[TASK\]\s*Precision:\s*{{N}},\s*Recall:\s*{{N}},\s*F1:\s*{{N}},\s*RMSE:\s*{{N}}',
            'fields': ['precision', 'recall', 'f1', 'matched_rmse'],
        },
        {
            'name': 'lr_grad',
            'pattern': r'LR:\s*{{N}},\s*GradNorm:\s*{{N}}',
            'fields': ['lr', 'grad_norm'],
        },
    ],
}

DEFAULT_HP_BOUNDS = {
    'learning_rate': {'min': 1e-6, 'max': 1e-3, 'step': '10x'},
    'batch_size': {'min': 4, 'max': 64, 'step': '2x'},
    'dropout': {'min': 0.0, 'max': 0.5, 'step': 0.05},
    'num_epochs': {'min': 10, 'max': 80, 'step': 10},
}

DEFAULT_CLI_MAP = {
    'batch_size': '--batch_size',
    'num_epochs': '--num_epochs',
    'learning_rate': '--learning_rate',
    'dropout': '--dropout',
}


def prompt_user(question, default=None, choices=None):
    """Prompt the user for input with optional default and choices."""
    if choices:
        choice_str = '/'.join(choices)
        prompt = f"{question} [{choice_str}]"
    elif default is not None:
        prompt = f"{question} [{default}]"
    else:
        prompt = question

    while True:
        answer = input(f"{prompt}: ").strip()
        if not answer and default is not None:
            return default
        if choices and answer not in choices:
            print(f"  Please choose one of: {', '.join(choices)}")
            continue
        if answer:
            return answer
        print("  Please provide an answer.")


def generate_yaml(config):
    """Generate problem_definition.yaml content from config dict."""
    lines = []
    lines.append("# ============================================================================")
    lines.append(f"# Problem Definition — {config['name']}")
    lines.append("# ============================================================================")
    lines.append("# Generated by framework/setup_project.py")
    lines.append("# Customize this file for your specific problem.")
    lines.append("# ============================================================================")
    lines.append("")
    lines.append("project:")
    lines.append(f"  name: \"{config['name']}\"")
    lines.append(f"  description: \"{config['description']}\"")
    lines.append(f"  branch: \"main\"")
    lines.append("")
    lines.append(f"problem_type: \"{config['problem_type']}\"")
    lines.append("")
    lines.append("data:")
    lines.append(f"  input_description: \"{config['input_description']}\"")
    lines.append(f"  format: \"{config['data_format']}\"")
    lines.append(f"  train_path_env: \"TRAIN_H5_PATH\"")
    lines.append(f"  val_path_env: \"VAL_H5_PATH\"")
    lines.append("")
    lines.append("model:")
    lines.append(f"  file: \"problem/model.py\"")
    lines.append(f"  smoke_test_command: \"python problem/model.py --num_epochs 1 --batch_size 4\"")
    lines.append("")

    # Milestones
    lines.append("milestones:")
    pt = PROBLEM_TYPES[config['problem_type']]
    for ms in pt['milestones']:
        lines.append(f"  - id: \"{ms['id']}\"")
        lines.append(f"    title: \"{ms['title']}\"")
        lines.append(f"    metrics:")
        for m in ms['metrics']:
            req = 'true' if m.get('required', True) else 'false'
            lines.append(f"      - {{ metric: \"{m['metric']}\", threshold: \"{m['threshold']}\", required: {req} }}")
    lines.append("")

    # Experiments
    lines.append("experiments:")
    for exp in DEFAULT_EXPERIMENTS:
        lines.append(f"  - id: \"{exp['id']}\"")
        lines.append(f"    title: \"{exp['title']}\"")
        lines.append(f"    description: \"{exp['description']}\"")
        lines.append(f"    priority: {exp['priority']}")
        lines.append(f"    milestone: \"{exp['milestone']}\"")
        deps = ', '.join(f'"{d}"' for d in exp.get('dependencies', []))
        lines.append(f"    dependencies: [{deps}]")
        lines.append(f"    acceptance_criteria:")
        for ac in exp.get('acceptance_criteria', []):
            lines.append(f"      - \"{ac}\"")
        if 'config' in exp:
            cfg_parts = ', '.join(f'{k}: {v}' for k, v in exp['config'].items())
            lines.append(f"    config: {{ {cfg_parts} }}")
        if 'task_type' in exp:
            lines.append(f"    task_type: \"{exp['task_type']}\"")
    lines.append("")

    # Log format
    lines.append("log_format:")
    lines.append(f"  epoch_pattern: '{DEFAULT_LOG_FORMAT['epoch_pattern']}'")
    lines.append(f"  best_model_pattern: '{DEFAULT_LOG_FORMAT['best_model_pattern']}'")
    lines.append("  metrics:")
    for m in DEFAULT_LOG_FORMAT['metrics']:
        fields = ', '.join(f'"{f}"' for f in m['fields'])
        lines.append(f"    - name: \"{m['name']}\"")
        lines.append(f"      pattern: '{m['pattern']}'")
        lines.append(f"      fields: [{fields}]")
    lines.append("")

    # Hyperparameter bounds
    lines.append("hyperparameter_bounds:")
    for param, bounds in DEFAULT_HP_BOUNDS.items():
        lines.append(f"  {param}: {{ min: {bounds['min']}, max: {bounds['max']}, step: {repr(bounds['step'])} }}")
    lines.append("")

    # SLURM config
    lines.append("slurm:")
    lines.append(f"  partition: \"{config.get('slurm_partition', '')}\"")
    lines.append(f"  gpu_type: \"{config.get('slurm_gpu', '')}\"")
    lines.append(f"  gpu_count: 1")
    lines.append(f"  time_limit: \"{config.get('slurm_time', '0-12:00:00')}\"")
    lines.append(f"  mem: \"32G\"")
    lines.append(f"  cores: 8")
    lines.append(f"  output_base: \"logs\"")
    lines.append("")

    # CLI map
    lines.append("cli_map:")
    for k, v in DEFAULT_CLI_MAP.items():
        lines.append(f"  {k}: \"{v}\"")
    lines.append("")

    return '\n'.join(lines)


def run_interactive():
    """Run the interactive setup wizard."""
    print("=" * 60)
    print("  LLM-Autonomous ML Framework — Project Setup")
    print("=" * 60)
    print()

    name = prompt_user("Project name", "My ML Project")
    description = prompt_user("Brief description",
                              "Deep learning model for microscopy image analysis")

    print()
    print("Available problem types:")
    for key, info in PROBLEM_TYPES.items():
        print(f"  {key:15s} — {info['description']}")
    print()
    problem_type = prompt_user("Problem type",
                               choices=list(PROBLEM_TYPES.keys()))

    input_desc = prompt_user("Input data description",
                             "Microscopy images")
    data_format = prompt_user("Data format", "HDF5",
                              choices=['HDF5', 'TIFF', 'PNG', 'NPY', 'custom'])

    print()
    print("SLURM configuration (press Enter to leave blank / use defaults):")
    slurm_partition = prompt_user("  Partition (blank = cluster default)", "")
    slurm_gpu = prompt_user("  GPU type (blank = any)", "")
    slurm_time = prompt_user("  Time limit", "0-12:00:00")

    config = {
        'name': name,
        'description': description,
        'problem_type': problem_type,
        'input_description': input_desc,
        'data_format': data_format,
        'slurm_partition': slurm_partition,
        'slurm_gpu': slurm_gpu,
        'slurm_time': slurm_time,
    }

    return config


def setup_project(config, project_dir=None):
    """Set up the project directory structure and generate files."""
    if project_dir is None:
        project_dir = os.getcwd()

    problem_dir = os.path.join(project_dir, 'problem')
    os.makedirs(problem_dir, exist_ok=True)
    os.makedirs(os.path.join(project_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(project_dir, 'scripts'), exist_ok=True)
    os.makedirs(os.path.join(project_dir, 'tests'), exist_ok=True)

    # 1. Write problem_definition.yaml
    yaml_content = generate_yaml(config)
    yaml_path = os.path.join(problem_dir, 'problem_definition.yaml')
    with open(yaml_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(yaml_content)
    print(f"  Created: {yaml_path}")

    # 2. Copy model template
    framework_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    template_name = PROBLEM_TYPES[config['problem_type']]['template']
    template_src = os.path.join(framework_dir, 'templates', template_name)
    model_dst = os.path.join(problem_dir, 'model.py')

    if os.path.isfile(template_src):
        shutil.copy2(template_src, model_dst)
        print(f"  Created: {model_dst} (from {template_name})")
    else:
        print(f"  Warning: Template not found: {template_src}")
        # Create a placeholder
        with open(model_dst, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f"# Model template: {template_name}\n"
                    f"# Replace this with your model implementation.\n"
                    f"# See framework/templates/ for examples.\n")
        print(f"  Created: {model_dst} (placeholder)")

    # 3. Generate CLAUDE.md using the assembler
    assembler_path = os.path.join(framework_dir, 'claude_protocol', 'assemble_claude_md.py')
    if os.path.isfile(assembler_path):
        # Import and run the assembler
        sys.path.insert(0, os.path.dirname(assembler_path))
        import importlib.util
        spec = importlib.util.spec_from_file_location('assembler', assembler_path)
        assembler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(assembler)

        problem_config = assembler.load_yaml(yaml_path)
        claude_md = assembler.assemble_claude_md(problem_config, framework_dir)
        claude_path = os.path.join(project_dir, 'CLAUDE.md')
        with open(claude_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(claude_md)
        print(f"  Created: {claude_path}")

        # 4. Generate experiments-plan.json
        experiments = assembler.generate_experiments_json(problem_config)
        exp_path = os.path.join(project_dir, 'experiments-plan.json')
        with open(exp_path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(experiments, f, indent=2)
            f.write('\n')
        print(f"  Created: {exp_path}")
    else:
        print(f"  Warning: Assembler not found at {assembler_path}")
        print(f"  Run manually: python {assembler_path} --problem {yaml_path}")

    # 5. Create progress.txt
    progress_path = os.path.join(project_dir, 'progress.txt')
    if not os.path.exists(progress_path):
        with open(progress_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f"# Progress Log — {config['name']}\n\n")
            f.write("## Session Log\n\n")
        print(f"  Created: {progress_path}")

    # 6. Write test file (with correct relative path for project root)
    test_dst = os.path.join(project_dir, 'tests', 'test_experiment_plan.py')
    tests_init = os.path.join(project_dir, 'tests', '__init__.py')
    if not os.path.isfile(test_dst):
        # Use the version from the original tests/ (one level up) if present
        original_test = os.path.join(project_dir, '..', 'tests', 'test_experiment_plan.py')
        if os.path.isfile(original_test):
            shutil.copy2(original_test, test_dst)
        else:
            # Write the test inline with correct path
            test_content = '''"""Tests for experiment plan JSON schema and integrity."""

import json
import os
import pytest


PLAN_PATH = os.path.join(os.path.dirname(__file__), '..', 'experiments-plan.json')


@pytest.fixture
def plan():
    with open(PLAN_PATH) as f:
        return json.load(f)


def test_plan_has_experiments(plan):
    assert 'experiments' in plan
    assert len(plan['experiments']) > 0


def test_experiments_have_required_fields(plan):
    required = {'id', 'title', 'description', 'priority', 'passes', 'status', 'dependencies'}
    for exp in plan['experiments']:
        missing = required - set(exp.keys())
        assert not missing, f"{exp['id']} missing fields: {missing}"


def test_experiment_ids_unique(plan):
    ids = [e['id'] for e in plan['experiments']]
    assert len(ids) == len(set(ids)), f"Duplicate IDs: {[x for x in ids if ids.count(x) > 1]}"


def test_dependencies_exist(plan):
    ids = {e['id'] for e in plan['experiments']}
    for exp in plan['experiments']:
        for dep in exp.get('dependencies', []):
            assert dep in ids, f"{exp['id']} depends on non-existent {dep}"


def test_priorities_are_positive(plan):
    for exp in plan['experiments']:
        assert exp['priority'] > 0, f"{exp['id']} has invalid priority {exp['priority']}"


def test_status_values_valid(plan):
    valid_statuses = {'approved', 'proposed', 'in_progress', 'passes', 'partial',
                      'failed', 'timeout', 'skipped'}
    for exp in plan['experiments']:
        assert exp['status'] in valid_statuses, \\
            f"{exp['id']} has invalid status \\'{exp['status']}\\'"


def test_no_circular_dependencies(plan):
    deps = {e['id']: e.get('dependencies', []) for e in plan['experiments']}

    def has_cycle(node, visited, rec_stack):
        visited.add(node)
        rec_stack.add(node)
        for dep in deps.get(node, []):
            if dep not in visited:
                if has_cycle(dep, visited, rec_stack):
                    return True
            elif dep in rec_stack:
                return True
        rec_stack.discard(node)
        return False

    visited = set()
    for node in deps:
        if node not in visited:
            assert not has_cycle(node, visited, set()), f"Circular dependency involving {node}"
'''
            with open(test_dst, 'w', encoding='utf-8', newline='\n') as f:
                f.write(test_content)
        print(f"  Created: {test_dst}")
    if not os.path.isfile(tests_init):
        with open(tests_init, 'w', encoding='utf-8', newline='\n') as f:
            f.write('')
        print(f"  Created: {tests_init}")

    # 7. Create known_issue_registry.json if not present
    registry_path = os.path.join(project_dir, 'known_issue_registry.json')
    if not os.path.exists(registry_path):
        with open(registry_path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({"issues": []}, f, indent=2)
            f.write('\n')
        print(f"  Created: {registry_path}")

    print()
    print("Setup complete! Next steps:")
    print(f"  1. Review and customize: problem/problem_definition.yaml")
    print(f"  2. Review the model template: problem/model.py")
    print(f"  3. Set data paths: export TRAIN_H5_PATH=... VAL_H5_PATH=...")
    print(f"  4. Run smoke test: python problem/model.py --num_epochs 1 --batch_size 4")
    print(f"  5. Start Claude Code in this directory to begin experiments")


def main():
    parser = argparse.ArgumentParser(
        description='Set up a new LLM-Autonomous ML project')
    parser.add_argument('--non-interactive', action='store_true',
                        help='Run without prompts (requires --name and --type)')
    parser.add_argument('--name', default=None,
                        help='Project name (non-interactive mode)')
    parser.add_argument('--type', default=None, dest='problem_type',
                        choices=list(PROBLEM_TYPES.keys()),
                        help='Problem type (non-interactive mode)')
    parser.add_argument('--description', default=None,
                        help='Project description')
    parser.add_argument('--project-dir', default=None,
                        help='Project directory (default: cwd)')
    args = parser.parse_args()

    if args.non_interactive:
        if not args.name or not args.problem_type:
            print("Error: --name and --type required in non-interactive mode",
                  file=sys.stderr)
            sys.exit(1)
        config = {
            'name': args.name,
            'description': args.description or f"DL model for {args.problem_type}",
            'problem_type': args.problem_type,
            'input_description': 'Microscopy images',
            'data_format': 'HDF5',
            'slurm_partition': '',
            'slurm_gpu': '',
            'slurm_time': '0-12:00:00',
        }
    else:
        config = run_interactive()

    print()
    print("Setting up project...")
    setup_project(config, args.project_dir)


if __name__ == '__main__':
    main()
