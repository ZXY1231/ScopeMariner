#!/usr/bin/env python3
"""
Validate that setup-problem skill generated all required files correctly.

Checks:
  1. problem_definition.yaml exists and has required fields populated
  2. CLAUDE.md exists and has no unfilled placeholders
  3. experiments-plan.json exists and has valid schema
  4. problem/model.py exists and compiles
  5. tests/ exist

Usage:
    python .claude/skills/setup-problem/scripts/validate_setup.py
    python .claude/skills/setup-problem/scripts/validate_setup.py --project-dir /path/to/project
"""

import argparse
import json
import os
import py_compile
import sys

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def load_yaml_simple(path):
    """Load YAML with PyYAML or fall back to JSON-subset parsing."""
    if HAS_YAML:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    # Minimal fallback: try the framework's parser
    framework_parser = os.path.join(
        os.path.dirname(__file__), '..', '..', '..', '..',
        'framework', 'claude_protocol', 'assemble_claude_md.py'
    )
    if os.path.isfile(framework_parser):
        import importlib.util
        spec = importlib.util.spec_from_file_location('assembler', framework_parser)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.load_yaml(path)
    raise ImportError("PyYAML not installed and fallback parser not found")


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    msg = f"  {status}: {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return condition


def validate(project_dir):
    print("=" * 50)
    print("Setup Validation")
    print("=" * 50)
    passed = 0
    failed = 0

    # 1. problem_definition.yaml
    yaml_path = os.path.join(project_dir, 'problem', 'problem_definition.yaml')
    yaml_exists = os.path.isfile(yaml_path)
    if check("problem_definition.yaml exists", yaml_exists):
        passed += 1
    else:
        failed += 1
        print("  STOP: Cannot continue without problem_definition.yaml")
        return passed, failed + 5  # Count remaining as failed

    config = load_yaml_simple(yaml_path)

    # Check required fields are populated (not empty)
    required_fields = {
        'project.name': config.get('project', {}).get('name', ''),
        'project.description': config.get('project', {}).get('description', ''),
        'problem_type': config.get('problem_type', ''),
    }
    for field, value in required_fields.items():
        ok = bool(value and str(value).strip())
        if check(f"YAML field '{field}' populated", ok, repr(value) if ok else "empty"):
            passed += 1
        else:
            failed += 1

    milestones = config.get('milestones', [])
    if check("Milestones defined", len(milestones) > 0, f"{len(milestones)} milestones"):
        passed += 1
    else:
        failed += 1

    experiments = config.get('experiments', [])
    if check("Experiments defined", len(experiments) > 0, f"{len(experiments)} experiments"):
        passed += 1
    else:
        failed += 1

    # 2. CLAUDE.md
    claude_path = os.path.join(project_dir, 'CLAUDE.md')
    claude_exists = os.path.isfile(claude_path)
    if check("CLAUDE.md exists", claude_exists):
        passed += 1
    else:
        failed += 1

    if claude_exists:
        with open(claude_path, 'r', encoding='utf-8') as f:
            claude_content = f.read()
        # Check for unfilled placeholders
        placeholders = [
            '*(Fill from',
            '*(Populated from',
            '*(populated during',
        ]
        unfilled = [p for p in placeholders[:2] if p in claude_content]
        if check("CLAUDE.md has no unfilled placeholders", len(unfilled) == 0,
                  f"found: {unfilled}" if unfilled else "all sections filled"):
            passed += 1
        else:
            failed += 1

        # Check that project name appears
        project_name = config.get('project', {}).get('name', '')
        if project_name:
            if check("CLAUDE.md contains project name", project_name in claude_content):
                passed += 1
            else:
                failed += 1

    # 3. experiments-plan.json
    exp_path = os.path.join(project_dir, 'experiments-plan.json')
    exp_exists = os.path.isfile(exp_path)
    if check("experiments-plan.json exists", exp_exists):
        passed += 1
    else:
        failed += 1

    if exp_exists:
        with open(exp_path, 'r', encoding='utf-8') as f:
            plan = json.load(f)

        exps = plan.get('experiments', [])
        if check("experiments-plan.json has experiments", len(exps) > 0, f"{len(exps)} experiments"):
            passed += 1
        else:
            failed += 1

        # Check required fields on each experiment
        required_exp_fields = {'id', 'title', 'description', 'priority', 'passes', 'status', 'dependencies'}
        all_have_fields = True
        for exp in exps:
            missing = required_exp_fields - set(exp.keys())
            if missing:
                all_have_fields = False
                print(f"    {exp.get('id', '?')} missing: {missing}")
        if check("All experiments have required fields", all_have_fields):
            passed += 1
        else:
            failed += 1

        # Check milestones in plan
        plan_milestones = plan.get('milestones', [])
        if check("experiments-plan.json has milestones", len(plan_milestones) > 0,
                  f"{len(plan_milestones)} milestones"):
            passed += 1
        else:
            failed += 1

    # 4. model.py
    model_path = os.path.join(project_dir, 'problem', 'model.py')
    model_exists = os.path.isfile(model_path)
    if check("problem/model.py exists", model_exists):
        passed += 1
    else:
        failed += 1

    if model_exists:
        try:
            py_compile.compile(model_path, doraise=True)
            if check("problem/model.py compiles", True):
                passed += 1
        except py_compile.PyCompileError as e:
            if check("problem/model.py compiles", False, str(e)):
                failed += 1

    # 5. Tests
    test_path = os.path.join(project_dir, 'tests', 'test_experiment_plan.py')
    if check("tests/test_experiment_plan.py exists", os.path.isfile(test_path)):
        passed += 1
    else:
        failed += 1

    # Summary
    total = passed + failed
    print()
    print(f"TOTAL: {passed}/{total} checks passed")
    if failed == 0:
        print("Setup is VALID and ready for the experiment loop.")
    else:
        print(f"Setup has {failed} issue(s) to fix.")
    return passed, failed


def main():
    parser = argparse.ArgumentParser(description='Validate setup-problem output')
    parser.add_argument('--project-dir', default=os.getcwd(),
                        help='Project root directory (default: cwd)')
    args = parser.parse_args()
    passed, failed = validate(args.project_dir)
    sys.exit(0 if failed == 0 else 1)


if __name__ == '__main__':
    main()
