#!/usr/bin/env python3
"""Validate all model files in problem/models/ directory.

Checks:
1. Syntax (py_compile)
2. CLI interface (--num_epochs, --batch_size, --learning_rate, --time_budget)
3. [TASK] log line presence
4. Smoke test (--num_epochs 1 --batch_size 2, timeout 60s)
5. Framework imports (if adaptation_strategy is wrap_framework)

Usage:
    python .claude/skills/design-model/scripts/validate_model.py
    python .claude/skills/design-model/scripts/validate_model.py --project-dir /path/to/repo
    python .claude/skills/design-model/scripts/validate_model.py --skip-smoke-test
"""

import argparse
import os
import py_compile
import re
import subprocess
import sys

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def find_model_files(project_dir):
    """Find all .py model files in problem/models/ directory."""
    models_dir = os.path.join(project_dir, "problem", "models")
    model_files = []
    if os.path.isdir(models_dir):
        for fname in sorted(os.listdir(models_dir)):
            if fname.endswith(".py") and not fname.startswith("__"):
                model_files.append(os.path.join(models_dir, fname))

    # Also check legacy problem/model.py
    legacy = os.path.join(project_dir, "problem", "model.py")
    if os.path.isfile(legacy) and legacy not in model_files:
        model_files.append(legacy)

    return model_files


def check_syntax(model_file):
    """Check 1: Syntax validation via py_compile."""
    try:
        py_compile.compile(model_file, doraise=True)
        return True, "Syntax OK"
    except py_compile.PyCompileError as e:
        return False, "Syntax error: {}".format(e)


def check_cli_interface(model_file):
    """Check 2: Verify required CLI arguments are defined."""
    required_args = ["--num_epochs", "--batch_size", "--learning_rate", "--time_budget"]
    with open(model_file, "r", encoding="utf-8") as f:
        content = f.read()

    missing = []
    found = []
    for arg in required_args:
        arg_name = arg.lstrip("-")
        # Check for the flag literally or as a quoted string in argparse
        patterns = [
            re.escape(arg),
            "[" + chr(39) + chr(34) + "]" + arg_name + "[" + chr(39) + chr(34) + "]",
            "dest=[" + chr(39) + chr(34) + "]" + arg_name + "[" + chr(39) + chr(34) + "]",
        ]
        found_this = any(re.search(p, content) for p in patterns)
        if found_this:
            found.append(arg)
        else:
            missing.append(arg)

    if missing:
        return False, "Missing CLI args: {} (found: {})".format(
            ", ".join(missing), ", ".join(found))
    return True, "All CLI args present: {}".format(", ".join(found))


def check_task_log(model_file):
    """Check 3: Verify [TASK] log line is present."""
    with open(model_file, "r", encoding="utf-8") as f:
        content = f.read()

    if "[TASK]" in content:
        return True, "[TASK] log line found"
    return False, "[TASK] log line not found in any print/logging statement"


def check_smoke_test(model_file, timeout=60):
    """Check 4: Run smoke test with --num_epochs 1 --batch_size 2."""
    cmd = [
        sys.executable, model_file,
        "--num_epochs", "1",
        "--batch_size", "2",
    ]

    # Determine project root
    model_dir = os.path.dirname(model_file)
    if os.path.basename(model_dir) == "models":
        cwd = os.path.dirname(os.path.dirname(model_dir))
    else:
        cwd = os.path.dirname(model_dir)

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
        )
        if result.returncode == 0:
            has_task = "[TASK]" in result.stdout
            extra = " (with [TASK] output)" if has_task else " (no [TASK] in output)"
            return True, "Smoke test passed (exit 0){}".format(extra)
        else:
            stderr_tail = result.stderr[-500:] if result.stderr else "(no stderr)"
            return False, "Smoke test failed (exit {}): {}".format(
                result.returncode, stderr_tail)
    except subprocess.TimeoutExpired:
        return False, "Smoke test timed out after {}s".format(timeout)
    except FileNotFoundError:
        return False, "Python interpreter not found: {}".format(sys.executable)
    except Exception as e:
        return False, "Smoke test error: {}".format(e)


def check_framework_imports(model_file, project_dir, attempt_install=False):
    """Check 5: Verify framework imports if adaptation_strategy is wrap_framework."""
    yaml_path = os.path.join(project_dir, "problem", "problem_definition.yaml")
    adaptation_strategy = None

    if HAS_YAML and os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            impl = data.get("implementation_analysis", {})
            if isinstance(impl, dict):
                adaptation_strategy = impl.get("adaptation_strategy")
        except Exception:
            pass
    elif os.path.isfile(yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                if "adaptation_strategy:" in line:
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        adaptation_strategy = parts[1].strip().strip('"').strip(chr(39))
                    break

    if adaptation_strategy != "wrap_framework":
        note = adaptation_strategy or "not set"
        return True, "Skipped (adaptation_strategy={}, not wrap_framework)".format(note)

    framework_name = None
    known_frameworks = [
        "detectron2", "mmdet", "mmdetection", "yolov5", "yolov8",
        "ultralytics", "segmentation_models_pytorch", "timm",
        "torchvision", "cellpose", "stardist"
    ]

    if HAS_YAML and os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            impl = data.get("implementation_analysis", {})
            if isinstance(impl, dict):
                notes = impl.get("framework_notes", "")
                for fw in known_frameworks:
                    if fw.lower() in notes.lower():
                        framework_name = fw
                        break
        except Exception:
            pass

    if not framework_name:
        with open(model_file, "r", encoding="utf-8") as f:
            content = f.read()
        for fw in known_frameworks:
            if "import {}".format(fw) in content or "from {}".format(fw) in content:
                framework_name = fw
                break

    if not framework_name:
        return False, "wrap_framework strategy but no framework import found in model file"

    try:
        result = subprocess.run(
            [sys.executable, "-c", "import {}; print('OK')".format(framework_name)],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            return True, "Framework '{}' importable".format(framework_name)
        else:
            if attempt_install:
                install_script = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "install_framework.py"
                )
                if os.path.isfile(install_script):
                    try:
                        install_result = subprocess.run(
                            [sys.executable, install_script, framework_name, "--install"],
                            capture_output=True, text=True, timeout=360,
                        )
                        if install_result.returncode == 0:
                            verify = subprocess.run(
                                [sys.executable, "-c", "import {}; print('OK')".format(framework_name)],
                                capture_output=True, text=True, timeout=30,
                            )
                            if verify.returncode == 0:
                                return True, "Framework '{}' installed by install_framework.py".format(framework_name)
                    except Exception:
                        pass
            err = result.stderr[:200] if result.stderr else "(no details)"
            return False, "Framework '{}' import failed: {}".format(framework_name, err)
    except subprocess.TimeoutExpired:
        return False, "Framework '{}' import timed out".format(framework_name)
    except Exception as e:
        return False, "Framework '{}' import error: {}".format(framework_name, e)


def main():
    parser = argparse.ArgumentParser(
        description="Validate all model files in problem/models/"
    )
    parser.add_argument(
        "--project-dir", default=os.getcwd(),
        help="Project root directory (default: current directory)"
    )
    parser.add_argument(
        "--skip-smoke-test", action="store_true",
        help="Skip the smoke test (useful for CI without GPU)"
    )
    parser.add_argument(
        "--timeout", type=int, default=60,
        help="Smoke test timeout in seconds (default: 60)"
    )
    parser.add_argument(
        "--attempt-install", action="store_true",
        help="If framework import fails, attempt installation via install_framework.py"
    )
    args = parser.parse_args()

    project_dir = os.path.abspath(args.project_dir)
    model_files = find_model_files(project_dir)

    if not model_files:
        print("No model files found in problem/models/ or problem/model.py")
        print("RESULT: NO FILES TO VALIDATE")
        sys.exit(1)

    print("=" * 60)
    print("Model Validation")
    print("=" * 60)
    print("Project: {}".format(project_dir))
    print("Models found: {}".format(len(model_files)))

    all_results = {}
    any_failure = False

    for model_file in model_files:
        fname = os.path.relpath(model_file, project_dir)
        print("\n--- {} ---".format(fname))

        results = {}

        # Check 1: Syntax
        passed, msg = check_syntax(model_file)
        results["syntax"] = (passed, msg)
        status = "PASS" if passed else "FAIL"
        print("  [{}] Syntax: {}".format(status, msg))

        # Check 2: CLI interface
        passed, msg = check_cli_interface(model_file)
        results["cli"] = (passed, msg)
        status = "PASS" if passed else "FAIL"
        print("  [{}] CLI args: {}".format(status, msg))

        # Check 3: [TASK] log line
        passed, msg = check_task_log(model_file)
        results["task_log"] = (passed, msg)
        status = "PASS" if passed else "FAIL"
        print("  [{}] [TASK] log: {}".format(status, msg))

        # Check 4: Smoke test
        if args.skip_smoke_test:
            results["smoke_test"] = (True, "Skipped (--skip-smoke-test)")
            print("  [SKIP] Smoke test: skipped")
        else:
            passed, msg = check_smoke_test(model_file, timeout=args.timeout)
            results["smoke_test"] = (passed, msg)
            status = "PASS" if passed else "FAIL"
            print("  [{}] Smoke test: {}".format(status, msg))

        # Check 5: Framework imports
        passed, msg = check_framework_imports(model_file, project_dir, attempt_install=args.attempt_install)
        results["framework"] = (passed, msg)
        status = "PASS" if passed else "FAIL"
        print("  [{}] Framework: {}".format(status, msg))

        all_results[fname] = results

        if any(not r[0] for r in results.values()):
            any_failure = True

    # Summary table
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    header = "  {:<33} {:>7} {:>5} {:>6} {:>7} {:>5} {:>8}".format(
        "Model File", "Syntax", "CLI", "TASK", "Smoke", "FW", "Overall")
    print(header)
    print("  " + "-" * 75)

    for fname, results in all_results.items():
        short = os.path.basename(fname)
        cols = []
        for check in ["syntax", "cli", "task_log", "smoke_test", "framework"]:
            cols.append("PASS" if results[check][0] else "FAIL")

        overall = "PASS" if all(results[c][0] for c in results) else "FAIL"
        row = "  {:<33} {:>7} {:>5} {:>6} {:>7} {:>5} {:>8}".format(
            short, cols[0], cols[1], cols[2], cols[3], cols[4], overall)
        print(row)

    print()
    if any_failure:
        print("RESULT: SOME CHECKS FAILED")
        sys.exit(1)
    else:
        print("RESULT: ALL CHECKS PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
