#!/usr/bin/env python3
"""Install ML frameworks with platform-aware fallback chains.

Called by the design-model skill during Phase 1A when adaptation_strategy
is wrap_framework. Detects environment, checks if framework is installed,
and if not, tries platform-appropriate install methods in order.

Usage:
    python install_framework.py detectron2               # check only
    python install_framework.py detectron2 --install      # check + install if missing
    python install_framework.py detectron2 --install --torch-version 2.4.0 --cuda-version 12.1

Output: JSON to stdout with install status, method used, and any blockers.
"""

import argparse
import copy
import json
import os
import platform
import re
import subprocess
import sys

# Safe pattern for framework names — prevents code injection in -c commands
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


# ---------------------------------------------------------------------------
# Install Registry
# ---------------------------------------------------------------------------
# Commands use {python} placeholder — resolved at build time by build_command,
# keeping the registry as pure data (no sys.executable baked in at import).

INSTALL_REGISTRY = {
    "detectron2": {
        "Windows": [
            {
                "name": "prebuilt_wheel",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "detectron2", "-f",
                    "https://dl.fbaipublicfiles.com/detectron2/wheels/cu{cuda_short}/torch{torch_short}/index.html",
                ],
                "requires_compiler": False,
            },
            {
                "name": "no_build_isolation",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "--no-build-isolation",
                    "git+https://github.com/facebookresearch/detectron2.git",
                ],
                "requires_compiler": True,
                "compiler_blocker": "Visual Studio Build Tools",
            },
            {
                "name": "no_custom_ops",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "--no-build-isolation",
                    "git+https://github.com/facebookresearch/detectron2.git",
                ],
                "env": {"DETECTRON2_FORCE_NO_CUSTOM_OPS": "1"},
                "requires_compiler": False,
            },
        ],
        "Linux": [
            {
                "name": "prebuilt_wheel",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "detectron2", "-f",
                    "https://dl.fbaipublicfiles.com/detectron2/wheels/cu{cuda_short}/torch{torch_short}/index.html",
                ],
                "requires_compiler": False,
            },
            {
                "name": "no_build_isolation",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "--no-build-isolation",
                    "git+https://github.com/facebookresearch/detectron2.git",
                ],
                "requires_compiler": True,
                "compiler_blocker": "g++ (apt install g++)",
            },
        ],
        "Darwin": [
            {
                "name": "no_build_isolation",
                "command": [
                    "{python}", "-m", "pip", "install",
                    "--no-build-isolation",
                    "git+https://github.com/facebookresearch/detectron2.git",
                ],
                "requires_compiler": True,
                "compiler_blocker": "Xcode Command Line Tools (clang)",
            },
        ],
    },
    "mmdet": {
        "_all": [
            {
                "name": "pip_install",
                "command": [
                    "{python}", "-m", "pip", "install", "mmdet",
                ],
                "requires_compiler": False,
            },
        ],
    },
    "_default": {
        "_all": [
            {
                "name": "pip_install",
                "command": [
                    "{python}", "-m", "pip", "install", "{framework}",
                ],
                "requires_compiler": False,
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# detect_environment
# ---------------------------------------------------------------------------

def detect_environment(torch_version_override=None, cuda_version_override=None):
    """Detect platform, Python version, torch/CUDA versions, and C++ compiler.

    Returns dict with keys: platform, python_version, torch_version,
    cuda_version, has_cpp_compiler, compiler_path.
    """
    plat = platform.system()
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    # Torch + CUDA
    torch_version = torch_version_override
    cuda_version = cuda_version_override

    if not torch_version or not cuda_version:
        try:
            result = subprocess.run(
                [sys.executable, "-c",
                 "import torch; print(torch.__version__, torch.version.cuda)"],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split()
                if len(parts) >= 1 and not torch_version:
                    torch_version = parts[0]
                if len(parts) >= 2 and not cuda_version:
                    cuda_version = parts[1]
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # C++ compiler detection
    has_cpp_compiler = False
    compiler_path = None

    if plat == "Windows":
        # Try to find cl.exe via vswhere or PATH
        for cmd in [
            ["where", "cl.exe"],
        ]:
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                if result.returncode == 0 and result.stdout.strip():
                    has_cpp_compiler = True
                    compiler_path = result.stdout.strip().split("\n")[0]
                    break
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass
    elif plat == "Linux":
        try:
            result = subprocess.run(
                ["which", "g++"], capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                has_cpp_compiler = True
                compiler_path = result.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
    elif plat == "Darwin":
        try:
            result = subprocess.run(
                ["which", "clang++"], capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                has_cpp_compiler = True
                compiler_path = result.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    return {
        "platform": plat,
        "python_version": py_version,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "has_cpp_compiler": has_cpp_compiler,
        "compiler_path": compiler_path,
    }


# ---------------------------------------------------------------------------
# check_installed
# ---------------------------------------------------------------------------

def check_installed(framework):
    """Check if a framework is already importable.

    Returns dict with keys: installed (bool), version (str|None).
    """
    if not _SAFE_NAME_RE.match(framework):
        return {"installed": False, "version": None}
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             f"import {framework}; print({framework}.__version__)"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            version = result.stdout.strip() or None
            return {"installed": True, "version": version}
        else:
            return {"installed": False, "version": None}
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return {"installed": False, "version": None}


# ---------------------------------------------------------------------------
# get_install_methods
# ---------------------------------------------------------------------------

def get_install_methods(framework, environment):
    """Return ordered list of install methods for framework + platform.

    Filters out methods requiring a compiler if environment["has_cpp_compiler"]
    is False, but keeps all methods if filtering would remove everything
    (so the blocker can be reported).
    """
    plat = environment.get("platform", "")
    has_compiler = environment.get("has_cpp_compiler")  # None if unknown

    # Look up registry entry
    if framework in INSTALL_REGISTRY:
        registry_entry = INSTALL_REGISTRY[framework]
    else:
        registry_entry = INSTALL_REGISTRY["_default"]

    # Get methods for this platform, falling back to _all
    if plat in registry_entry:
        methods = registry_entry[plat]
    elif "_all" in registry_entry:
        methods = registry_entry["_all"]
    else:
        # Fallback to _default registry
        methods = INSTALL_REGISTRY["_default"]["_all"]

    # Deep copy to avoid mutating registry (command lists are mutable)
    methods = [copy.deepcopy(m) for m in methods]

    # Filter out compiler-requiring methods only when compiler is explicitly absent
    if has_compiler is False:
        filtered = [m for m in methods if not m.get("requires_compiler", False)]
        # Only apply filter if it doesn't remove everything
        if filtered:
            methods = filtered

    return methods


# ---------------------------------------------------------------------------
# format_failure
# ---------------------------------------------------------------------------

def format_failure(framework, attempts, blockers=None):
    """Format a failure result dict.

    Args:
        framework: Name of the framework.
        attempts: List of dicts with keys: name, error (and optionally command, success).
        blockers: List of string descriptions of missing prerequisites.

    Returns dict matching the JSON output schema.
    """
    blockers = blockers or []

    # Determine fallback suggestion
    if blockers:
        fallback = "manual_fix"
    else:
        fallback = "reimplement"

    return {
        "framework": framework,
        "installed": False,
        "method": "none",
        "version": None,
        "attempts": attempts,
        "blockers": blockers,
        "fallback": fallback,
    }


# ---------------------------------------------------------------------------
# build_command
# ---------------------------------------------------------------------------

def build_command(template, environment, framework):
    """Expand command templates with version strings.

    Replaces:
        {python} -> sys.executable (resolved at call time, not import time)
        {cuda_short} -> CUDA version without dots (e.g. "121")
        {torch_short} -> torch major.minor (e.g. "2.4")
        {framework} -> framework name
    """
    cuda_version = environment.get("cuda_version") or ""
    torch_version = environment.get("torch_version") or ""

    # cuda_short: remove dots (e.g. "12.1" -> "121")
    cuda_short = cuda_version.replace(".", "")

    # torch_short: major.minor (e.g. "2.4.0+cu121" -> "2.4")
    torch_clean = re.sub(r"\+.*$", "", torch_version)  # strip +cu121 etc
    torch_parts = torch_clean.split(".")
    torch_short = ".".join(torch_parts[:2]) if len(torch_parts) >= 2 else torch_clean

    expanded = []
    for part in template:
        part = part.replace("{python}", sys.executable)
        part = part.replace("{cuda_short}", cuda_short)
        part = part.replace("{torch_short}", torch_short)
        part = part.replace("{framework}", framework)
        expanded.append(part)
    return expanded


# ---------------------------------------------------------------------------
# attempt_install
# ---------------------------------------------------------------------------

def attempt_install(framework, environment):
    """Try install methods in order for the given framework.

    Returns a result dict with keys: framework, installed, method, version,
    environment, attempts, blockers, fallback.
    """
    methods = get_install_methods(framework, environment)
    attempts = []
    blockers = []

    for method in methods:
        cmd = build_command(method["command"], environment, framework)
        extra_env = method.get("env", {})

        attempt_record = {
            "name": method["name"],
            "command": " ".join(cmd),
            "success": False,
            "error": None,
        }

        # Track compiler blockers even when we attempt
        if method.get("requires_compiler") and not environment.get("has_cpp_compiler"):
            blocker = method.get("compiler_blocker", "C++ compiler")
            if blocker not in blockers:
                blockers.append(blocker)

        try:
            run_env = dict(os.environ)
            run_env.update(extra_env)

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600, env=run_env,
            )

            if result.returncode == 0:
                # Verify it actually installed
                check = check_installed(framework)
                if check["installed"]:
                    attempt_record["success"] = True
                    attempts.append(attempt_record)
                    return {
                        "framework": framework,
                        "installed": True,
                        "method": method["name"],
                        "version": check["version"],
                        "environment": environment,
                        "attempts": attempts,
                        "blockers": [],
                        "fallback": None,
                    }
                else:
                    attempt_record["error"] = "pip succeeded but import failed"
            else:
                stderr = result.stderr.strip()
                attempt_record["error"] = stderr[:500] if stderr else f"exit code {result.returncode}"

        except subprocess.TimeoutExpired:
            attempt_record["error"] = "install timed out (600s)"
        except FileNotFoundError as e:
            attempt_record["error"] = str(e)

        attempts.append(attempt_record)

    # All methods failed
    result = format_failure(framework, attempts, blockers)
    result["environment"] = environment
    return result


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Install ML frameworks with platform-aware fallback chains.",
    )
    parser.add_argument("framework", help="Framework to install (e.g. detectron2, mmdet)")
    parser.add_argument("--install", action="store_true",
                        help="Actually attempt installation if not present")
    parser.add_argument("--torch-version", default=None,
                        help="Override detected torch version")
    parser.add_argument("--cuda-version", default=None,
                        help="Override detected CUDA version")
    args = parser.parse_args()

    # Detect environment
    env = detect_environment(
        torch_version_override=args.torch_version,
        cuda_version_override=args.cuda_version,
    )

    # Check if already installed
    check = check_installed(args.framework)
    if check["installed"]:
        result = {
            "framework": args.framework,
            "installed": True,
            "method": "already_installed",
            "version": check["version"],
            "environment": env,
            "attempts": [],
            "blockers": [],
            "fallback": None,
        }
        print(json.dumps(result, indent=2))
        return

    # Not installed
    if not args.install:
        result = {
            "framework": args.framework,
            "installed": False,
            "method": "none",
            "version": None,
            "environment": env,
            "attempts": [],
            "blockers": [],
            "fallback": None,
        }
        print(json.dumps(result, indent=2))
        sys.exit(1)

    # Attempt install
    result = attempt_install(args.framework, env)
    print(json.dumps(result, indent=2))
    if not result.get("installed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
