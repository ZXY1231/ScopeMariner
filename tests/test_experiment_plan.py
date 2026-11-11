"""Tests for experiment plan JSON schema and integrity."""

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
    if not plan.get('project') and not plan['experiments']:
        pytest.skip("blank template plan: run /setup-problem to create experiments")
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
        assert exp['status'] in valid_statuses, \
            f"{exp['id']} has invalid status '{exp['status']}'"


def test_model_file_paths_valid_if_specified(plan):
    """If an experiment specifies a model_file, it should be a .py file."""
    for exp in plan['experiments']:
        mf = exp.get('model_file')
        if mf:
            assert mf.endswith('.py'), \
                f"{exp['id']} model_file '{mf}' should be a .py file"


def test_no_circular_dependencies(plan):
    """Check for circular dependencies in the experiment graph."""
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
