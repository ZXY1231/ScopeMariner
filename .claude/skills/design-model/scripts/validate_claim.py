#!/usr/bin/env python3
"""
Validate the claim-validation experiment chain and generate a comparison report.

Checks:
  1. All chain experiments exist in experiments-plan.json
  2. Baseline reproduction matches published metrics within tolerance
  3. At least one non-baseline experiment has results (improved method)
  4. Ablation results exist (at least 2 sub-experiments)
  5. Multi-seed results exist and statistically significant improvement

Generates: results/claim_report.md

Usage:
    python .claude/skills/design-model/scripts/validate_claim.py
    python .claude/skills/design-model/scripts/validate_claim.py --project-dir /path/to/repo
    python .claude/skills/design-model/scripts/validate_claim.py --strict
"""

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

# Try importing scipy for proper statistical tests; fall back to bootstrap
try:
    from scipy.stats import wilcoxon, ttest_rel
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def load_json(path):
    """Load a JSON file, return None if missing or invalid."""
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_yaml_benchmark(yaml_path):
    """Extract the benchmark section from problem_definition.yaml.

    Uses a simple parser to avoid requiring PyYAML as a dependency.
    Falls back to PyYAML if available.
    """
    try:
        import yaml
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data.get('benchmark', {})
    except ImportError:
        pass

    # Simple fallback: extract benchmark block by indentation
    if not os.path.exists(yaml_path):
        return {}

    with open(yaml_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Find benchmark section
    match = re.search(r'^benchmark:\s*(\{.*\})?', content, re.MULTILINE)
    if not match:
        return {}

    # If it's an inline empty dict
    if match.group(1) and match.group(1).strip() == '{}':
        return {}

    # For populated benchmark sections, try to parse key-value pairs
    # This is intentionally limited — install PyYAML for full support
    benchmark = {}
    lines = content.split('\n')
    in_benchmark = False
    in_baseline_metrics = False
    baseline_metrics = {}

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        if re.match(r'^benchmark:', line):
            in_benchmark = True
            continue
        if in_benchmark and not line.startswith(' ') and not line.startswith('\t') and stripped:
            break  # Left benchmark section
        if in_benchmark:
            if 'baseline_metrics:' in stripped:
                in_baseline_metrics = True
                continue
            if in_baseline_metrics:
                # Check if we've left the metrics block
                indent = len(line) - len(line.lstrip())
                if indent <= 4 and ':' in stripped and 'baseline' not in stripped.lower():
                    in_baseline_metrics = False
                else:
                    m = re.match(r'\s+(\w+):\s*([\d.]+)', line)
                    if m:
                        baseline_metrics[m.group(1)] = float(m.group(2))
                    continue

            # Parse simple key: value pairs
            m = re.match(r'\s+(\w+):\s*(.+)', line)
            if m:
                key = m.group(1)
                val = m.group(2).strip().strip('"').strip("'")
                if val == 'null' or val == '~':
                    val = None
                elif val.replace('.', '').isdigit():
                    val = float(val) if '.' in val else int(val)
                benchmark[key] = val

    if baseline_metrics:
        benchmark['baseline_metrics'] = baseline_metrics

    # Parse reproduction_tolerance if present
    if 'reproduction_tolerance' not in benchmark:
        # Try to find nested tolerance
        tol = {}
        for line in lines:
            if 'mode:' in line and 'reproduction' not in line:
                continue
            m = re.match(r'\s+mode:\s*"?(\w+)"?', line)
            if m and in_benchmark:
                tol['mode'] = m.group(1)
            m = re.match(r'\s+value:\s*([\d.]+)', line)
            if m and in_benchmark and 'mode' in tol:
                tol['value'] = float(m.group(1))
        if tol:
            benchmark['reproduction_tolerance'] = tol

    return benchmark


def find_results(results_dir, prefix):
    """Find all result JSON files matching a prefix pattern."""
    pattern = os.path.join(results_dir, f'{prefix}*.json')
    return sorted(glob.glob(pattern))


def extract_metric(result_data, metric_name):
    """Extract a metric value from a results JSON file.

    Checks multiple paths:
    - result[metric_name]
    - result['best_epoch'][metric_name]
    - result['final_epoch'][metric_name]
    - result['metrics'][metric_name]
    """
    if metric_name in result_data:
        return result_data[metric_name]

    for section in ['best_epoch', 'final_epoch', 'metrics', 'results']:
        if isinstance(result_data.get(section), dict):
            if metric_name in result_data[section]:
                return result_data[section][metric_name]

    return None


def is_better(new_val, old_val, direction):
    """Check if new_val is better than old_val given the direction."""
    if direction == 'higher':
        return new_val > old_val
    else:
        return new_val < old_val


def within_tolerance(actual, published, tolerance_mode, tolerance_value, direction):
    """Check if actual metric is within tolerance of published value."""
    if tolerance_mode == 'relative':
        if direction == 'higher':
            threshold = published * (1 - tolerance_value)
            return actual >= threshold
        else:
            threshold = published * (1 + tolerance_value)
            return actual <= threshold
    else:  # absolute
        if direction == 'higher':
            return actual >= (published - tolerance_value)
        else:
            return actual <= (published + tolerance_value)


def bootstrap_p_value(baseline_values, ours_values, n_permutations=10000):
    """Compute a permutation-based p-value (no scipy needed).

    Tests whether ours is significantly better than baseline.
    """
    import random

    observed_diff = statistics.mean(ours_values) - statistics.mean(baseline_values)
    combined = baseline_values + ours_values
    n = len(baseline_values)
    count_extreme = 0

    random.seed(42)
    for _ in range(n_permutations):
        random.shuffle(combined)
        perm_diff = statistics.mean(combined[:n]) - statistics.mean(combined[n:])
        if perm_diff >= observed_diff:
            count_extreme += 1

    return count_extreme / n_permutations


def run_significance_test(baseline_values, ours_values):
    """Run the best available significance test.

    Returns (test_name, statistic, p_value).
    """
    if len(baseline_values) < 2 or len(ours_values) < 2:
        return ('insufficient_data', None, 1.0)

    if HAS_SCIPY:
        if len(baseline_values) == len(ours_values) and len(baseline_values) >= 5:
            # Paired test (preferred — same seeds)
            try:
                stat, p = wilcoxon(
                    [o - b for o, b in zip(ours_values, baseline_values)],
                    alternative='greater'
                )
                return ('wilcoxon_signed_rank', stat, p)
            except ValueError:
                pass
        # Fall back to paired t-test
        if len(baseline_values) == len(ours_values):
            stat, p = ttest_rel(ours_values, baseline_values)
            # One-sided: we want ours > baseline
            p = p / 2 if stat > 0 else 1 - p / 2
            return ('paired_t_test', stat, p)

    # Bootstrap fallback
    p = bootstrap_p_value(baseline_values, ours_values)
    return ('permutation_test', None, p)


def infer_direction(metric_name):
    """Infer whether higher or lower is better for a metric."""
    lower_is_better = {'loss', 'mse', 'rmse', 'mae', 'error', 'matched_rmse',
                       'matched_rmse_nm', 'val_loss', 'train_loss'}
    if metric_name.lower() in lower_is_better:
        return 'lower'
    return 'higher'


class ClaimValidator:
    """Validates the claim-validation experiment chain."""

    def __init__(self, project_dir, strict=False):
        self.project_dir = project_dir
        self.strict = strict
        self.errors = []
        self.warnings = []
        self.info = []

        self.plan_path = os.path.join(project_dir, 'experiments-plan.json')
        self.yaml_path = os.path.join(project_dir, 'problem', 'problem_definition.yaml')
        self.results_dir = os.path.join(project_dir, 'results')

    def error(self, msg):
        self.errors.append(msg)
        print(f'  ERROR: {msg}')

    def warn(self, msg):
        self.warnings.append(msg)
        print(f'  WARN:  {msg}')

    def ok(self, msg):
        self.info.append(msg)
        print(f'  OK:    {msg}')

    def check_chain_exists(self):
        """Check 1: All chain experiments exist in the plan."""
        print('\n[1/5] Checking experiment chain exists...')

        plan = load_json(self.plan_path)
        if plan is None:
            self.error(f'experiments-plan.json not found at {self.plan_path}')
            return False

        experiments = {e['id']: e for e in plan.get('experiments', [])}
        chain_ids = ['EXP-BASELINE', 'EXP-ABLATION', 'EXP-CLAIM']

        all_present = True
        for exp_id in chain_ids:
            if exp_id in experiments:
                status = experiments[exp_id].get('status', 'unknown')
                passes = experiments[exp_id].get('passes', False)
                self.ok(f'{exp_id}: status={status}, passes={passes}')
            else:
                self.error(f'{exp_id} not found in experiments-plan.json')
                all_present = False

        return all_present

    def check_baseline_reproduction(self):
        """Check 2: Baseline reproduction matches published metrics."""
        print('\n[2/5] Checking baseline reproduction...')

        benchmark = load_yaml_benchmark(self.yaml_path)
        if not benchmark or not benchmark.get('baseline_metrics'):
            self.error('No benchmark.baseline_metrics in problem_definition.yaml')
            return False

        baseline_results = find_results(self.results_dir, 'EXP-BASELINE')
        if not baseline_results:
            self.error('No results found for EXP-BASELINE in results/')
            return False

        # Use the most recent result
        result_data = load_json(baseline_results[-1])
        if result_data is None:
            self.error(f'Failed to load {baseline_results[-1]}')
            return False

        self.ok(f'Found {len(baseline_results)} baseline result(s): {os.path.basename(baseline_results[-1])}')

        tolerance = benchmark.get('reproduction_tolerance', {})
        tol_mode = tolerance.get('mode', 'relative')
        tol_value = tolerance.get('value', 0.05)

        all_pass = True
        for metric_name, published_value in benchmark['baseline_metrics'].items():
            actual = extract_metric(result_data, metric_name)
            if actual is None:
                self.error(f'Metric {metric_name} not found in baseline results')
                all_pass = False
                continue

            direction = infer_direction(metric_name)
            passed = within_tolerance(actual, published_value, tol_mode, tol_value, direction)

            if passed:
                self.ok(f'{metric_name}: reproduced={actual:.4f}, published={published_value:.4f} (within {tol_mode} tolerance {tol_value})')
            else:
                self.error(f'{metric_name}: reproduced={actual:.4f}, published={published_value:.4f} (OUTSIDE {tol_mode} tolerance {tol_value})')
                all_pass = False

        return all_pass

    def check_ours_results(self):
        """Check 3: At least one non-baseline experiment has results."""
        print('\n[3/5] Checking for improved method results...')

        if not os.path.exists(self.results_dir):
            self.error('No results/ directory found')
            return False

        # Find result files that are NOT part of the chain scaffolding
        chain_prefixes = ('EXP-BASELINE', 'EXP-ABLATION', 'EXP-CLAIM')
        all_results = sorted(glob.glob(os.path.join(self.results_dir, '*.json')))
        non_chain_results = [
            r for r in all_results
            if not any(os.path.basename(r).startswith(p) for p in chain_prefixes)
        ]

        if not non_chain_results:
            self.error('No non-baseline experiment results found in results/')
            return False

        self.ok(f'Found {len(non_chain_results)} non-baseline result(s): '
                f'{os.path.basename(non_chain_results[0])}')
        return True

    def check_ablation_results(self):
        """Check 4: Ablation results exist."""
        print('\n[4/5] Checking ablation results...')

        ablation_results = find_results(self.results_dir, 'EXP-ABLATION')
        if not ablation_results:
            self.error('No results found for EXP-ABLATION in results/')
            return False

        if len(ablation_results) < 2:
            self.warn(f'Only {len(ablation_results)} ablation result(s) found (expected at least 2)')
            if self.strict:
                self.error('Strict mode: at least 2 ablation results required')
                return False

        self.ok(f'Found {len(ablation_results)} ablation result(s)')
        return True

    def check_multi_seed_significance(self):
        """Check 5: Multi-seed results and statistical significance."""
        print('\n[5/5] Checking multi-seed significance...')

        benchmark = load_yaml_benchmark(self.yaml_path)
        num_seeds = benchmark.get('num_seeds', 5) if benchmark else 5
        sig_threshold = benchmark.get('significance_threshold', 0.05) if benchmark else 0.05
        baseline_metrics = benchmark.get('baseline_metrics', {}) if benchmark else {}

        # Find multi-seed results
        baseline_seed_results = find_results(self.results_dir, 'EXP-CLAIM_baseline_seed')
        ours_seed_results = find_results(self.results_dir, 'EXP-CLAIM_ours_seed')

        if not baseline_seed_results:
            self.error('No baseline seed results found (expected EXP-CLAIM_baseline_seed_*.json)')
            return False
        if not ours_seed_results:
            self.error('No ours seed results found (expected EXP-CLAIM_ours_seed_*.json)')
            return False

        if len(baseline_seed_results) < num_seeds:
            self.warn(f'Only {len(baseline_seed_results)} baseline seeds (expected {num_seeds})')
        if len(ours_seed_results) < num_seeds:
            self.warn(f'Only {len(ours_seed_results)} ours seeds (expected {num_seeds})')

        self.ok(f'Found {len(baseline_seed_results)} baseline seeds, {len(ours_seed_results)} ours seeds')

        # Extract primary metric from all seeds
        if not baseline_metrics:
            self.warn('No baseline_metrics in YAML — cannot compute significance')
            return not self.strict

        primary_metric = list(baseline_metrics.keys())[0]
        direction = infer_direction(primary_metric)

        baseline_values = []
        for rpath in baseline_seed_results:
            data = load_json(rpath)
            if data:
                val = extract_metric(data, primary_metric)
                if val is not None:
                    baseline_values.append(val)

        ours_values = []
        for rpath in ours_seed_results:
            data = load_json(rpath)
            if data:
                val = extract_metric(data, primary_metric)
                if val is not None:
                    ours_values.append(val)

        if len(baseline_values) < 2 or len(ours_values) < 2:
            self.error(f'Insufficient valid metric values: {len(baseline_values)} baseline, {len(ours_values)} ours')
            return False

        # Compute statistics
        baseline_mean = statistics.mean(baseline_values)
        baseline_std = statistics.stdev(baseline_values) if len(baseline_values) > 1 else 0
        ours_mean = statistics.mean(ours_values)
        ours_std = statistics.stdev(ours_values) if len(ours_values) > 1 else 0

        self.ok(f'Baseline {primary_metric}: {baseline_mean:.4f} +/- {baseline_std:.4f} ({len(baseline_values)} seeds)')
        self.ok(f'Ours {primary_metric}: {ours_mean:.4f} +/- {ours_std:.4f} ({len(ours_values)} seeds)')

        # Check improvement
        improved = is_better(ours_mean, baseline_mean, direction)
        if not improved:
            self.error(f'Our method does not improve on the baseline (mean comparison)')
            return False

        # Statistical test
        if direction == 'lower':
            # Flip for test: we want ours < baseline, i.e., baseline - ours > 0
            test_name, stat, p_value = run_significance_test(
                ours_values, baseline_values
            )
        else:
            test_name, stat, p_value = run_significance_test(
                baseline_values, ours_values
            )

        self.ok(f'Statistical test: {test_name}, p-value = {p_value:.4f}')

        if p_value < sig_threshold:
            self.ok(f'SIGNIFICANT: p = {p_value:.4f} < {sig_threshold} threshold')
        else:
            self.error(f'NOT SIGNIFICANT: p = {p_value:.4f} >= {sig_threshold} threshold')
            return False

        # Store for report generation
        self._report_data = {
            'primary_metric': primary_metric,
            'direction': direction,
            'published_value': baseline_metrics.get(primary_metric),
            'baseline_mean': baseline_mean,
            'baseline_std': baseline_std,
            'baseline_n': len(baseline_values),
            'ours_mean': ours_mean,
            'ours_std': ours_std,
            'ours_n': len(ours_values),
            'test_name': test_name,
            'p_value': p_value,
            'sig_threshold': sig_threshold,
            'improvement': ours_mean - baseline_mean,
            'improvement_pct': abs(ours_mean - baseline_mean) / abs(baseline_mean) * 100 if baseline_mean != 0 else float('inf'),
        }

        return True

    def generate_report(self):
        """Generate the comparison report at results/claim_report.md."""
        print('\n--- Generating comparison report ---')

        benchmark = load_yaml_benchmark(self.yaml_path) or {}
        plan = load_json(self.plan_path) or {}

        paper_title = benchmark.get('paper_title', 'Unknown Paper')
        paper_year = benchmark.get('paper_year', '????')
        project_name = plan.get('project', 'Unknown Project')

        report_data = getattr(self, '_report_data', None)

        # Collect ablation results
        ablation_results = find_results(self.results_dir, 'EXP-ABLATION')
        ablation_lines = []
        if report_data and ablation_results:
            metric = report_data['primary_metric']
            for rpath in ablation_results:
                data = load_json(rpath)
                if data:
                    val = extract_metric(data, metric)
                    name = os.path.basename(rpath).replace('EXP-ABLATION_', '').replace('.json', '')
                    if val is not None:
                        delta = val - report_data['ours_mean']
                        ablation_lines.append(f'  - {name}: {metric} = {val:.4f} (delta: {delta:+.4f})')

        # Build report
        lines = [
            f'# Comparison Report: {project_name}',
            '',
            f'Paper: {paper_title} ({paper_year})',
            f'Generated by: .claude/skills/design-model/scripts/validate_claim.py',
            '',
            '## Results',
            '',
        ]

        if report_data:
            metric = report_data['primary_metric']
            pub_val = report_data.get('published_value')
            pub_str = f'{pub_val:.4f}' if pub_val is not None else 'N/A'

            lines.extend([
                f'| Method | {metric} | Seeds |',
                '|--------|' + '-' * max(len(metric), 10) + '|-------|',
                f'| Paper (reported) | {pub_str} | 1 (as reported) |',
                f'| Baseline (our reproduction) | {report_data["baseline_mean"]:.4f} +/- {report_data["baseline_std"]:.4f} | {report_data["baseline_n"]} |',
                f'| Ours | {report_data["ours_mean"]:.4f} +/- {report_data["ours_std"]:.4f} | {report_data["ours_n"]} |',
                '',
                f'Improvement: {report_data["improvement"]:+.4f} ({report_data["improvement_pct"]:.1f}% relative)',
                f'Statistical test: {report_data["test_name"]}',
                f'p-value: {report_data["p_value"]:.4f} (threshold: {report_data["sig_threshold"]})',
                '',
            ])

            significant = report_data['p_value'] < report_data['sig_threshold']
            reproduced = not any('baseline reproduction' in e.lower() for e in self.errors)

            if significant and reproduced and not self.errors:
                verdict = 'CLAIM SUPPORTED (Strong)'
            elif significant and not self.errors:
                verdict = 'CLAIM SUPPORTED (Moderate — check warnings)'
            else:
                verdict = 'CLAIM NOT SUPPORTED'

            lines.append(f'**Verdict: {verdict}**')
        else:
            lines.append('Insufficient data to generate full comparison.')
            lines.append(f'**Verdict: CLAIM NOT SUPPORTED**')

        lines.append('')

        if ablation_lines:
            lines.extend([
                '## Ablation Results',
                '',
                f'Full model: {report_data["primary_metric"]} = {report_data["ours_mean"]:.4f}',
            ])
            lines.extend(ablation_lines)
            lines.append('')

        if self.errors:
            lines.extend(['## Errors', ''])
            for e in self.errors:
                lines.append(f'- {e}')
            lines.append('')

        if self.warnings:
            lines.extend(['## Warnings', ''])
            for w in self.warnings:
                lines.append(f'- {w}')
            lines.append('')

        # Write report
        report_path = os.path.join(self.results_dir, 'claim_report.md')
        os.makedirs(self.results_dir, exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

        print(f'  Report written to: {report_path}')
        return report_path

    def validate(self):
        """Run all checks and generate the report."""
        print('=' * 60)
        print('Claim Validation')
        print('=' * 60)

        results = {}
        results['chain_exists'] = self.check_chain_exists()
        results['baseline_reproduced'] = self.check_baseline_reproduction()
        results['ours_exists'] = self.check_ours_results()
        results['ablation_exists'] = self.check_ablation_results()
        results['significance'] = self.check_multi_seed_significance()

        report_path = self.generate_report()

        # Summary
        print('\n' + '=' * 60)
        print('Summary')
        print('=' * 60)

        all_pass = all(results.values())
        for check, passed in results.items():
            status = 'PASS' if passed else 'FAIL'
            print(f'  [{status}] {check}')

        print(f'\nErrors: {len(self.errors)}, Warnings: {len(self.warnings)}')

        if self.strict and self.warnings:
            print('\nStrict mode: warnings treated as errors')
            all_pass = False

        if all_pass:
            print('\nVERDICT: ALL CHECKS PASSED — claim is supported')
        else:
            print('\nVERDICT: CHECKS FAILED — see errors above')

        return 0 if all_pass else 1


def main():
    parser = argparse.ArgumentParser(
        description='Validate the claim-validation experiment chain'
    )
    parser.add_argument(
        '--project-dir',
        default=os.getcwd(),
        help='Project root directory (default: current directory)'
    )
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Treat warnings as errors'
    )
    args = parser.parse_args()

    validator = ClaimValidator(args.project_dir, strict=args.strict)
    exit_code = validator.validate()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
