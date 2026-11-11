"""Tests for SLURM script generation utilities."""

import os
import sys
import pytest

# scripts/ is not a package — add to path for import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from generate_slurm_script import auto_select_partition, _parse_time_limit_hours


class TestParseTimeLimitHours:
    def test_day_hour_format(self):
        assert _parse_time_limit_hours("1-00:00:00") == 24.0

    def test_hours_only(self):
        assert _parse_time_limit_hours("0-04:00:00") == 4.0

    def test_no_day_prefix(self):
        assert _parse_time_limit_hours("12:00:00") == 12.0

    def test_minutes_seconds_only(self):
        assert _parse_time_limit_hours("30:00") == 0.5

    def test_malformed_returns_high(self):
        # Fallback to 999 -> treated as a long job
        assert _parse_time_limit_hours("invalid") > 4
        assert _parse_time_limit_hours("") > 4


class TestAutoSelectPartition:
    @pytest.mark.parametrize("time_limit,expected", [
        ("0-02:00:00", "short"),
        ("0-03:59:00", "short"),
        ("0-04:00:00", "long"),    # exactly at the limit -> long partition
        ("0-04:00:01", "long"),
        ("0-12:00:00", "long"),
        ("1-00:00:00", "long"),
        ("0:30:00", "short"),      # 30 min, no day prefix
    ])
    def test_auto_select(self, time_limit, expected):
        assert auto_select_partition(time_limit, "", "short", "long", 4) == expected

    def test_explicit_partition_overrides(self):
        assert auto_select_partition("0-02:00:00", "mypart", "short", "long") == "mypart"
        assert auto_select_partition("0-12:00:00", "mypart") == "mypart"

    def test_nothing_configured_uses_cluster_default(self):
        assert auto_select_partition("0-02:00:00", "") == ""
        assert auto_select_partition("0-12:00:00", "") == ""

    def test_malformed_time_falls_back_to_long(self):
        assert auto_select_partition("invalid", "", "short", "long") == "long"
        assert auto_select_partition("4h", "", "short", "long") == "long"
