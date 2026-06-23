"""Tests for run manager."""

import os
import tempfile
from pathlib import Path

import pytest

from marl_benchpilot.run_manager import _find_next_run_id, prepare_run_dir


class TestFindNextRunId:
    def test_empty_dir(self, tmp_path):
        run_id = _find_next_run_id(tmp_path)
        assert run_id == "run001"

    def test_existing_runs(self, tmp_path):
        (tmp_path / "run001").mkdir()
        (tmp_path / "run002").mkdir()
        run_id = _find_next_run_id(tmp_path)
        assert run_id == "run003"

    def test_non_consecutive(self, tmp_path):
        (tmp_path / "run001").mkdir()
        (tmp_path / "run005").mkdir()
        run_id = _find_next_run_id(tmp_path)
        assert run_id == "run006"

    def test_skips_non_run_dirs(self, tmp_path):
        (tmp_path / "run001").mkdir()
        (tmp_path / "mlruns").mkdir()
        run_id = _find_next_run_id(tmp_path)
        assert run_id == "run002"
