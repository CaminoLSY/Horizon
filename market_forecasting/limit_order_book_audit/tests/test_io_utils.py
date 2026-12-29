"""Tests for crash-safe atomic output writes."""

from __future__ import annotations

import os

import pytest
from limit_order_book_audit.io_utils import atomic_write_bytes, atomic_write_text


def test_atomic_write_creates_replaces_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "nested" / "out.txt"
    atomic_write_text(target, "first\n")
    assert target.read_text(encoding="utf-8") == "first\n"
    atomic_write_text(target, "second line\n")
    assert target.read_text(encoding="utf-8") == "second line\n"

    binary = tmp_path / "nested" / "figure.bin"
    payload = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
    atomic_write_bytes(binary, payload)
    assert binary.read_bytes() == payload

    entries = sorted(path.name for path in (tmp_path / "nested").iterdir())
    assert entries == ["figure.bin", "out.txt"]


def test_failed_replace_keeps_original_and_cleans_up_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "summary.csv"
    atomic_write_text(target, "original\n")

    def failing_replace(src, dst):
        raise OSError("simulated crash before rename")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write_text(target, "new content that must not land\n")

    assert target.read_text(encoding="utf-8") == "original\n"
    entries = sorted(path.name for path in tmp_path.iterdir())
    assert entries == ["summary.csv"], f"temporary file left behind: {entries}"


def test_failed_write_cleans_up_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "manifest.json"

    import limit_order_book_audit.io_utils as io_utils

    real_fdopen = os.fdopen

    class FailingHandle:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self._handle.close()
            return False

        def write(self, data):
            raise OSError("disk full")

        def flush(self):
            pass

        def fileno(self):
            return self._handle.fileno()

    def fake_fdopen(fd, mode):
        return FailingHandle(real_fdopen(fd, mode))

    monkeypatch.setattr(io_utils.os, "fdopen", fake_fdopen)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "{}")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
