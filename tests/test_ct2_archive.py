"""Tests for the CTranslate2 archive-install helper."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

from whisperx_rocm.ct2_archive_install import find_inner_wheel, main


def make_archive(tmp_path: Path, wheel_name: str) -> Path:
    """Create a tar.gz archive containing a fake wheel file."""
    stage = tmp_path / "stage"
    pkg = stage / "pkg"
    pkg.mkdir(parents=True)
    (pkg / wheel_name).write_text("fake wheel", encoding="utf-8")
    archive = tmp_path / "ct2.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(pkg, arcname="pkg")
    return archive


class TestFindInnerWheel:
    def test_finds_abi_matching_wheel(self, tmp_path: Path) -> None:
        archive = make_archive(tmp_path, "ctranslate2-4.9.0+rocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl")
        with tarfile.open(archive) as tf:
            tf.extractall(tmp_path / "out", filter="data")
        wheel = find_inner_wheel(tmp_path / "out", "cp312")
        assert wheel is not None
        assert "cp312" in wheel.name

    def test_finds_generic_py3_wheel(self, tmp_path: Path) -> None:
        archive = make_archive(tmp_path, "ctranslate2-4.9.0-py3-none-any.whl")
        with tarfile.open(archive) as tf:
            tf.extractall(tmp_path / "out", filter="data")
        wheel = find_inner_wheel(tmp_path / "out", "cp312")
        assert wheel is not None

    def test_no_matching_wheel(self, tmp_path: Path) -> None:
        archive = make_archive(tmp_path, "ctranslate2-4.9.0-cp311-cp311-manylinux_2_28_x86_64.whl")
        with tarfile.open(archive) as tf:
            tf.extractall(tmp_path / "out", filter="data")
        assert find_inner_wheel(tmp_path / "out", "cp312") is None


class TestMain:
    def test_usage_without_args(self, capsys) -> None:
        rc = main([])
        assert rc == 2
        assert "usage" in capsys.readouterr().err

    def test_install_path_fails_gracefully_on_bad_url(self, tmp_path: Path, monkeypatch) -> None:
        import urllib.error

        import whisperx_rocm.ct2_archive_install as mod

        def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
            raise urllib.error.URLError("offline")

        # The helper wraps urlopen failures as an unhandled error; verify the
        # module surfaces it (installer catches at a higher level).
        monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(urllib.error.URLError):
            mod.install_archive("http://invalid.example/x.tar.gz", "--constraint=/tmp/c.txt")
