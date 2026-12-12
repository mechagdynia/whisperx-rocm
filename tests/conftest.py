"""Shared fixtures & fake data providers for the whisperx-rocm test-suite."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# rocminfo fixtures
# ---------------------------------------------------------------------------

ROCMinFO_GFX1030 = """\
ROCm System Management Interface (rocminfo)
HSA System Attributes
  Runtime version: 1.11
=======
Agent 1
  Name:                    gfx1030
  Uuid:                    GPU-00004f0a
  Marketing Name:          AMD Radeon RX 6800 XT
  Device Name:              gfx1030
  Kernel Floor:             5.9.0
=======
Agent 2
  Name:                    cpp
"""

ROCMinFO_GFX1100 = """\
=======
Agent 1
  Name:                    gfx1030
  Marketing Name:          AMD Radeon RX 6900 XT
=======
Agent 2
  Name:                    gfx1100
  Uuid:                    GPU-000073c1
  Marketing Name:          AMD Radeon RX 7900 XTX
  Kernel Driver Version:   6.4.1
"""

ROCMinFO_GFX1151 = """\
=======
Agent 1
  Name:                    gfx1151
  Marketing Name:          AMD Radeon 8060S Graphics
  Kernel Driver Version:   7.0.2
"""

ROCMinFO_GFX1201 = """\
=======
Agent 1
  Name:                    gfx1201
  Marketing Name:          AMD Radeon RX 9070
  Kernel Driver Version:   7.1.0
"""

ROCMinFO_NO_GPU = """\
=======
Agent 1
  Name:                    cpp
  Uuid:                    CPU-0000
"""


def make_runner(outputs: dict[str, tuple[int, str]]):
    """Build a fake runner returning canned (returncode, stdout) per argv[0]."""

    def runner(argv, timeout=10.0, env=None):  # noqa: ANN001, ARG001
        key = argv[0]
        rc, out = outputs.get(key, (1, ""))
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")

    return runner


# ---------------------------------------------------------------------------
# sysfs topology fixture factory
# ---------------------------------------------------------------------------


def make_sysfs_tree(root: Path, nodes: dict[str, str]) -> Path:
    """Create a fake /sys/class/kfd directory tree.

    Mirrors the real layout: <root>/kfd/topology/nodes/<id>/properties
    (i.e. /sys/class/kfd/kfd/topology/nodes). Returns <root>, which is what
    detect_gpus(sysfs_root=...) expects.

    nodes maps node dir name -> properties file content.
    """
    base = root / "kfd" / "topology" / "nodes"
    base.mkdir(parents=True, exist_ok=True)
    for name, content in nodes.items():
        node = base / name
        node.mkdir(parents=True, exist_ok=True)
        (node / "properties").write_text(content, encoding="utf-8")
    return root


PROPS_GFX1030 = """\
gfx_target_version: 001030
simd_arrays_per_engine: 2
marketing_name: AMD Radeon RX 6800 XT
location_id: 1
"""

PROPS_GFX1100 = """\
gfx_target_version: 001100
marketing_name: AMD Radeon RX 7900 XTX
location_id: 1
"""

PROPS_GFX1151 = """\
gfx_target_version: 001151
marketing_name: AMD Radeon 8060S Graphics
location_id: 1
"""

PROPS_GFX1201 = """\
gfx_target_version: 001201
marketing_name: AMD Radeon RX 9070
location_id: 1
"""

PROPS_CPU = """\
gfx_target_version:
location_id: 0
"""


# ---------------------------------------------------------------------------
# GitHub Releases API fixture factory
# ---------------------------------------------------------------------------


def make_release_payload(
    tag: str = "v4.9.0",
    assets: list[tuple[str, str]] | None = None,
) -> dict[str, object]:
    """Build a fake GitHub release JSON payload."""
    if assets is None:
        assets = [
            (
                f"ctranslate2-{tag.lstrip('v')}-rocm.tar.gz",
                f"https://github.com/OpenNMT/CTranslate2/releases/download/{tag}/ctranslate2-{tag.lstrip('v')}-rocm.tar.gz",
            ),
        ]
    return {
        "tag_name": tag,
        "assets": [
            {
                "name": name,
                "browser_download_url": url,
                "content_type": "application/gzip",
            }
            for name, url in assets
        ],
    }


def make_ct2_wheel_asset_payload(
    tag: str = "v4.9.0",
    abi: str = "cp312",
    version: str = "4.9.0+rocm6.4",
) -> dict[str, object]:
    """Release payload containing a direct ROCm wheel for the given ABI."""
    name = f"ctranslate2-{version}-{abi}-{abi}-manylinux_2_28_x86_64.whl"
    return make_release_payload(
        tag,
        [(name, f"https://github.com/OpenNMT/CTranslate2/releases/download/{tag}/{name}")],
    )


# ---------------------------------------------------------------------------
# AMD index HTML fixture factory
# ---------------------------------------------------------------------------


def make_index_html(wheels: list[str]) -> str:
    rows = "\n".join(f'<a href="/{w}">{w}</a>' for w in wheels)
    return f"<html><body><pre>{rows}\n</pre></body></html>"


def make_fake_fetcher(pages: dict[str, str]):
    """Build a fetcher that serves canned pages keyed by URL substring."""

    def fetcher(url: str) -> str:
        for key, page in pages.items():
            if key in url:
                return page
        raise KeyError(f"no canned page for {url}")

    return fetcher


@pytest.fixture()
def tmp_version_file(tmp_path: Path) -> Path:
    """A /opt/rocm/.info/version style file."""
    path = tmp_path / "rocm" / ".info" / "version"
    path.parent.mkdir(parents=True)
    return path
