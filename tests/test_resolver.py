"""Unit & contract tests for whisperx_rocm.resolver.

Covers: mocked GitHub Releases API JSON for OpenNMT/CTranslate2, mocked AMD
wheel index HTML, exact wheel selection across Python 3.10-3.14, GitHub
rate-limit handling, and constraints.txt generation.
"""

from __future__ import annotations

import json

import pytest

from conftest import make_ct2_wheel_asset_payload, make_index_html, make_release_payload
from whisperx_rocm.resolver import (
    AMD_ROCM_WHEEL_MATRIX,
    CT2_PINNED_RELEASE,
    SUPPORTED_PY_ABIS,
    GitHubRateLimitError,
    NetworkError,
    ResolutionResult,
    WheelAsset,
    default_fetcher,
    parse_http_error,
    render_constraints,
    resolve_ctranslate2,
    resolve_plan,
    resolve_torch_for_rocm,
    rocm_matrix_key,
    select_ct2_asset,
    select_wheel_from_index_html,
    write_constraints,
)


class TestWheelSelection:
    @pytest.mark.parametrize("abi", SUPPORTED_PY_ABIS)
    def test_selects_exact_abi_wheel_per_python_version(self, abi: str) -> None:
        wheels = [
            "torch-2.7.1%2Brocm6.4-cp310-cp310-manylinux_2_28_x86_64.whl",
            "torch-2.7.1%2Brocm6.4-cp311-cp311-manylinux_2_28_x86_64.whl",
            "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            "torch-2.7.1%2Brocm6.4-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torch-2.7.1%2Brocm6.4-cp314-cp314-manylinux_2_28_x86_64.whl",
        ]
        html = make_index_html(wheels)
        wheel = select_wheel_from_index_html(html, "torch", abi, rocm_hint="rocm6.4")
        assert wheel is not None
        assert wheel.abi == abi
        assert f"-{abi}-" in wheel.filename
        assert wheel.version == "2.7.1+rocm6.4"

    def test_rejects_wrong_abi(self) -> None:
        html = make_index_html(["torch-2.7.1-cp312-cp312-manylinux_2_28_x86_64.whl"])
        assert select_wheel_from_index_html(html, "torch", "cp311") is None

    def test_rejects_windows_wheels(self) -> None:
        html = make_index_html(["torch-2.7.1-cp312-cp312-win_amd64.whl"])
        assert select_wheel_from_index_html(html, "torch", "cp312") is None

    def test_prefers_rocm_tagged_wheel(self) -> None:
        html = make_index_html(
            [
                "torch-2.7.1-cp312-cp312-manylinux_2_28_x86_64.whl",
                "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            ]
        )
        wheel = select_wheel_from_index_html(html, "torch", "cp312", rocm_hint="rocm6.4")
        assert wheel is not None
        assert "rocm6.4" in wheel.version

    def test_empty_index_returns_none(self) -> None:
        assert select_wheel_from_index_html("<html></html>", "torch", "cp312") is None


class TestTorchResolution:
    def test_exact_matrix_hit_rocm64(self) -> None:
        html = make_index_html(
            [
                "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
                "torchaudio-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            ]
        )
        torch, audio, warnings = resolve_torch_for_rocm(
            "6.4.1", "cp312", fetcher=lambda url: html
        )
        assert torch.package == "torch"
        assert torch.version == "2.7.1+rocm6.4"
        assert torch.source == "amd-index"
        assert audio is not None
        assert audio.version == "2.7.1+rocm6.4"
        assert warnings == ()

    def test_falls_back_to_pytorch_index_when_no_wheel(self) -> None:
        empty = make_index_html([])
        torch, audio, warnings = resolve_torch_for_rocm("6.4.1", "cp39", fetcher=lambda url: empty)
        assert torch.kind == "index"
        assert torch.source == "pytorch-index"
        assert "rocm6.4" in torch.url
        assert audio is not None
        assert any("falling back" in w for w in warnings)

    def test_network_error_on_all_indexes_falls_back(self) -> None:
        def failing(url: str) -> str:
            raise NetworkError(f"boom: {url}")

        torch, _, warnings = resolve_torch_for_rocm("6.4.1", "cp312", fetcher=failing)
        assert torch.kind == "index"
        assert any("unavailable" in w for w in warnings)
        assert any("falling back" in w for w in warnings)

    def test_matrix_key_parsing(self) -> None:
        assert rocm_matrix_key("6.4.1") == (6, 4)
        assert rocm_matrix_key("7.2") == (7, 2)
        assert rocm_matrix_key("nightly") is None

    @pytest.mark.parametrize("rocm_ver", sorted(AMD_ROCM_WHEEL_MATRIX))
    def test_every_matrix_release_has_index_url(self, rocm_ver: tuple[int, int]) -> None:
        entry = AMD_ROCM_WHEEL_MATRIX[rocm_ver]
        assert entry["index"].startswith("https://repo.radeon.com/rocm/manylinux/")
        assert entry["torch"].startswith("2.")
        assert "+rocm" in entry["torch"]


class TestCTranslate2Resolution:
    def test_selects_archive_asset(self) -> None:
        payload = make_release_payload("v4.9.0")
        asset = select_ct2_asset(payload, "cp312")
        assert asset is not None
        assert asset.kind == "archive"
        assert asset.version == "4.9.0"
        assert "rocm" in asset.filename

    def test_selects_direct_wheel(self) -> None:
        payload = make_ct2_wheel_asset_payload("v4.9.0", abi="cp313")
        asset = select_ct2_asset(payload, "cp313")
        assert asset is not None
        assert asset.kind == "wheel"
        assert asset.version == "4.9.0+rocm6.4"

    def test_no_rocm_assets_returns_none(self) -> None:
        payload = make_release_payload("v4.9.0", assets=[("ctranslate2-4.9.0-cp312-manylinux.whl", "u")])
        assert select_ct2_asset(payload, "cp312") is None

    def test_resolve_uses_github_api(self) -> None:
        payload = json.dumps(make_release_payload("v4.9.0"))

        def fetcher(url: str) -> str:
            assert "api.github.com" in url
            return payload

        asset, warnings = resolve_ctranslate2("cp312", fetcher=fetcher)
        assert asset.source == "github-release"
        assert warnings == ()

    def test_rate_limit_falls_back_to_pinned(self) -> None:
        def fetcher(url: str) -> str:
            raise GitHubRateLimitError("403 API rate limit exceeded", hint="set GITHUB_TOKEN")

        asset, warnings = resolve_ctranslate2("cp312", fetcher=fetcher)
        assert asset.source == "pinned"
        assert asset.version == CT2_PINNED_RELEASE.lstrip("v")
        assert any("rate limit" in w for w in warnings)
        assert any("pinned fallback" in w for w in warnings)

    def test_network_error_falls_back_to_pinned(self) -> None:
        def fetcher(url: str) -> str:
            raise NetworkError("dns failure")

        asset, warnings = resolve_ctranslate2("cp314", fetcher=fetcher)
        assert asset.source == "pinned"
        assert any("dns failure" in w for w in warnings)

    def test_explicit_release_tag_is_queried_first(self) -> None:
        seen: list[str] = []

        def fetcher(url: str) -> str:
            seen.append(url)
            if "releases/tags/v4.7.1" in url:
                return json.dumps(make_release_payload("v4.7.1"))
            raise AssertionError("latest API should not be queried when tag works")

        asset, warnings = resolve_ctranslate2("cp312", fetcher=fetcher, release_tag="v4.7.1")
        assert asset.version == "4.7.1"
        assert seen and "tags/v4.7.1" in seen[0]
        assert warnings == ()


class TestResolvePlan:
    def _fetcher(self, index_html: str, release: dict[str, object]):
        def fetcher(url: str) -> str:
            if "api.github.com" in url:
                return json.dumps(release)
            return index_html

        return fetcher

    def test_relative_href_resolved_against_index_url(self) -> None:
        # Regression (Docker E2E): AMD manylinux listings use RELATIVE hrefs;
        # a bare filename would be treated by uv/pip as a local file path.
        html = '<html><body><a href="torch-2.6.0%2Brocm7.1.0-cp312-cp312-linux_x86_64.whl">x</a></body></html>'
        index_url = "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.1/"
        asset = select_wheel_from_index_html(
            html, "torch", "cp312", rocm_hint="rocm7.1", html_index_url=index_url
        )
        assert asset is not None
        assert asset.url.startswith("https://repo.radeon.com/rocm/manylinux/rocm-rel-7.1/")
        assert asset.url.endswith(".whl")
        # '+' may stay percent-encoded (valid in URLs) or be decoded; both work.
        assert "rocm7.1.0" in asset.url

    def test_plan_pins_all_packages(self) -> None:
        html = make_index_html(
            [
                "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
                "torchaudio-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            ]
        )
        release = make_ct2_wheel_asset_payload("v4.9.0", abi="cp312")
        result = resolve_plan(
            "6.4.1", "cp312", "gfx1030", fetcher=self._fetcher(html, release)
        )
        assert result.pins == {
            "torch": "2.7.1+rocm6.4",
            "torchaudio": "2.7.1+rocm6.4",
            "ctranslate2": "4.9.0+rocm6.4",
        }
        assert result.gfx == "gfx1030"
        assert result.warnings == ()

    def test_plan_warns_on_untested_abi(self) -> None:
        html = make_index_html([])
        release = make_release_payload("v4.9.0")
        result = resolve_plan("6.4.1", "cp39", fetcher=self._fetcher(html, release))
        assert any("outside the tested range" in w for w in result.warnings)


class TestConstraints:
    def _result(self) -> ResolutionResult:
        torch = WheelAsset("torch", "2.7.1+rocm6.4", "u", "f", "cp312", "amd-index")
        audio = WheelAsset("torchaudio", "2.7.1+rocm6.4", "u", "f", "cp312", "amd-index")
        ct2 = WheelAsset("ctranslate2", "4.9.0", "u", "f", "cp312", "github-release")
        return ResolutionResult(
            torch=torch,
            torchaudio=audio,
            ctranslate2=ct2,
            rocm_version="6.4.1",
            python_abi="cp312",
            gfx="gfx1030",
        )

    def test_render_constraints_contains_exact_pins(self) -> None:
        text = render_constraints(self._result())
        assert "torch==2.7.1+rocm6.4" in text
        assert "torchaudio==2.7.1+rocm6.4" in text
        assert "ctranslate2==4.9.0" in text
        assert "torchvision" in text  # mentioned in exclusion comment
        # torchvision must never be an active pin:
        for line in text.splitlines():
            if not line.startswith("#"):
                assert not line.startswith("torchvision")

    def test_render_constraints_skips_empty_versions(self) -> None:
        # Regression: index-based torchaudio resolves with version="" -- an
        # empty `pkg==` line breaks pip/uv constraint parsing (E2E failure).
        audio_empty = WheelAsset("torchaudio", "", "u", "", "cp312", "pytorch-index")
        result = ResolutionResult(
            torch=self._result().torch,
            torchaudio=audio_empty,
            ctranslate2=self._result().ctranslate2,
            rocm_version="7.1.1",
            python_abi="cp312",
            gfx="gfx1201",
        )
        assert "torchaudio" not in result.pins
        text = render_constraints(result)
        assert "torchaudio==" not in text
        assert "torch==2.7.1+rocm6.4" in text
        assert "ctranslate2==4.9.0" in text
        for line in text.splitlines():
            if not line.startswith("#"):
                assert not line.rstrip().endswith("=="), f"empty pin in: {line!r}"

    def test_render_constraints_no_torchaudio_when_absent(self) -> None:
        result = self._result()
        result_no_audio = ResolutionResult(
            torch=result.torch,
            torchaudio=None,
            ctranslate2=result.ctranslate2,
            rocm_version=result.rocm_version,
            python_abi=result.python_abi,
            gfx=result.gfx,
        )
        assert "torchaudio" not in result_no_audio.pins
        text = render_constraints(result_no_audio)
        assert "torchaudio==" not in text

    def test_write_constraints_to_disk(self, tmp_path) -> None:
        path = tmp_path / "constraints.txt"
        content = write_constraints(self._result(), path)
        assert path.read_text(encoding="utf-8") == content
        assert "torch==2.7.1+rocm6.4" in content


class TestErrorHelpers:
    def test_parse_http_error_rate_limit(self) -> None:
        exc = GitHubRateLimitError("limited", hint="wait")
        text = parse_http_error(exc)
        assert "limited" in text
        assert "wait" in text

    def test_parse_http_error_network(self) -> None:
        text = parse_http_error(NetworkError("offline"))
        assert "offline" in text
        assert "--offline" in text

    def test_parse_http_error_generic(self) -> None:
        assert parse_http_error(ValueError("x")) == "x"

    def test_default_fetcher_rejects_invalid_url(self) -> None:
        with pytest.raises(NetworkError):
            default_fetcher("not-a-url", timeout=1)
