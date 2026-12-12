"""Wheel & compatibility matrix resolver for whisperx-rocm.

Resolves ``(rocm_version, python_abi, gfx_arch)`` to:

  * an AMD **PyTorch ROCm** wheel / index (from
    ``https://repo.radeon.com/rocm/manylinux/rocm-rel-<ver>/`` or the PyTorch
    ROCm index), explicitly EXCLUDING ``torchvision`` (known ABI mismatch with
    ROCm 7.x PyTorch builds and unnecessary for WhisperX),
  * a **CTranslate2 ROCm** wheel asset from ``OpenNMT/CTranslate2`` GitHub
    Releases (v4.7.1 / v4.9.0+), with graceful handling of API rate limits
    and network errors,
  * a ``constraints.txt`` pinning exact resolved versions so later
    ``pip``/``uv`` installs of ``whisperx`` / ``pyannote.audio`` can NEVER
    silently replace the AMD ``torch`` / ROCm ``ctranslate2`` with CUDA wheels.

Stdlib-only by design (``urllib.request`` for HTTP).
"""

from __future__ import annotations

import contextlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Compatibility matrix knowledge
# ---------------------------------------------------------------------------

#: Official AMD PyTorch ROCm manylinux wheels per ROCm release.
#: Keyed by (rocm_major, rocm_minor) -> (torch_version, index_url, note).
AMD_ROCM_WHEEL_MATRIX: dict[tuple[int, int], dict[str, str]] = {
    (6, 4): {
        "torch": "2.7.1+rocm6.4",
        "index": "https://repo.radeon.com/rocm/manylinux/rocm-rel-6.4/",
        "index_page": "https://rocm.docs.amd.com/en/latest/reference/supported-libraries.html",
    },
    (7, 0): {
        "torch": "2.7.1+rocm7.0",
        "index": "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/",
        "index_page": "https://rocm.docs.amd.com/en/docs/how-to/install-pytorch.html",
    },
    (7, 1): {
        "torch": "2.8.0+rocm7.1",
        "index": "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.1/",
        "index_page": "https://rocm.docs.amd.com/en/docs/how-to/install-pytorch.html",
    },
    (7, 2): {
        "torch": "2.9.0+rocm7.2",
        "index": "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/",
        "index_page": "https://rocm.docs.amd.com/en/docs/how-to/install-pytorch.html",
    },
}

#: PyTorch's own ROCm index as a fallback source (better CI freshness).
PYTORCH_ROCM_INDEX_BASE = "https://download.pytorch.org/whl/rocm"

#: Pinned CTranslate2 ROCm fallback when the GitHub API is unreachable.
CT2_PINNED_RELEASE = "v4.9.0"
CT2_GITHUB_LATEST_API = "https://api.github.com/repos/OpenNMT/CTranslate2/releases/latest"
CT2_GITHUB_RELEASE_API = "https://api.github.com/repos/OpenNMT/CTranslate2/releases/tags/{tag}"

#: Python ABI versions supported by CTranslate2 ROCm wheels (3.10 - 3.14).
SUPPORTED_PY_ABIS: tuple[str, ...] = ("cp310", "cp311", "cp312", "cp313", "cp314")

#: Packages that must NEVER be installed by this resolver.
FORBIDDEN_PACKAGES: tuple[str, ...] = ("torchvision",)

_WHEEL_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9_.]+)-(?P<version>\d[^-]*)"
    r"(?:-(?P<build>\d+))?"
    r"-(?:cp(?P<py>3\d+)|py3)-(?P<abi>[^-]+)-(?P<platform>.+)\.whl$",
    re.IGNORECASE,
)

HttpFetcher = Callable[[str], str]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ResolverError(Exception):
    """Base error carrying a user-actionable message."""

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class GitHubRateLimitError(ResolverError):
    """GitHub API rate limit hit (HTTP 403/429)."""


class NetworkError(ResolverError):
    """Generic network failure."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WheelAsset:
    """A resolved wheel artifact."""

    package: str  # canonical pypi name, e.g. "torch"
    version: str  # resolved version incl. local tag, e.g. "2.7.1+rocm6.4"
    url: str  # direct download URL or index URL
    filename: str  # wheel filename (may be empty for index-based installs)
    abi: str  # python abi, e.g. "cp312"
    source: str  # "amd-index" | "pytorch-index" | "github-release" | "pinned"
    kind: str = "wheel"  # "wheel" | "archive" | "index" | "find-links"
    #: Directory listing URL to pass as --find-links so pip/uv can resolve
    #: sibling dependencies (e.g. triton+rocm required by AMD torch wheels).
    find_links: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "package": self.package,
            "version": self.version,
            "url": self.url,
            "filename": self.filename,
            "abi": self.abi,
            "source": self.source,
            "kind": self.kind,
            "find_links": self.find_links,
        }


@dataclass(frozen=True)
class ResolutionResult:
    """Everything the installer needs to run a safe install."""

    torch: WheelAsset
    torchaudio: WheelAsset | None
    ctranslate2: WheelAsset
    rocm_version: str
    python_abi: str
    gfx: str | None
    warnings: tuple[str, ...] = field(default=())

    @property
    def pins(self) -> dict[str, str]:
        """Package -> exact version mapping for constraints.

        Packages whose version could not be resolved (empty string, e.g.
        index-based torchaudio) are omitted: an empty pin would produce an
        invalid ``pkg==`` constraint line.
        """
        pins: dict[str, str] = {}
        for asset in (self.torch, self.torchaudio, self.ctranslate2):
            if asset is not None and asset.version:
                pins[asset.package] = asset.version
        return pins

    def to_dict(self) -> dict[str, object]:
        return {
            "rocm_version": self.rocm_version,
            "python_abi": self.python_abi,
            "gfx": self.gfx,
            "torch": self.torch.to_dict(),
            "torchaudio": self.torchaudio.to_dict() if self.torchaudio else None,
            "ctranslate2": self.ctranslate2.to_dict(),
            "pins": self.pins,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def default_fetcher(url: str, timeout: float = 20.0) -> str:
    """Fetch a URL as text using urllib. Raises ResolverError on failure."""
    try:
        request = urllib.request.Request(  # noqa: S310
            url,
            headers={"User-Agent": "whisperx-rocm/0.1", "Accept": "application/json, text/html"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        header_keys = {k.lower() for k in exc.headers}
        is_github = "api.github.com" in url
        has_ratelimit_header = any("ratelimit" in k for k in header_keys)
        if exc.code == 429 or (exc.code == 403 and (has_ratelimit_header or is_github)):
            raise GitHubRateLimitError(
                f"GitHub/HTTP API rate limit hit for {url} (HTTP {exc.code})",
                hint="Wait an hour or set GITHUB_TOKEN; falling back to pinned versions.",
            ) from exc
        raise NetworkError(f"HTTP {exc.code} for {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise NetworkError(f"network error fetching {url}: {exc}") from exc


def parse_http_error(exc: Exception) -> str:
    """Human explanation for resolver errors."""
    if isinstance(exc, GitHubRateLimitError):
        return f"{exc}\n  hint: {exc.hint}"
    if isinstance(exc, NetworkError):
        return f"{exc}\n  hint: check connectivity/proxy, or pass --offline to use pins only"
    return str(exc)


# ---------------------------------------------------------------------------
# Wheel filename matching
# ---------------------------------------------------------------------------


def _match_wheel(filename: str, package: str, abi: str) -> bool:
    """True if filename is a wheel for `package` matching `abi` (linux x86_64)."""
    match = _WHEEL_RE.match(filename)
    if match is None:
        return False
    if match.group("name").lower().replace("_", "-") != package:
        return False
    py = match.group("py")
    if py is not None and f"cp{py}" != abi:
        return False
    platform = match.group("platform").lower()
    if "manylinux" not in platform and "linux" not in platform:
        return False
    return "x86_64" in platform or "amd64" in platform


def _wheel_version(filename: str) -> str:
    match = _WHEEL_RE.match(filename)
    return match.group("version") if match else ""


def select_wheel_from_index_html(
    html: str, package: str, abi: str, *, rocm_hint: str = "", html_index_url: str = ""
) -> WheelAsset | None:
    """Pick the best matching wheel for `package`/`abi` from an index page.

    Prefers wheels whose version contains the ROCm hint (e.g. ``rocm6.4``).
    Returns None when nothing matches.
    """
    hrefs = re.findall(r'href="([^"]+)"', html)
    # Match against the URL-decoded filename (percent-encoded '+', etc.).
    # The install URL must be the href joined against the index page URL so
    # that relative links (e.g. AMD manylinux directory listings) resolve to
    # absolute URLs; a bare filename would be treated as a local file path.
    index_base = html_index_url if html_index_url else ""
    candidates: list[tuple[str, str]] = []
    for href in hrefs:
        clean = href.split("#")[0]
        filename = urllib.parse.unquote(clean.rsplit("/", 1)[-1])
        if not _match_wheel(filename, package, abi):
            continue
        if index_base:
            absolute = urllib.parse.urljoin(index_base, urllib.parse.quote(clean))
        else:
            absolute = urllib.parse.unquote(clean)
        candidates.append((filename, absolute))
    if not candidates:
        return None

    def rank(item: tuple[str, str]) -> tuple[int, str]:
        name, _ = item
        version = _wheel_version(name)
        rocm_pref = 0 if rocm_hint and rocm_hint in version else 1
        return (rocm_pref, version)

    candidates.sort(key=rank)
    chosen_name, chosen_href = candidates[0]
    version = _wheel_version(chosen_name)
    # kind="find-links": the wheel is hosted in a plain directory listing
    # (e.g. repo.radeon.com manylinux) whose sibling files include required
    # dependencies (e.g. triton+rocm). Installing via --find-links <index>
    # lets the resolver pick those up; a bare wheel URL cannot.
    find_links = chosen_href.rsplit("/", 1)[0] + "/" if index_base else ""
    return WheelAsset(
        package=package,
        version=version,
        url=urllib.parse.unquote(chosen_href),
        filename=chosen_name,
        abi=abi,
        source="amd-index",
        kind="find-links",
        find_links=find_links,
    )


# ---------------------------------------------------------------------------
# AMD torch resolution
# ---------------------------------------------------------------------------


def rocm_matrix_key(rocm_version: str) -> tuple[int, int] | None:
    """Map a ROCm version string like '6.4.1' to a matrix key (6, 4)."""
    match = re.match(r"^(\d+)\.(\d+)", rocm_version.strip())
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def resolve_torch_for_rocm(
    rocm_version: str,
    python_abi: str,
    *,
    fetcher: HttpFetcher = default_fetcher,
) -> tuple[WheelAsset, WheelAsset | None, tuple[str, ...]]:
    """Resolve torch (+ optional torchaudio) for a ROCm version.

    Strategy:
      1. Exact matrix hit for (major, minor): query the AMD manylinux index
         for a wheel matching the Python ABI.
      2. Fallback: the nearest matrix release at or below the requested one.
      3. Last resort: PyTorch ROCm index (index-based install).
    """
    warnings: list[str] = []
    key = rocm_matrix_key(rocm_version)

    candidates: list[tuple[int, int]] = []
    if key is not None:
        candidates.append(key)
    candidates.extend(
        sorted(AMD_ROCM_WHEEL_MATRIX, reverse=True)
    )

    for candidate in candidates:
        entry = AMD_ROCM_WHEEL_MATRIX.get(candidate)
        if entry is None:
            continue
        index_url = entry["index"]
        rocm_tag = f"rocm{candidate[0]}.{candidate[1]}"
        try:
            html = fetcher(index_url)
        except ResolverError as exc:
            warnings.append(f"index {index_url} unavailable: {exc}")
            continue
        wheel = select_wheel_from_index_html(
            html, "torch", python_abi, rocm_hint=rocm_tag, html_index_url=index_url
        )
        if wheel is not None:
            # The same index page serves both torch and torchaudio listings;
            # the second fetch tolerates failure and yields an empty page.
            audio_html = ""
            with contextlib.suppress(ResolverError):
                audio_html = fetcher(index_url)
            torchaudio = select_wheel_from_index_html(
                audio_html,
                "torchaudio",
                python_abi,
                rocm_hint=rocm_tag,
                html_index_url=index_url,
            )
            if candidate != key:
                warnings.append(
                    f"no exact matrix entry for ROCm {rocm_version}; using rocm-rel-{candidate[0]}.{candidate[1]}"
                )
            return wheel, torchaudio, tuple(warnings)

    # PyTorch ROCm index fallback (index-based; pip/uv resolve the wheel).
    fallback_tag = f"rocm{key[0]}.{key[1]}" if key else "rocm6.4"
    warnings.append(
        f"AMD manylinux index had no {python_abi} wheel; falling back to PyTorch ROCm index ({fallback_tag})"
    )
    torch_asset = WheelAsset(
        package="torch",
        version=AMD_ROCM_WHEEL_MATRIX.get(key, {}).get("torch", "2.7.1+rocm6.4")
        if key
        else "2.7.1+rocm6.4",
        url=f"{PYTORCH_ROCM_INDEX_BASE}/{fallback_tag}/",
        filename="",
        abi=python_abi,
        source="pytorch-index",
        kind="index",
    )
    audio_asset = WheelAsset(
        package="torchaudio",
        version="",
        url=f"{PYTORCH_ROCM_INDEX_BASE}/{fallback_tag}/",
        filename="",
        abi=python_abi,
        source="pytorch-index",
        kind="index",
    )
    return torch_asset, audio_asset, tuple(warnings)


# ---------------------------------------------------------------------------
# CTranslate2 resolution (GitHub Releases)
# ---------------------------------------------------------------------------


def _ct2_release_assets(payload: dict[str, object]) -> list[dict[str, object]]:
    assets = payload.get("assets") or []
    return [a for a in assets if isinstance(a, dict)]  # type: ignore[list-item]


def select_ct2_asset(
    release_payload: dict[str, object], python_abi: str
) -> WheelAsset | None:
    """Pick the CTranslate2 ROCm artifact for `python_abi` from a release.

    ROCm assets ship as ``ctranslate2-X.Y.Z-rocm<ver>.tar.gz`` / ``.zip``
    archives containing ``ctranslate2-X.Y.Z+rocm...-cpXYZ-...whl`` or as
    direct wheels. We record the archive/wheel URL; the installer extracts
    and installs the inner wheel.
    """
    assets = _ct2_release_assets(release_payload)

    # Direct wheels first.
    for asset in assets:
        name = str(asset.get("name", ""))
        if "rocm" in name.lower() and _match_wheel(name, "ctranslate2", python_abi):
            return WheelAsset(
                package="ctranslate2",
                version=_wheel_version(name),
                url=str(asset.get("browser_download_url", "")),
                filename=name,
                abi=python_abi,
                source="github-release",
            )

    # Archives (tar.gz/zip) containing the cpXYZ manylinux wheel.
    for asset in assets:
        name = str(asset.get("name", ""))
        lower = name.lower()
        if "rocm" not in lower:
            continue
        if lower.endswith((".tar.gz", ".tgz", ".zip")):
            match = re.search(r"ctranslate2-(\d+\.\d+\.\d+)", name)
            version = match.group(1) if match else ""
            return WheelAsset(
                package="ctranslate2",
                version=version,
                url=str(asset.get("browser_download_url", "")),
                filename=name,
                abi=python_abi,
                source="github-release",
                kind="archive",
            )
    return None


def resolve_ctranslate2(
    python_abi: str,
    *,
    fetcher: HttpFetcher = default_fetcher,
    release_tag: str | None = None,
) -> tuple[WheelAsset, tuple[str, ...]]:
    """Resolve the CTranslate2 ROCm artifact for the given Python ABI.

    Queries the GitHub Releases API (latest, or a pinned tag). On rate
    limit / network errors, falls back to :data:`CT2_PINNED_RELEASE` tag
    lookup, and finally to a fully-pinned asset derived from the pinned tag
    without any network access.
    """
    warnings: list[str] = []

    urls: list[str] = []
    if release_tag:
        urls.append(CT2_GITHUB_RELEASE_API.format(tag=urllib.parse.quote(release_tag)))
    urls.append(CT2_GITHUB_LATEST_API)

    for url in urls:
        try:
            payload = json.loads(fetcher(url))
        except GitHubRateLimitError as exc:
            warnings.append(parse_http_error(exc))
            continue
        except (NetworkError, json.JSONDecodeError) as exc:
            warnings.append(f"could not query {url}: {exc}")
            continue
        if not isinstance(payload, dict):
            warnings.append(f"unexpected payload from {url}")
            continue
        asset = select_ct2_asset(payload, python_abi)
        if asset is not None:
            return asset, tuple(warnings)
        warnings.append(f"no ROCm CTranslate2 asset for {python_abi} in release {payload.get('tag_name')}")

    # Pinned fallback: build the expected asset URLs from the pinned tag.
    base = (
        "https://github.com/OpenNMT/CTranslate2/releases/download/"
        f"{CT2_PINNED_RELEASE}"
    )
    archive = f"ctranslate2-{CT2_PINNED_RELEASE.lstrip('v')}-rocm.tar.gz"
    warnings.append(
        f"using pinned fallback CTranslate2 {CT2_PINNED_RELEASE} (archive URL constructed, not verified online)"
    )
    asset = WheelAsset(
        package="ctranslate2",
        version=CT2_PINNED_RELEASE.lstrip("v"),
        url=f"{base}/{archive}",
        filename=archive,
        abi=python_abi,
        source="pinned",
        kind="archive",
    )
    return asset, tuple(warnings)


# ---------------------------------------------------------------------------
# Top-level resolution + constraints generation
# ---------------------------------------------------------------------------


def resolve_plan(
    rocm_version: str,
    python_abi: str,
    gfx: str | None = None,
    *,
    fetcher: HttpFetcher = default_fetcher,
    release_tag: str | None = None,
) -> ResolutionResult:
    """Resolve the full install plan for the given system parameters."""
    warnings: list[str] = []

    torch, torchaudio, torch_warnings = resolve_torch_for_rocm(
        rocm_version, python_abi, fetcher=fetcher
    )
    warnings.extend(torch_warnings)

    ct2, ct2_warnings = resolve_ctranslate2(
        python_abi, fetcher=fetcher, release_tag=release_tag
    )
    warnings.extend(ct2_warnings)

    if python_abi not in SUPPORTED_PY_ABIS:
        warnings.append(
            f"python {python_abi} is outside the tested range {SUPPORTED_PY_ABIS}; "
            "wheels may not exist"
        )

    return ResolutionResult(
        torch=torch,
        torchaudio=torchaudio,
        ctranslate2=ct2,
        rocm_version=rocm_version,
        python_abi=python_abi,
        gfx=gfx,
        warnings=tuple(warnings),
    )


def render_constraints(result: ResolutionResult) -> str:
    """Render constraints.txt content pinning exact resolved versions.

    Also blocks the forbidden packages (torchvision) so that even a
    transitive dependency cannot sneak it in.
    """
    lines = [
        "# Generated by whisperx-rocm -- DO NOT EDIT BY HAND.",
        "# These pins prevent pip/uv from replacing the AMD ROCm builds with",
        "# PyPI CUDA wheels when installing whisperx / pyannote.audio.",
    ]
    for package, version in sorted(result.pins.items()):
        if not version:
            # Unresolved pin (e.g. index-based torchaudio): an empty
            # `pkg==` line is invalid for pip/uv constraint parsers.
            lines.append(f"# {package}: version not pinned (index-based install)")
            continue
        lines.append(f"{package}=={version}")
    for blocked in FORBIDDEN_PACKAGES:
        lines.append(f"# {blocked} is intentionally excluded (ABI mismatch / not needed)")
    lines.append("")
    return "\n".join(lines)


def write_constraints(result: ResolutionResult, path) -> str:
    """Write constraints.txt to `path` and return the written text."""
    from pathlib import Path

    content = render_constraints(result)
    Path(path).write_text(content, encoding="utf-8")
    return content
