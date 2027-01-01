from __future__ import annotations

import json
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

BANNED_UNTRUSTED_PATTERNS = (
    r"\bopenair\b",
    r"\bmit[\s_-]+ir\b",
    r"\bmcdermott\b",
    r"\byork\s+minster\b",
    r"\bely\s+cathedral\b",
    r"\b4040994\b",
    r"\b5150020\b",
    r"\bcc-by-nc\b",
    r"\bby-nc\b",
    r"\bnon-?commercial\b",
    r"\bvoxceleb\b",
)

BANNED_SA_PATTERNS = (
    r"\bcc-by-sa\b",
    r"\bby-sa\b",
    r"\bsharealike\b",
    r"\bvocalsound\b",
)


def _canonical_version() -> str:
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ver = pyproj["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", ver), f"Invalid semver in pyproject.toml: {ver!r}"
    return ver


def _extract_dunder_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, flags=re.MULTILINE)
    assert m is not None, f"Missing __version__ in {path}"
    return m.group(1)


def _assert_no_patterns(text: str, patterns: tuple[str, ...], label: str) -> None:
    hits = [pat for pat in patterns if re.search(pat, text, flags=re.IGNORECASE)]
    assert not hits, f"Forbidden provenance pattern(s) {hits} found in {label}"


def test_release_version_parity_across_all_manifests_and_docs() -> None:
    ver = _canonical_version()

    assert _extract_dunder_version(ROOT / "python" / "vocal_cues" / "__init__.py") == ver

    for rel in (
        "packages/vocal-cues-web/package.json",
        "packages/vocal-cues-edge/package.json",
    ):
        pkg = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert pkg["version"] == ver, f"{rel} version {pkg['version']!r} != {ver!r}"

    lk_dir = ROOT / "packages" / "livekit-plugins-vocal-cues"
    lk_proj = tomllib.loads((lk_dir / "pyproject.toml").read_text(encoding="utf-8"))
    if "version" in lk_proj["project"]:
        lk_ver = lk_proj["project"]["version"]
    else:
        ver_rel = lk_proj["tool"]["hatch"]["version"]["path"]
        lk_ver = _extract_dunder_version(lk_dir / ver_rel)
    assert lk_ver == ver, f"livekit-plugins-vocal-cues version {lk_ver!r} != {ver!r}"
    assert f"vocal-cues>={ver}" in lk_proj["project"]["dependencies"], (
        f"livekit-plugins-vocal-cues must require vocal-cues>={ver}"
    )

    model_card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    mc_h1 = re.search(r"^#\s+Model Card:\s+vocal-cues\s+\(v([^)]+)\)\s*$", model_card, flags=re.MULTILINE)
    assert mc_h1 is not None, "Missing H1 version header in MODEL_CARD.md"
    assert mc_h1.group(1) == ver, f"MODEL_CARD.md header v{mc_h1.group(1)} != v{ver}"

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    cl_top = re.search(r"^##\s+(\d+\.\d+\.\d+)\b", changelog, flags=re.MULTILINE)
    assert cl_top is not None, "Missing top release heading in CHANGELOG.md"
    assert cl_top.group(1) == ver, f"CHANGELOG.md top heading {cl_top.group(1)} != {ver}"

    cfg = json.loads((ROOT / "demo_bundle" / "config.json").read_text(encoding="utf-8"))
    assert cfg["bundle_version"].startswith(f"v{ver}-"), f"demo_bundle/config.json mismatch: {cfg['bundle_version']}"

    contract = (ROOT / "demo_bundle" / "CONTRACT.md").read_text(encoding="utf-8")
    assert f"`vocal-cues` v{ver}" in contract.splitlines()[0], f"demo_bundle/CONTRACT.md H1 mismatch: {contract.splitlines()[0]}"

    fixture = json.loads((ROOT / "demo_bundle" / "fixtures" / "parity_fixture.json").read_text(encoding="utf-8"))
    assert fixture["bundle_version"].startswith(f"v{ver}-"), (
        f"demo_bundle/fixtures/parity_fixture.json mismatch: {fixture['bundle_version']}"
    )


def test_playground_strictly_cc0_ccby_and_zero_untrusted_provenance() -> None:
    pg_dir = ROOT / "playground"
    pg_patterns = BANNED_UNTRUSTED_PATTERNS + BANNED_SA_PATTERNS + (r"sampling\+",)

    for path in sorted(pg_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".json", ".html", ".js", ".css", ".md", ".txt"}:
            _assert_no_patterns(path.read_text(encoding="utf-8"), pg_patterns, str(path.relative_to(ROOT)))

    clips = json.loads((pg_dir / "clips.json").read_text(encoding="utf-8"))
    assert len(clips) >= 3
    for clip in clips:
        wav_path = (pg_dir / clip["wav"]).resolve()
        assert wav_path.is_file(), f"Missing playground clip audio: {clip['wav']}"
        credit = clip.get("credit", "")
        assert "CC0" in credit or "CC BY 4.0" in credit, f"Unexpected playground credit: {credit!r}"
        _assert_no_patterns(credit, pg_patterns, f"playground/clips.json:{clip['id']}")


def test_demo_bundle_strictly_zero_sa_and_readme_zero_untrusted_provenance() -> None:
    strict_demo_patterns = BANNED_UNTRUSTED_PATTERNS + BANNED_SA_PATTERNS + (r"sampling\+",)

    for rel in (
        "demo_bundle/config.json",
        "demo_bundle/samples/manifest.json",
        "demo_bundle/fixtures/parity_fixture.json",
    ):
        _assert_no_patterns((ROOT / rel).read_text(encoding="utf-8"), strict_demo_patterns, rel)

    contract = (ROOT / "demo_bundle" / "CONTRACT.md").read_text(encoding="utf-8")
    _assert_no_patterns(
        contract,
        BANNED_UNTRUSTED_PATTERNS + (r"\bcc-by-sa\b", r"\bby-sa\b", r"\bsharealike\b", r"sampling\+"),
        "demo_bundle/CONTRACT.md",
    )

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    _assert_no_patterns(readme, BANNED_UNTRUSTED_PATTERNS, "README.md")
    assert not re.search(r"/blob/[^\s)]*\.mp4", readme), "README.md must not contain /blob/*.mp4 links"
    assert "docs/assets/vocal-cues-hero.webp" in readme, "README.md must embed docs/assets/vocal-cues-hero.webp"
    assert "https://lumonopolis.github.io/vocal-cues/showcase/" in readme
    hero_webp = ROOT / "docs" / "assets" / "vocal-cues-hero.webp"
    assert hero_webp.is_file() and hero_webp.stat().st_size < int(4.5 * 1024 * 1024), (
        f"Hero WebP missing or >= 4.5 MB: {hero_webp}"
    )

    showcase_html = (ROOT / "docs" / "showcase" / "index.html").read_text(encoding="utf-8")
    _assert_no_patterns(showcase_html, strict_demo_patterns, "docs/showcase/index.html")
    for asset in ("vocal-cues.mp4", "vocal-cues.vtt", "vocal-cues.jpg"):
        assert asset in showcase_html, f"docs/showcase/index.html missing {asset}"
        assert (ROOT / "docs" / "assets" / asset).is_file(), f"Missing docs/assets/{asset}"

    for line in readme.splitlines():
        if re.search(r"sampling\+", line, flags=re.IGNORECASE):
            assert re.search(r"dropped|excluded|no\b", line, flags=re.IGNORECASE), (
                f"Non-exclusion Sampling+ mention in README.md: {line!r}"
            )

    manifest = json.loads((ROOT / "demo_bundle" / "samples" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 5
    for entry in manifest:
        assert (ROOT / "demo_bundle" / "samples" / entry["file"]).is_file(), f"Missing sample: {entry['file']}"
        srcs = [str(s) for s in entry.get("sources", [])]
        assert srcs and not any(s.startswith("vs_") for s in srcs), f"Forbidden VocalSound source in {entry['file']}: {srcs}"
        attr = entry.get("attribution", "")
        assert "CC-BY-4.0" in attr or "CC0-1.0" in attr, f"Unexpected attribution for {entry['file']}: {attr!r}"
        _assert_no_patterns(attr, strict_demo_patterns, f"demo_bundle/samples/manifest.json:{entry['file']}")

    audit = json.loads((ROOT / "demo_bundle" / "license_audit.json").read_text(encoding="utf-8"))
    whitelist = audit.get("allowed_whitelist", [])
    assert whitelist, "Empty allowed_whitelist in demo_bundle/license_audit.json"
    for url in whitelist:
        assert re.search(r"/(publicdomain/zero/1\.0|licenses/by/(3\.0|4\.0))/?$", url), (
            f"Non-permissive license URL in allowed_whitelist: {url!r}"
        )
    assert audit.get("dropped_dev", 0) > 0 and audit.get("dropped_eval", 0) > 0

    bundled = audit.get("bundled_audio", {})
    assert bundled.get("zero_sharealike_in_bundled_audio") is True
    bundled_files = bundled.get("files", {})
    expected_wavs = {f"samples/{p.name}" for p in (ROOT / "demo_bundle" / "samples").glob("*.wav")} | {
        f"fixtures/{p.name}" for p in (ROOT / "demo_bundle" / "fixtures").glob("*.wav")
    }
    assert expected_wavs.issubset(bundled_files.keys()), f"Unaudited bundled WAVs: {expected_wavs - set(bundled_files)}"
    for rel_wav, info in bundled_files.items():
        _assert_no_patterns(json.dumps(info), strict_demo_patterns, f"demo_bundle/license_audit.json:{rel_wav}")
        assert all(lic in {"CC0-1.0", "CC-BY-4.0"} for lic in info.get("licenses", [])), (
            f"Non-CC0/CC-BY-4.0 bundled license for {rel_wav}: {info}"
        )
