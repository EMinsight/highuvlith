"""Tests for data_assets.py. Run: python -m pytest docs/hooks -q"""

from __future__ import annotations

from pathlib import Path

import pytest
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files, get_files

import data_assets
from data_assets import DATASETS, add_datasets, on_files

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


# the repository's own exclusions: docs/figures/ is not part of the site, and in the published repository
# docs/assets/data/ belongs to the staged build (scripts/publish.sh)
EXCLUDE = "figures/\nhooks/\n"
EXCLUDE_STAGED = EXCLUDE + "/assets/data/\n"


def _config(docs_dir: Path, site_dir: Path, hook: bool = False, exclude: str = EXCLUDE) -> MkDocsConfig:
    cfg = MkDocsConfig(config_file_path=str(ROOT / "mkdocs.yml"))
    cfg.load_dict({
        "site_name": "test",
        "docs_dir": str(docs_dir),
        "site_dir": str(site_dir),
        "exclude_docs": exclude,
        "hooks": [str(ROOT / "docs/hooks/data_assets.py")] if hook else [],
    })
    errors, warnings = cfg.validate()
    assert not errors, errors
    # File.generated records the running plugin; outside a build no event is running
    cfg.plugins._current_plugin = None
    return cfg


def test_published_csv_is_byte_identical_to_the_source(tmp_path: Path) -> None:
    # loaded through mkdocs.yml-style `hooks:` and run as MkDocs runs the event
    cfg = _config(DOCS, tmp_path / "site", hook=True, exclude=EXCLUDE_STAGED)
    files = cfg.plugins.on_files(get_files(cfg), config=cfg)
    for dest, src in DATASETS.items():
        f = files.get_file_from_path(dest)
        assert f is not None, dest
        assert f.inclusion.is_included() and not f.is_documentation_page()
        assert f.url == dest  # what tools.js fetches, relative to the site root
        f.copy_file()
        out = tmp_path / "site" / dest
        assert out.read_bytes() == (DOCS / src).read_bytes()
        # the source itself stays excluded: the dataset is published once, at the published path
        assert not files.get_file_from_path(src).inclusion.is_included()


def test_the_tool_dataset_is_registered_and_present() -> None:
    assert DATASETS["assets/data/litho_tools.csv"] == "figures/history/litho_tools.csv"
    head = (DOCS / "figures/history/litho_tools.csv").read_text(encoding="utf-8").splitlines()[0]
    for column in ("year", "vendor", "model", "wavelength_nm", "na", "resolution_nm", "optics", "year_note"):
        assert column in head.split(","), column
    # no committed copy under docs/assets, except the staged build of the published repository
    assert not (DOCS / "assets/data/litho_tools.csv").exists() or (DOCS / "site-build.json").is_file()
    assert "\n  /assets/data/\n" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_missing_source_stops_the_build(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.md").write_text("# x\n", encoding="utf-8")
    cfg = _config(docs, tmp_path / "site")
    with pytest.raises(PluginError, match="does not exist"):
        add_datasets(get_files(cfg), cfg, {"assets/data/x.csv": "figures/x.csv"})


def test_a_committed_copy_is_refused(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "figures").mkdir(parents=True)
    (docs / "assets/data").mkdir(parents=True)
    (docs / "index.md").write_text("# x\n", encoding="utf-8")
    (docs / "figures/x.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (docs / "assets/data/x.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    cfg = _config(docs, tmp_path / "site")
    with pytest.raises(PluginError, match="one source per dataset"):
        add_datasets(get_files(cfg), cfg, {"assets/data/x.csv": "figures/x.csv"})


def test_the_staged_copy_of_the_published_repository_gives_way_to_the_source(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "figures").mkdir(parents=True)
    (docs / "assets/data").mkdir(parents=True)
    (docs / "index.md").write_text("# x\n", encoding="utf-8")
    (docs / "figures/x.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (docs / "assets/data/x.csv").write_text("a,b\n0,0\n", encoding="utf-8")  # an older build
    cfg = _config(docs, tmp_path / "site", exclude=EXCLUDE_STAGED)
    files = add_datasets(get_files(cfg), cfg, {"assets/data/x.csv": "figures/x.csv"})
    f = files.get_file_from_path("assets/data/x.csv")
    assert f is not None and f.inclusion.is_included()
    f.copy_file()
    assert (tmp_path / "site/assets/data/x.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_a_generated_dataset_is_copied_from_its_own_source(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "figures").mkdir(parents=True)
    (docs / "index.md").write_text("# x\n", encoding="utf-8")
    raw = 'a,b\r\n"q, with comma",é\r\n'.encode("utf-8")
    (docs / "figures/x.csv").write_bytes(raw)
    cfg = _config(docs, tmp_path / "site")
    files = add_datasets(get_files(cfg), cfg, {"assets/data/x.csv": "figures/x.csv"})
    f = files.get_file_from_path("assets/data/x.csv")
    assert isinstance(f, File) and isinstance(files, Files)
    f.copy_file()
    assert (tmp_path / "site/assets/data/x.csv").read_bytes() == raw  # CRLF and UTF-8 untouched


def test_the_hook_is_registered_in_mkdocs_yml() -> None:
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "- docs/hooks/data_assets.py" in text
    assert data_assets.on_files is on_files
