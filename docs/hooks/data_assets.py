"""MkDocs hook: publish single-source datasets from docs/figures/ for the explorers.

``docs/figures/`` is excluded from the build (``exclude_docs``), but an explorer that reads a
dataset in the browser needs the file in the built site. Committing a copy under
``docs/assets/`` would make two sources that can drift, so this hook adds each dataset to the
build's file map instead, at a fixed site path, backed by the source file itself: MkDocs copies
it byte for byte into ``site/<published path>``.

``DATASETS`` maps the published path (relative to the site root, what the explorer fetches) to
the source path (relative to ``docs/``):

* ``assets/data/litho_tools.csv`` <- ``figures/history/litho_tools.csv`` — the tool data set behind every history chart, read by ``docs/javascripts/explore/tools.js`` on
  ``history/tool-data.md``.

A missing source, or a file already present at a published path (a committed copy), stops the
build with a ``PluginError``, so ``mkdocs build --strict`` fails rather than shipping a stale or
absent dataset. One copy is allowed: the built site that ``scripts/publish.sh`` stages in ``docs/`` of
the published repository holds the dataset too. ``exclude_docs`` lists that path, and an excluded copy
is replaced by the source here. Tests: ``docs/hooks/test_data_assets.py`` (``python -m pytest docs/hooks``).
"""

from __future__ import annotations

from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files, InclusionLevel

#: published path (site-root relative) -> source path (docs_dir relative)
DATASETS: dict[str, str] = {
    "assets/data/litho_tools.csv": "figures/history/litho_tools.csv",
}


def dataset_files(config, datasets: dict[str, str] | None = None) -> list[File]:
    """One generated ``File`` per dataset, backed by its source file under ``docs_dir``."""
    docs = Path(config["docs_dir"])
    out = []
    for dest, src in (DATASETS if datasets is None else datasets).items():
        path = docs / src
        if not path.is_file():
            raise PluginError(f"data_assets: dataset source docs/{src} (published as {dest}) does not exist")
        out.append(File.generated(config, dest, abs_src_path=str(path), inclusion=InclusionLevel.NOT_IN_NAV))
    return out


def add_datasets(files: Files, config, datasets: dict[str, str] | None = None) -> Files:
    """Add the dataset files to ``files``; a file already at a published path is a committed copy: refuse it,
    unless ``exclude_docs`` lists it (the staged build of the published repository), then the source wins."""
    for f in dataset_files(config, datasets):
        existing = files.get_file_from_path(f.src_uri)
        if existing is not None and existing.inclusion.is_excluded():
            files.remove(existing)
        elif existing is not None:
            raise PluginError(
                f"data_assets: docs/{f.src_uri} exists, but that path is published from "
                f"{Path(f.abs_src_path).relative_to(Path(config['docs_dir'])).as_posix()}; delete the copy (one source per dataset)"
            )
        files.append(f)
    return files


def on_files(files: Files, config, **kwargs) -> Files:
    return add_datasets(files, config)
