"""Tests for ``scripts/publish.sh``: run in temporary repositories, with a stand-in for ``mkdocs``.

A small project (with this repository's own ``.gitignore``) is published into a clone whose origin leads
nowhere. Run: ``python -m pytest scripts``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (shutil.which("git") and shutil.which("rsync")), reason="needs git and rsync")

MKDOCS = f"""#!{sys.executable}
# Stands in for `mkdocs build --site-dir SITE`: every x.md becomes x/index.html, other files are copied.
import pathlib, shutil, sys
docs, site = pathlib.Path("docs"), pathlib.Path(sys.argv[sys.argv.index("--site-dir") + 1])
if "BROKEN" in (docs / "index.md").read_text():
    sys.exit("WARNING - a broken page")
for src in sorted(p for p in docs.rglob("*") if p.is_file() and p.name != "requirements-docs.txt"):
    out = site / src.relative_to(docs)
    if src.suffix == ".md":
        out = out.with_suffix(".html") if src.stem == "index" else out.with_suffix("") / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
page = site / "index.html"
page.write_text('<meta name="generator" content="mkdocs-1.6.1, mkdocs-material-9.7.7">' + page.read_text())
(site / "assets/javascripts").mkdir(parents=True)
(site / "assets/javascripts/theme.js").write_text("theme")
"""
PROJECT = {
    "mkdocs.yml": "site_name: x\n",
    "docs/index.md": "home\n",
    "docs/requirements-docs.txt": "mkdocs==1.6.1\nmkdocs-material==9.7.7  # pinned\n",
    "docs/history/euv.md": "euv\n",
    "docs/assets/images/a figure.svg": "<svg/>\n",
    ".github/workflows/ci.yml": "name: CI\n",
    "crates/core/src/lib.rs": "// lib\n",
}
PRIVATE = ["CLAUDE.md", "up.sh", ".claude/settings.json", ".venv/bin/python", ".venv-docs/x", "target/debug/x", "python/_native.so"]
SITE = ["docs/index.html", "docs/history/euv/index.html", "docs/assets/javascripts/theme.js", "docs/.nojekyll", "docs/site-build.json"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def commit(repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "x")


def tracked(repo: Path) -> set[str]:
    return set(git(repo, "ls-files", "-z").split("\0")) - {""}


class Setup:
    def __init__(self, tmp: Path) -> None:
        self.src, self.dest = tmp / "my project", tmp / "clone"
        write(self.src, PROJECT)
        write(self.src, dict.fromkeys(PRIVATE, "private\n"))
        shutil.copy(ROOT / ".gitignore", self.src)
        (self.src / "scripts").mkdir()
        shutil.copy(ROOT / "scripts/publish.sh", self.src / "scripts")
        (self.src / "README.md").symlink_to("docs/index.md")
        self.sources = {*PROJECT, ".gitignore", "README.md", "scripts/publish.sh"}
        self.clone(self.dest)
        write(self.dest, {"docs/gone.md": "old\n", "old/gone.rs": "old\n"})
        commit(self.dest)

    def clone(self, path: Path) -> Path:
        path.mkdir()
        git(path, "init", "-q", "-b", "main")
        git(path, "remote", "add", "origin", "git@example.invalid:x/highuvlith.git")
        return path

    def run(self, *args: str | Path, script: Path | None = None) -> tuple[int, str]:
        command = ["/bin/bash", str(script or self.src / "scripts/publish.sh"), *map(str, args)]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return done.returncode, done.stdout

    def publish(self, *flags: str) -> str:
        code, out = self.run(self.dest, *flags)
        assert code == 0, out
        return out

    def check(self) -> int:
        return self.run("--check", self.dest)[0]


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    for key, value in {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "MKDOCS": str(tmp_path / "mkdocs")}.items():
        monkeypatch.setenv(key, value)
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@example.invalid")
    (tmp_path / "mkdocs").write_text(MKDOCS)
    (tmp_path / "mkdocs").chmod(0o755)
    return Setup(tmp_path)


def test_publishes_what_git_would_track_and_the_built_site(setup: Setup) -> None:
    head = git(setup.dest, "rev-parse", "HEAD")
    out = setup.publish()
    assert git(setup.dest, "rev-parse", "HEAD") == head  # never commits
    commit(setup.dest)
    assert tracked(setup.dest) == {*setup.sources, *SITE}
    assert "    docs/gone.md\n    old/gone.rs\n" in out and not (setup.dest / "old").exists()
    assert os.access(setup.dest / "scripts/publish.sh", os.X_OK) and (setup.dest / "README.md").is_symlink()
    stamp = json.loads((setup.dest / "docs/site-build.json").read_text())
    assert {f"docs/{name}" for name in stamp["files"]} == set(SITE[:3]) and str(setup.src.parent) not in json.dumps(stamp)
    assert setup.check() == 0
    # nothing changed: nothing to commit; and the development tree holds no built file
    out = setup.publish()
    assert "0 new or changed" in out and "0 files" in out and git(setup.dest, "status", "--porcelain") == ""
    assert not any((setup.src / name).exists() for name in SITE)


def test_dry_run_writes_nothing(setup: Setup) -> None:
    out = setup.publish("--dry-run")
    assert git(setup.dest, "status", "--porcelain") == "" and tracked(setup.dest) == {"docs/gone.md", "old/gone.rs"}
    for line in ("old/gone.rs", "crates/core/src/lib.rs", "docs/history/euv/index.html"):
        assert f"    {line}\n" in out


def test_no_prune_keeps_old_files_and_strangers_are_named(setup: Setup) -> None:
    write(setup.dest, {"note.txt": "mine\n"})
    out = setup.publish("--no-prune")
    assert (setup.dest / "old/gone.rs").exists() and "--no-prune" in out
    assert "git add -A would publish them:\n    note.txt\n" in out


def test_refusals(setup: Setup, tmp_path: Path) -> None:
    plain, wrong = tmp_path / "plain", setup.clone(tmp_path / "wrong")
    plain.mkdir()
    git(wrong, "remote", "set-url", "origin", "git@example.invalid:x/other.git")
    for dest, why in ((plain, "not the top"), (wrong, "not a highuvlith repository"), (setup.src, "project itself"),
                      (setup.dest / "docs", "not the top"), (setup.src / "docs", "inside this project"), (tmp_path / "none", "no such")):
        code, out = setup.run(dest)
        assert code == 1 and why in out, (dest, out)
    assert setup.run(setup.dest, "--nonsense")[0] == 2 and setup.run()[0] == 2


def test_uncommitted_changes_need_force(setup: Setup) -> None:
    write(setup.dest, {"old/gone.rs": "edited\n"})
    git(setup.dest, "add", "-A")
    write(setup.dest, {"old/gone.rs": "edited again\n"})
    code, out = setup.run(setup.dest)
    assert code == 1 and "old/gone.rs" in out and "--force" in out and not (setup.dest / "mkdocs.yml").exists()
    setup.publish("--force")
    assert not (setup.dest / "old/gone.rs").exists()


@pytest.mark.parametrize(("files", "why"), [
    ({"docs/index.md": "BROKEN\n"}, "a broken page"),
    ({"docs/requirements-docs.txt": "mkdocs==1.6.0\nmkdocs-material==9.7.7\n"}, "not the pinned toolchain"),
    ({"docs/tags.md": "x\n"}, "docs/tags/index.html"),  # .gitignore lists `tags` (ctags): git would skip the page
    ({"docs/History.md": "x\n"}, "differ only in case"),  # History/index.html beside history/euv.md
    ({'docs/a"b.md': "x\n"}, "rename these files"),
])
def test_a_problem_stops_the_script_before_it_writes(setup: Setup, files: dict[str, str], why: str) -> None:
    write(setup.src, files)
    code, out = setup.run(setup.dest)
    assert code == 1 and why in out, out
    assert git(setup.dest, "status", "--porcelain") == ""


def test_a_docs_environment_without_its_python_is_named(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKDOCS")
    write(setup.src, {".venv-docs/bin/mkdocs": "#!/gone/python\n"})
    (setup.src / ".venv-docs/bin/mkdocs").chmod(0o755)
    for flags in ([], ["--dry-run"]):
        code, out = setup.run(setup.dest, *flags)
        assert code == 1 and "the Python of .venv-docs is gone" in out, out
    assert git(setup.dest, "status", "--porcelain") == ""


def test_the_docs_tools_are_installed_when_they_are_missing(setup: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for Python: ``-m venv DIR`` makes DIR, ``-m pip`` puts the stand-in for mkdocs next to it."""
    python = """#!/bin/bash
case "$1 ${2:-}" in
  "-m venv") mkdir -p "$3/bin" && cp "$0" "$3/bin/python" ;;
  "-m pip") cp "$STANDIN" "$(dirname "$0")/mkdocs" ;;
  "--version ") echo "Python 3.12.0" ;;
esac
"""
    monkeypatch.setenv("STANDIN", os.environ["MKDOCS"])
    monkeypatch.delenv("MKDOCS")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    write(tmp_path, {"bin/python3.12": python, "bin/mkdocs": "#!/bin/bash\necho 'mkdocs, version 1.0'\n"})
    for name in ("python3.12", "mkdocs"):
        (tmp_path / "bin" / name).chmod(0o755)
    out = setup.publish("--dry-run")
    assert "a temporary copy for this dry run (Python 3.12.0)" in out and "    docs/history/euv/index.html\n" in out
    assert not (setup.src / ".venv-docs/bin").exists() and git(setup.dest, "status", "--porcelain") == ""
    assert "creating .venv-docs with Python 3.12.0" in setup.publish()
    commit(setup.dest)
    assert (setup.src / ".venv-docs/bin/mkdocs").exists() and setup.check() == 0
    assert "docs tools" not in setup.publish()


def test_check_tells_current_older_incomplete_and_missing_apart(setup: Setup) -> None:
    assert setup.check() == 5
    setup.publish()
    commit(setup.dest)
    assert setup.check() == 0
    write(setup.dest, {"crates/core/src/lib.rs": "// not part of the site\n"})
    assert setup.check() == 0
    for path in ("docs/history/euv.md", "mkdocs.yml"):
        write(setup.dest, {path: "edited on GitHub\n"})
        assert setup.check() == 3
        git(setup.dest, "checkout", "-q", path)
    write(setup.dest, {"docs/index.html": "edited by hand\n"})
    assert setup.check() == 4
    git(setup.dest, "checkout", "-q", ".")
    for path in ("docs/history/euv/index.html", "docs/.nojekyll"):
        (setup.dest / path).unlink()
        assert setup.check() == 4
        git(setup.dest, "checkout", "-q", ".")
    stamp = setup.dest / "docs/site-build.json"
    stamp.write_bytes(stamp.read_bytes().replace(b"\n", b"\r\n"))
    code, out = setup.run("--check", setup.dest)
    assert code == 4 and "docs/site-build.json is damaged" in out
    git(setup.dest, "checkout", "-q", ".")
    assert setup.check() == 0


def test_no_site_keeps_the_staged_site_and_says_that_it_is_old(setup: Setup) -> None:
    assert "none (--no-site)" in setup.publish("--no-site")
    commit(setup.dest)
    assert tracked(setup.dest) == setup.sources
    setup.publish()
    commit(setup.dest)
    assert "is current" in setup.publish("--no-site")
    write(setup.src, {"docs/index.md": "new home\n"})
    assert "OLDER" in setup.publish("--no-site")
    commit(setup.dest)
    assert tracked(setup.dest) == {*setup.sources, *SITE} and setup.check() == 3


def test_a_renamed_page_leaves_nothing_behind(setup: Setup) -> None:
    setup.publish()
    commit(setup.dest)
    (setup.src / "docs/history/euv.md").rename(setup.src / "docs/history/EUV.md")  # only the case changes
    code, out = setup.run(setup.dest, "--no-prune")
    assert code == 1 and "docs/history/EUV.md and docs/history/euv.md" in out and git(setup.dest, "status", "--porcelain") == ""
    setup.publish()
    commit(setup.dest)
    names = {name for name in tracked(setup.dest) if "euv" in name.lower()}
    assert names == {"docs/history/EUV.md", "docs/history/EUV/index.html"} and setup.check() == 0


def test_a_published_checkout_can_publish_too(setup: Setup, tmp_path: Path) -> None:
    setup.publish()
    commit(setup.dest)
    other = setup.clone(tmp_path / "other")
    code, out = setup.run(other, script=setup.dest / "scripts/publish.sh")
    assert code == 0, out
    commit(other)
    assert git(other, "ls-files", "-s") == git(setup.dest, "ls-files", "-s")
