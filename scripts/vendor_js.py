#!/usr/bin/env python3
"""The two JavaScript libraries the documentation site serves itself: MathJax (formulas) and Mermaid (flowcharts).

    python3 scripts/vendor_js.py            # download, verify and unpack into docs/assets/vendor/
    python3 scripts/vendor_js.py --check    # offline: the committed files are the ones the manifest names

Each package is fetched from the npm registry and must match the SHA-512 pinned below; only the files the site can
request are kept, with the package's licence. To upgrade: change the version and the hash, run the script, change the
path in docs/javascripts/mathjax.js or diagrams.js, and look at a page with formulas and one with a flowchart.
Standard library only.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import io
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "docs" / "assets" / "vendor"
MANIFEST = VENDOR / "MANIFEST.txt"
TEX_AUTOLOAD = "action amscd bbox boldsymbol braket bussproofs cancel color enclose extpfeil html mhchem unicode verb".split()
PACKAGES = {
    # name: (version, licence, npm integrity, prefix dropped from the paths, files kept)
    "mathjax": ("3.2.2", "Apache-2.0", "Bt+SSVU8eBG27zChVewOicYs7Xsdt40qm4+UpHyX7k0/O9NliPc+x77k1/FEsPsjKPZGJvtRZM1vO+geW0OhGw==", "package/es5/", [
        "LICENSE", "es5/tex-mml-chtml.js", "es5/output/chtml/fonts/woff-v2/*.woff",
        *(f"es5/input/tex/extensions/{name}.js" for name in TEX_AUTOLOAD),  # loaded when a formula uses the command
        "es5/a11y/*.js", "es5/sre/mathmaps/base.json", "es5/sre/mathmaps/en.json",  # the reader's Accessibility menu
    ]),
    "mermaid": ("11.17.2", "MIT", "V6K3C8EBdEsPFZXSKMJe6ppQOENxuHARr9GvHX4hh47lAbhMRD9qf4oEK7LoaRQxULMa80/qt5gHO73aCleBBg==", "package/dist/", [
        "LICENSE", "dist/mermaid.min.js",
    ]),
}


def fetch(name: str) -> dict[str, bytes]:
    version, _, integrity, prefix, keep = PACKAGES[name]
    with urllib.request.urlopen(f"https://registry.npmjs.org/{name}/-/{name}-{version}.tgz", timeout=120) as reply:
        blob = reply.read()
    if base64.b64encode(hashlib.sha512(blob).digest()).decode() != integrity:
        raise SystemExit(f"{name} {version}: the download does not match its pinned SHA-512")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar:
            if member.isfile() and any(fnmatch.fnmatchcase(member.name, f"package/{pattern}") for pattern in keep):
                files[member.name.removeprefix(prefix).removeprefix("package/")] = tar.extractfile(member).read()
    return files


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write() -> int:
    lines = ["# Third-party files served by the documentation site. Written by scripts/vendor_js.py; do not edit.", "# sha256  path"]
    for name, (version, licence, *_rest) in PACKAGES.items():
        target = VENDOR / f"{name}-{version}"
        for old in VENDOR.glob(f"{name}-*"):
            shutil.rmtree(old)
        lines.append(f"# {name} {version}, {licence}, https://www.npmjs.com/package/{name}/v/{version}")
        for rel, data in sorted(fetch(name).items()):
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            lines.append(f"{digest(data)}  {path.relative_to(VENDOR).as_posix()}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return check()


def check() -> int:
    named = dict(reversed(line.split("  ", 1)) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
    found = {p.relative_to(VENDOR).as_posix(): digest(p.read_bytes()) for p in VENDOR.rglob("*") if p.is_file() and p != MANIFEST}
    wrong = sorted(set(named) ^ set(found)) + sorted(k for k in named.keys() & found.keys() if named[k] != found[k])
    for path in wrong:
        print(f"vendor: {path}: missing, extra or changed", file=sys.stderr)
    print(f"vendor: {len(found)} files, {len(wrong)} problem(s)")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv[1:] else write())
