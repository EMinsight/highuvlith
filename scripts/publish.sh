#!/bin/bash
# Copy this project into a clone of the public repository and stage the built documentation site there.
#
#   scripts/publish.sh DEST [--dry-run] [--no-site] [--no-prune] [--force]
#   scripts/publish.sh --check [CHECKOUT]
#
#   DEST         a git clone whose "origin" is a repository named highuvlith
#   --dry-run    build and compare, print what would change, write nothing
#   --no-site    publish the sources only; a built site already in DEST stays as it is
#   --no-prune   keep files in DEST that this project no longer has
#   --force      go on although DEST has uncommitted changes to tracked files
#   --check      say whether the built site in CHECKOUT/docs is current (default: this checkout); exit status
#                0 current, 3 older than its sources, 4 incomplete or edited by hand, 5 no built site
#
# What is published: every file git would track here, so .gitignore decides. CLAUDE.md, up.sh, .claude/,
# virtualenvs, target/ and compiled modules never are.
#
# Why the site is built here: with the Pages source "Deploy from a branch: main, /docs", GitHub serves the
# docs/ folder as it is. So the MkDocs site is built (strictly, from exactly the published files) and staged
# in DEST/docs next to its sources: the pages, the search index and the theme's files. Images, styles and
# scripts already lie at the same paths and are not copied twice. docs/.nojekyll stops GitHub from rendering
# the Markdown itself. docs/site-build.json records which files are staged and a hash of what they were built
# from; .github/workflows/pages.yml compares it with the sources. This project's own docs/ is never touched.
#
# The script never commits and never pushes. It needs git and rsync, and runs with bash 3.2 (macOS) and newer.
set -euo pipefail
export LC_ALL=C PYTHONUTF8=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE

STAMP=docs/site-build.json
TAB=$(printf '\t')
TMP=
APPLYING=0

say() { printf '%s\n' "$*"; }
die() { printf 'publish.sh: %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit "$1"; }
count() { wc -l < "$1" | tr -d ' '; }
indent() { sed 's/^/    /' "$1"; }

cleanup() {
  status=$?
  [ -z "$TMP" ] || rm -rf "$TMP"
  if [ "$status" != 0 ] && [ "$APPLYING" = 1 ]; then
    echo "publish.sh: stopped half way; DEST is partly updated. Fix the cause and run again with --force." >&2
  fi
}

# --- the stamp: which files of docs/ are staged, and a hash of what they were built from ---------------

# hashes DIR LIST: "path<TAB>blob id" for every listed path that is a file under DIR (an absolute path,
# because inside a repository git takes relative names from the top of the work tree).
hashes() {
  while IFS= read -r path; do if [ -f "$1/$path" ]; then printf '%s\n' "$path"; fi; done < "$2" > "$TMP/found"
  while IFS= read -r path; do printf '%s\n' "$1/$path"; done < "$TMP/found" |
    git hash-object --no-filters --stdin-paths > "$TMP/ids"
  paste "$TMP/found" "$TMP/ids"
}
# digest DIR LIST: one hash over the names and contents of the listed files.
digest() { hashes "$1" "$2" | git hash-object --stdin; }
# build_inputs: keep what the site is built from (a filter over a file list). The MkDocs hooks read no other
# file; docs/hooks/repo_links.py only looks whether the files that pages link to exist.
build_inputs() { grep -E '^(docs/|mkdocs\.yml$)' || true; }

stamp_sources() { sed -n 's/^  "sources": "\([0-9a-f]\{40,\}\)",$/\1/p' "$1"; }
stamp_files() { sed -n "s/^    \"\(.*\)\": \"\([0-9a-f]\{40,\}\)\",\{0,1\}\$/\1$TAB\2/p" "$1"; }
write_stamp() { # SOURCES-HASH HASHES-FILE
  printf '{\n  "about": "Built site, staged next to its sources by scripts/publish.sh; do not edit these files by hand",\n'
  printf '  "sources": "%s",\n  "files": {\n' "$1"
  awk -F "$TAB" '{ printf "%s    \"%s\": \"%s\"", (NR > 1 ? ",\n" : ""), $1, $2 } END { print "\n  }\n}" }' "$2"
}
# staged_in DIR: every path the site stage added to DIR (relative to DIR, sorted); nothing without a stamp.
staged_in() {
  [ -f "$1/$STAMP" ] || return 0
  { stamp_files "$1/$STAMP" | cut -f 1 | sed 's|^|docs/|'; echo docs/.nojekyll; echo "$STAMP"; } | sort -u
}

check_site() { # CHECKOUT
  dir=$(cd "$1" && pwd -P) || die "no such directory: $1"
  git -C "$dir" rev-parse --is-inside-work-tree >/dev/null || die "--check needs a git checkout: $dir"
  if [ ! -f "$dir/$STAMP" ]; then say "docs/ holds no built site ($STAMP is missing)"; exit 5; fi
  stamp_files "$dir/$STAMP" > "$TMP/want"
  if [ ! -s "$TMP/want" ]; then say "the built site in docs/ cannot be checked: $STAMP is damaged"; exit 4; fi
  cut -f 1 "$TMP/want" > "$TMP/names"
  hashes "$dir/docs" "$TMP/names" > "$TMP/have"
  comm -23 "$TMP/want" "$TMP/have" | cut -f 1 > "$TMP/bad"
  [ -f "$dir/docs/.nojekyll" ] || echo .nojekyll >> "$TMP/bad"
  if [ -s "$TMP/bad" ]; then
    say "the built site in docs/ is incomplete: $(count "$TMP/bad") file(s) missing or different from $STAMP: $(head -5 "$TMP/bad" | tr '\n' ' ')"
    exit 4
  fi
  staged_in "$dir" > "$TMP/staged"
  git -C "$dir" -c core.quotePath=false ls-files | build_inputs | sort -u | comm -23 - "$TMP/staged" > "$TMP/inputs"
  if [ "$(digest "$dir" "$TMP/inputs")" != "$(stamp_sources "$dir/$STAMP")" ]; then
    say "the built site in docs/ is older than its sources (docs/ or mkdocs.yml changed after the build)"
    exit 3
  fi
  say "the built site in docs/ is current ($(count "$TMP/want") files)"
  exit 0
}

# --- the build ----------------------------------------------------------------------------------------

pinned() { sed -n "s/^$1==\([^ #]*\).*/\1/p" "$SRC/docs/requirements-docs.txt"; }

find_mkdocs() { # sets MKDOCS_BIN: $MKDOCS, else .venv-docs, else mkdocs on PATH, else a new .venv-docs (in a dry run a temporary one)
  venv=$SRC/.venv-docs
  pins=$SRC/docs/requirements-docs.txt
  created=0
  if [ -n "${MKDOCS:-}" ]; then
    MKDOCS_BIN=$(command -v "$MKDOCS") || die "\$MKDOCS is not a program: $MKDOCS"
    case "$MKDOCS_BIN" in /*) ;; *) MKDOCS_BIN=$PWD/$MKDOCS_BIN ;; esac
    return
  fi
  MKDOCS_BIN=$venv/bin/mkdocs
  if [ ! -x "$MKDOCS_BIN" ]; then
    case "$(mkdocs --version 2>/dev/null || true)" in
      *" version $(pinned mkdocs) "*) MKDOCS_BIN=$(command -v mkdocs); return ;;
    esac
    if [ "$DRY" = 1 ]; then venv=$TMP/venv-docs; MKDOCS_BIN=$venv/bin/mkdocs; fi # a dry run leaves nothing behind
    python=
    for name in python3.12 python3.13 python3.14 python3.11 python3.10 python3; do
      if "$name" -c 'import ensurepip, sys, venv; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then python=$name; break; fi
    done
    [ -n "$python" ] || die "building the site needs Python 3.10 or newer (or --no-site)"
    if [ "$DRY" = 1 ]; then
      say "The docs tools are not installed yet: using a temporary copy for this dry run ($("$python" --version))"
    else
      say "The docs tools are not installed yet: creating .venv-docs with $("$python" --version) (git ignores it)"
    fi
    "$python" -m venv "$venv" || { rm -rf "$venv"; die "could not create $venv; nothing was published"; }
    created=1
  elif ! "$venv/bin/python" -c '' 2>/dev/null; then
    die "the Python of .venv-docs is gone; delete that directory and run this again"
  fi
  if { [ "$DRY" = 0 ] || [ "$created" = 1 ]; } && ! cmp -s "$pins" "$venv/requirements-docs.txt"; then # new, or the pins have changed
    say "Installing docs/requirements-docs.txt there ..."
    if ! "$venv/bin/python" -m pip install --quiet --disable-pip-version-check -r "$pins"; then
      [ "$created" = 0 ] || rm -rf "$venv"
      die "could not install the docs tools; nothing was published"
    fi
    cp "$pins" "$venv/requirements-docs.txt"
  fi
}

newest_input() { # when an input last changed. The sitemap gets this date, so an unchanged site stays the same.
  if stat -c %Y / >/dev/null 2>&1; then set -- -c %Y; else set -- -f %m; fi
  (cd "$TMP/tree" && tr '\n' '\0' < "$TMP/inputs" | xargs -0 stat "$@") | sort -n | tail -1
}

build_site() { # builds $TMP/site from the published files alone, then lists what has to be staged in $TMP/built
  find_mkdocs
  say "Building the site (mkdocs build --strict) ..."
  if ! (cd "$TMP/tree" && CI=true HUV_DOCS_STRICT_NAV=1 NO_MKDOCS_2_WARNING=true PYTHONDONTWRITEBYTECODE=1 \
        SOURCE_DATE_EPOCH=$(newest_input) "$MKDOCS_BIN" build --strict --quiet --site-dir "$TMP/site") > "$TMP/build.log" 2>&1; then
    tail -40 "$TMP/build.log" >&2
    die "the site does not build; nothing was published"
  fi
  tools="mkdocs-$(pinned mkdocs), mkdocs-material-$(pinned mkdocs-material)"
  if ! grep -qF "content=\"$tools\"" "$TMP/site/index.html"; then
    die "$MKDOCS_BIN is not the pinned toolchain ($tools); install docs/requirements-docs.txt there"
  fi
  (cd "$TMP/site" && find . -type f | sed 's|^\./||' | sort) > "$TMP/site.list"
  sed -n 's|^docs/||p' "$TMP/list" > "$TMP/docs.list"
  # Material adds its default favicon although no page uses it, and docs/assets/images/ holds registered figures only.
  if ! grep -rqF --include='*.html' assets/images/favicon.png "$TMP/site"; then
    grep -vxF assets/images/favicon.png "$TMP/site.list" > "$TMP/site.used" && mv "$TMP/site.used" "$TMP/site.list"
  fi
  comm -12 "$TMP/site.list" "$TMP/docs.list" > "$TMP/both"
  comm -23 "$TMP/site.list" "$TMP/docs.list" > "$TMP/built"
  hashes "$TMP/site" "$TMP/both" > "$TMP/both.site"
  hashes "$TMP/tree/docs" "$TMP/both" > "$TMP/both.docs"
  if ! cmp -s "$TMP/both.site" "$TMP/both.docs"; then
    comm -23 "$TMP/both.site" "$TMP/both.docs" | cut -f 1 | head -10 >&2
    die "these built files differ from the source file of the same name; nothing was published"
  fi
  plain_names "$TMP/built"
  # git add would skip an ignored file without a word, and the live site would miss it.
  code=0
  sed 's|^|docs/|' "$TMP/built" | in_source check-ignore --no-index --stdin > "$TMP/ignored" || code=$?
  [ "$code" -le 1 ] || die "git check-ignore failed"
  if [ -s "$TMP/ignored" ]; then
    head -10 "$TMP/ignored" >&2
    die ".gitignore hides these built files, so the site would be incomplete; nothing was published"
  fi
}

# --- file lists -----------------------------------------------------------------------------------------

in_source() { git --git-dir="$GITDIR" --work-tree="$SRC" -C "$SRC" -c core.quotePath=false "$@"; }

plain_names() { # refuse names that cannot be handled safely everywhere
  if grep -nE '["\\]|/$' "$1" >&2; then die "rename these files (quotes, backslashes, control characters) or remove the nested repository"; fi
}

one_name_per_case() { # Linux and GitHub Pages keep docs/A.md and docs/a.md apart, macOS does not; folders count too
  awk -F / '{
    path = ""
    for (i = 1; i <= NF; i++) {
      path = path (i > 1 ? "/" : "") $i
      if (path in seen) continue
      seen[path] = 1
      key = tolower(path)
      if (key in first) print first[key] " and " path; else first[key] = path
    }
  }' "$1" > "$TMP/clash"
  if [ -s "$TMP/clash" ]; then head -10 "$TMP/clash" >&2; die "these names differ only in case; nothing was published"; fi
}

copy_files() { # FROM TO LIST: contents, modes and symlinks; file contents decide, not dates
  tr '\n' '\0' < "$3" > "$TMP/copy0"
  rsync -a --checksum --from0 --files-from="$TMP/copy0" "$1/" "$2/"
}

remove_files() { # LIST: from the index too, so that a rename that only changes the case is recorded
  tr '\n' '\0' < "$1" | (cd "$DEST" && xargs -0 git --literal-pathspecs rm --quiet --force --cached --ignore-unmatch --)
  while IFS= read -r path; do
    rm -f "$DEST/$path"
    dir=$(dirname "$path")
    while [ "$dir" != . ] && rmdir "$DEST/$dir" 2>/dev/null; do dir=$(dirname "$dir"); done
  done < "$1"
}

# --- arguments and refusals -------------------------------------------------------------------------------

DEST='' DRY=0 SITE=1 PRUNE=1 FORCE=0 CHECK=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --no-site) SITE=0 ;;
    --no-prune) PRUNE=0 ;;
    --force) FORCE=1 ;;
    --check) CHECK=1 ;;
    -h|--help) usage 0 ;;
    -*) echo "publish.sh: unknown option $arg" >&2; usage 2 >&2 ;;
    *) [ -z "$DEST" ] || { echo "publish.sh: more than one destination" >&2; usage 2 >&2; }; DEST=$arg ;;
  esac
done
SRC=$(cd "$(dirname "$0")/.." && pwd -P)
trap cleanup EXIT
TMP=$(mktemp -d "${TMPDIR:-/tmp}/highuvlith-publish.XXXXXX")
[ "$CHECK" = 0 ] || check_site "${DEST:-$SRC}"
[ -n "$DEST" ] || usage 2 >&2

command -v rsync >/dev/null 2>&1 || die "rsync is not installed"
[ -d "$DEST" ] || die "no such directory: $DEST"
DEST=$(cd "$DEST" && pwd -P)
[ ! "$DEST" -ef "$SRC" ] || die "DEST is this project itself: $DEST"
case "$DEST/" in "$SRC/"*) die "DEST lies inside this project: $DEST" ;; esac
case "$SRC/" in "$DEST/"*) die "this project lies inside DEST: $DEST" ;; esac
[ "$(git -C "$DEST" rev-parse --show-toplevel 2>/dev/null)" -ef "$DEST" ] || die "DEST is not the top of a git clone: $DEST"
origin=$(git -C "$DEST" remote get-url origin 2>/dev/null) || die "DEST has no remote named origin: $DEST"
case "$origin" in */highuvlith|*/highuvlith.git) ;; *) die "the origin of DEST is not a highuvlith repository: $origin" ;; esac
GITDIR=$(git -C "$DEST" rev-parse --absolute-git-dir)
branch=$(git -C "$DEST" symbolic-ref --short -q HEAD || echo "a detached HEAD")
[ "$branch" = main ] || say "Note: DEST is on $branch; the public site is served from main."
git -C "$DEST" status --porcelain --untracked-files=no > "$TMP/dirty"
if [ -s "$TMP/dirty" ] && [ "$FORCE" = 0 ]; then
  say "DEST has uncommitted changes to $(count "$TMP/dirty") tracked file(s):"
  head -20 "$TMP/dirty" | sed 's/^/    /'
  [ "$(count "$TMP/dirty")" -le 20 ] || say "    ..."
  [ "$DRY" = 1 ] || die "commit them first, or, if they come from an earlier run of this script, run again with --force"
fi

# --- what to publish ----------------------------------------------------------------------------------------

# An empty index lists every file .gitignore lets through, whatever DEST happens to track already.
GIT_INDEX_FILE="$TMP/empty-index" in_source ls-files --others --exclude-standard | sort -u > "$TMP/all"
staged_in "$SRC" > "$TMP/src.staged" # empty, unless this project is itself a published checkout
comm -23 "$TMP/all" "$TMP/src.staged" > "$TMP/own"
NEVER='(^|/)(CLAUDE(\.local)?\.md|\.claude|\.git|__pycache__)(/|$)|^(up\.sh$|(\.?venv|target)[^/]*/)|\.(so|dylib|dll|pyd)$'
grep -vE "$NEVER" "$TMP/own" > "$TMP/list" || true
grep -E "$NEVER" "$TMP/own" > "$TMP/private" || true
if [ -s "$TMP/private" ]; then say "Never published, although .gitignore does not list them:"; indent "$TMP/private"; fi
for need in .gitignore mkdocs.yml docs/index.md docs/requirements-docs.txt; do
  grep -qxF "$need" "$TMP/list" || die "$need is missing in $SRC; is this the highuvlith project?"
done
plain_names "$TMP/list"
mkdir "$TMP/tree"
copy_files "$SRC" "$TMP/tree" "$TMP/list" # what is published is also what the site is built from
build_inputs < "$TMP/list" > "$TMP/inputs"

staged_in "$DEST" > "$TMP/old.staged"
if [ "$SITE" = 1 ]; then
  build_site
  hashes "$TMP/site" "$TMP/built" > "$TMP/built.hashes"
  write_stamp "$(digest "$TMP/tree" "$TMP/inputs")" "$TMP/built.hashes" > "$TMP/stamp"
  { sed 's|^|docs/|' "$TMP/built"; echo docs/.nojekyll; echo "$STAMP"; } | sort -u > "$TMP/staged"
else
  comm -23 "$TMP/old.staged" "$TMP/list" > "$TMP/staged"
fi
sort -u "$TMP/list" "$TMP/staged" > "$TMP/keep"

git -C "$DEST" -c core.quotePath=false ls-files | sort -u | comm -13 "$TMP/keep" - > "$TMP/stale"
: > "$TMP/left"
if [ "$PRUNE" = 0 ]; then # pages and theme files of an earlier build go in any case
  mv "$TMP/stale" "$TMP/stale.all"
  comm -12 "$TMP/stale.all" "$TMP/old.staged" > "$TMP/stale"
  comm -23 "$TMP/stale.all" "$TMP/old.staged" > "$TMP/left"
fi
plain_names "$TMP/stale"
sort -u "$TMP/keep" "$TMP/left" > "$TMP/after"
one_name_per_case "$TMP/after"

hashes "$TMP/tree" "$TMP/list" > "$TMP/list.new"
hashes "$DEST" "$TMP/list" > "$TMP/list.old"
comm -23 "$TMP/list.new" "$TMP/list.old" | cut -f 1 > "$TMP/changed"
: > "$TMP/site.changed"
if [ "$SITE" = 1 ]; then
  hashes "$DEST/docs" "$TMP/built" > "$TMP/built.old"
  comm -23 "$TMP/built.hashes" "$TMP/built.old" | cut -f 1 | sed 's|^|docs/|' > "$TMP/site.changed"
fi

# --- do it ----------------------------------------------------------------------------------------------------

if [ -s "$TMP/stale" ]; then
  if [ "$DRY" = 1 ]; then say "Would remove from DEST (no longer in this project):"; else say "Removed from DEST (no longer in this project; git history keeps them):"; fi
  indent "$TMP/stale"
fi
if [ -s "$TMP/left" ]; then say "Left in DEST although this project no longer has them (--no-prune):"; indent "$TMP/left"; fi

if [ "$DRY" = 1 ]; then
  if [ -s "$TMP/changed" ]; then say "Would add or change:"; indent "$TMP/changed"; fi
  if [ -s "$TMP/site.changed" ]; then say "Would stage from the built site:"; indent "$TMP/site.changed"; fi
else
  APPLYING=1
  if [ -s "$TMP/stale" ]; then remove_files "$TMP/stale"; fi # before copying: a rename may only change the case
  copy_files "$TMP/tree" "$DEST" "$TMP/list"
  if [ "$SITE" = 1 ]; then
    copy_files "$TMP/site" "$DEST/docs" "$TMP/built"
    : > "$DEST/docs/.nojekyll"
    cp "$TMP/stamp" "$DEST/$STAMP"
  fi
  (cd "$DEST" && find . -path ./.git -prune -o \( -type f -o -type l \) -print | sed 's|^\./||' | sort) > "$TMP/there"
  comm -23 "$TMP/keep" "$TMP/there" > "$TMP/missing"
  if [ -s "$TMP/missing" ]; then head -10 "$TMP/missing" >&2; die "these files are not in DEST under exactly this name"; fi
  APPLYING=0
fi

if [ "$DRY" = 1 ]; then say "Dry run: nothing was written."; else say "Published to $DEST"; fi
say "  sources   $(count "$TMP/list") files, $(count "$TMP/changed") new or changed"
if [ "$SITE" = 1 ]; then
  say "  site      $(count "$TMP/built") built files in docs/, $(count "$TMP/site.changed") new or changed"
elif [ ! -f "$DEST/$STAMP" ]; then
  say "  site      none (--no-site): GitHub renders the raw Markdown until a run without --no-site"
elif [ "$(digest "$TMP/tree" "$TMP/inputs")" = "$(stamp_sources "$DEST/$STAMP")" ]; then
  say "  site      not rebuilt (--no-site); the built site in DEST is current"
else
  say "  site      not rebuilt (--no-site); the built site in DEST is now OLDER than its sources"
fi
say "  removed   $(count "$TMP/stale") files"
[ "$DRY" = 0 ] || exit 0

git -C "$DEST" -c core.quotePath=false ls-files --others --exclude-standard | sort -u | comm -23 - "$TMP/keep" > "$TMP/unknown"
if [ -s "$TMP/unknown" ]; then
  say "Careful: these files in DEST do not come from this project, and git add -A would publish them:"
  indent "$TMP/unknown"
fi
say ""
say "Nothing is committed or pushed yet. Next:"
say "  cd $(printf '%q' "$DEST")"
say "  git add -A"
say "  git commit -m \"Update\""
say "  git push"
