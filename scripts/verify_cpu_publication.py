"""Compare the publication to the immutable pre-audit tree without importing any model.

Run from the repository root in a clone with the baseline commit. Use --index
to write a searchable local map of claim locations and their nearby citations.
"""

import argparse
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from PIL import Image

BASE = "afce6a3e73802e051371add6630ac706d6e9445e"
ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    """Read the recorded Git tree rather than platform-specific checkout line endings."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8")


def inventory(base=BASE):
    """Count every original path once, including evidence that is only structurally checked."""
    # https://git-scm.com/docs/git-ls-tree
    for row in git("ls-tree", "-r", base).splitlines():
        meta, name = row.split("\t", 1)
        if not (ROOT / name).is_file():
            raise ValueError(f"Missing original file: {name}")
        yield name, meta.split()[-1], name.split("/")[0]


def anchor(text):
    """Approximate GitHub section IDs for this repository's headings, including repeated titles."""
    # https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#section-links
    return re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-")


def read_markdown(paths, writer=None):
    """Index visible Markdown blocks. A nearby link alone does not establish support."""
    # https://markdown-it-py.readthedocs.io/en/latest/using.html
    md = MarkdownIt().enable("table")
    links, headings, images = [], {}, set()
    for path in paths:
        body = path.read_text(encoding="utf-8")
        name = path.relative_to(ROOT).as_posix()
        headings[path] = set()
        section = ""
        line = 1
        prior = ""
        for token in md.parse(body):
            if token.map:
                line = token.map[0] + 1
            if token.type == "inline":
                targets = []
                if prior == "heading_open":
                    section = "".join(t.content for t in token.children if t.type in ("text", "code_inline"))
                    base = slug = anchor(section)
                    n = 0
                    while slug in headings[path]:
                        n += 1
                        slug = f"{base}-{n}"
                    headings[path].add(slug)
                for child in token.children:
                    url = child.attrGet("href") or child.attrGet("src")
                    if url:
                        links.append((path, line, url))
                        targets.append(url)
                        if name == "README.md" and child.type == "image":
                            images.add(url)
                if writer and token.content:
                    writer.writerow([name, line, section, token.content, " ".join(targets)])
            prior = token.type
    return links, headings, images


def check_links(links, headings):
    """Check relative paths and Markdown fragments, keeping web checks separate."""
    errors = []
    external = set()
    for source, line, target in links:
        parts = urlsplit(target)
        if parts.scheme or parts.netloc:
            external.add(target)
            continue
        path = (source.parent / unquote(parts.path)).resolve() if parts.path else source
        if not path.is_relative_to(ROOT) or not path.exists() or (
            parts.fragment and path in headings and unquote(parts.fragment) not in headings[path]
        ):
            errors.append(f"{source.relative_to(ROOT)}:{line}: {target}")
    print(f"{len(links)} Markdown link and image occurrences, {len(external)} distinct external targets")
    if errors:
        raise ValueError("\n".join(errors))


def compare(paths, images, base=BASE):
    """Check evidence preservation, image integrity and the paper's original plot inclusions."""
    changes = git("diff", "--no-renames", "--name-only", "--diff-filter=MD", base, "--", "results")
    changed = [p for p in changes.splitlines() if not p.endswith(".md")]
    if changed:
        raise ValueError(f"Historical result changes: {changed}")
    figures = [p for p, _, _ in paths if p.startswith("assets/figures/")]
    for path in figures:
        if path not in images:
            raise ValueError(f"Missing README image: {path}")
        with Image.open(ROOT / path) as picture:
            picture.verify()
        copy = ROOT / "paper/figures" / Path(path).name
        if copy.exists() and copy.read_bytes() != (ROOT / path).read_bytes():
            raise ValueError(f"Different manuscript figure: {path}")
    for name, _, _ in paths:
        if name.endswith(".tex"):
            pattern = r"\\(?:plot|includegraphics)(?:\[[^\]]+\])?\{([^}]+)\}"
            before = Counter(re.findall(pattern, git("show", f"{base}:{name}")))
            after = Counter(re.findall(pattern, (ROOT / name).read_text(encoding="utf-8")))
            if before - after:
                raise ValueError(f"Lost plots in {name}: {before - after}")
    print(f"{len(figures)} original README images retained, original paper plot calls preserved")


def main():
    """Report the full denominator separately from substantive scientific review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE, help="Pre-review Git commit for preservation checks")
    parser.add_argument("--index", action="store_true", help="Write the Markdown block index under tmp/")
    parser.add_argument("--inventory", action="store_true", help="Write the immutable baseline file list")
    args = parser.parse_args()
    base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").strip()
    files = list(inventory(base))
    print(f"{len(files)} baseline files", dict(Counter(row[2] for row in files)))
    if args.inventory:
        dest = ROOT / ("reports/reviews/cpu-coverage.tsv" if base == BASE else f"tmp/coverage-{base}.tsv")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["path", "starting_git_blob", "area"])
            writer.writerows(files)
    paths = [ROOT / f for f in git("ls-files", "*.md").splitlines()]
    print(f"{len(paths)} tracked Markdown files")
    checks = json.loads((ROOT / "results/_cpu_metrics.json").read_bytes())["checks"]
    total = sum(row["values"] for row in checks.values())
    largest = max(row["max_absolute_error"] for row in checks.values())
    print(f"Recorded numerical comparisons: {total} in {len(checks)} groups, largest residual {largest:.4g}")
    if args.index:
        folder = ROOT / "tmp"
        folder.mkdir(exist_ok=True)
        with (folder / "claim-locations.tsv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["path", "line", "heading", "block", "inline_links"])
            links, headings, images = read_markdown(paths, writer)
    else:
        links, headings, images = read_markdown(paths)
    compare(files, images, base)
    check_links(links, headings)


if __name__ == "__main__":
    main()
