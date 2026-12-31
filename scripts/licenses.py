#!/usr/bin/env python3
"""Prints the licenses of everything that is built into Crispen's programs.

Fails if the terms of a package cannot be found, so that nothing is distributed
without them.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

PROGRAMS = {"crispen-ui", "crispen-rpc"}
LICENSE_FILE = re.compile(r"(licen[cs]e|copying|copyright|notice|unlicense)", re.IGNORECASE)
RULE = "=" * 80


def built_in(target: str) -> list[dict]:
    """The packages that the programs are linked from."""
    command = ["cargo", "metadata", "--locked", "--format-version", "1"]
    command += ["--filter-platform", target]
    done = subprocess.run(command, stdout=subprocess.PIPE, check=True)
    metadata = json.loads(done.stdout)
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    todo = [i for i, p in packages.items() if p["name"] in PROGRAMS]
    seen = set()
    while todo:
        package = todo.pop()
        if package in seen:
            continue
        seen.add(package)
        for needed in nodes[package]["deps"]:
            if any(kind["kind"] is None for kind in needed["dep_kinds"]):
                todo.append(needed["pkg"])
    others = [packages[i] for i in seen if packages[i]["source"] is not None]
    return sorted(others, key=lambda p: (p["name"], p["version"]))


def texts(package: dict) -> list[str]:
    folder = Path(package["manifest_path"]).parent
    files = sorted(f for f in folder.iterdir() if LICENSE_FILE.match(f.name) and f.is_file())
    return [f.read_text(encoding="utf-8", errors="replace").strip() for f in files]


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "x86_64-unknown-linux-gnu"
    packages = built_in(target)
    own = {p["id"]: texts(p) for p in packages}
    # Some packages leave the file out that lies in their repository.
    shared: dict[str, list[str]] = {}
    apache = None
    for p in packages:
        if own[p["id"]] and p["repository"]:
            shared.setdefault(p["repository"], own[p["id"]])
        for text in own[p["id"]]:
            if apache is None and re.match(r"\s*Apache License\s+Version 2\.0", text):
                apache = text

    numbers: dict[str, int] = {}
    lines = []
    missing = []
    for p in packages:
        terms = own[p["id"]] or shared.get(p["repository"])
        if not terms and apache and "Apache-2.0" in (p["license"] or ""):
            terms = [apache]
        if not terms:
            missing.append(f"{p['name']} {p['version']} ({p['license']})")
            continue
        found = ", ".join(str(numbers.setdefault(t, len(numbers) + 1)) for t in terms)
        authors = ", ".join(re.sub(r"\s*<[^>]*>", "", a) for a in p["authors"])
        by = f", by {authors}" if authors else ""
        origin = p["repository"] or "crates.io"
        lines.append(f"{p['name']} {p['version']}{by}\n    {origin}\n    {p['license']}: {found}")
    if missing:
        print("No license text for:", *missing, sep="\n  ", file=sys.stderr)
        return 1

    print("Crispen contains these packages. Where a license gives a choice, any may be used.")
    print("The numbers refer to the texts below.\n")
    print(*lines, sep="\n")
    for text, number in numbers.items():
        print(f"\n{RULE}\n{number}\n\n{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
