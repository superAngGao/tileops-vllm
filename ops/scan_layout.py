"""Index explicit tensor operations and manifest contracts. Requires PyYAML, no GPU."""

import argparse
import ast
import csv
import io
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

import yaml

PIN = "97dff3e4d7a7ba5880352adbd2ecdb1e7e951767"
BASE = "src/tileops/"
DIRS = ["_ops", "_kernels", "manifest/spec"]
CALLS = {"contiguous", "copy_", "clone", "index_select", "scatter_", "cat", "gather"}


def code_sites(text):
    # Include backward and fallback implementations. A call site need not allocate.
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in CALLS:
                yield node.lineno, node.func.attr, ast.unparse(node.func.value)[:100]


def spec_sites(text):
    # Read YAML nodes to retain exact source lines, including multi-line declarations.
    for name, op in yaml.compose(text, Loader=yaml.SafeLoader).value:
        if not isinstance(op, yaml.MappingNode):
            continue
        fields = {k.value: v for k, v in op.value}
        if "signature" not in fields:
            continue
        for section, args in fields["signature"].value:
            if section.value != "inputs":
                continue
            for param, desc in args.value:
                if not isinstance(desc, yaml.MappingNode):
                    continue
                flags = {k.value: v.value for k, v in desc.value}
                keys = [k for k in ("contiguous", "mutated") if flags.get(k) == "true"]
                if keys:
                    yield param.start_mark.line + 1, "+".join(keys), f"{name.value}.{param.value}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tileops", type=Path, help="Local TileOPs git repository with pinned tree")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = subprocess.check_output(
        ["git", "-C", str(args.tileops), "archive", PIN, *[BASE + d for d in DIRS]]
    )
    files = Counter()
    sites = []
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for item in archive:
            path = Path(item.name).relative_to(BASE) if item.isfile() else None
            if not path or path.suffix not in {".py", ".yaml"}:
                continue
            text = archive.extractfile(item).read().decode("utf-8")
            files[path.parts[0]] += 1
            scan = spec_sites if path.suffix == ".yaml" else code_sites
            for line, kind, subject in scan(text):
                sites.append((path.as_posix(), line, kind, subject))
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["path", "line", "marker", "operand_or_input", "source"])
    for path, line, kind, subject in sorted(sites):
        link = f"https://github.com/tile-ai/TileOPs/blob/{PIN}/{BASE}{path}#L{line}"
        writer.writerow([path, line, kind, subject, link])
    out = Path(__file__).with_name("layout_sites.csv")
    if args.check:
        if out.read_text(encoding="utf-8") != buf.getvalue():
            raise SystemExit("Regenerate layout_sites.csv")
    else:
        out.write_bytes(buf.getvalue().encode())
    print(dict(files))
    for folder in DIRS:
        print(folder, dict(Counter(s[2] for s in sites if s[0].startswith(folder + "/"))))


if __name__ == "__main__":
    main()
