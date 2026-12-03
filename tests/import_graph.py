"""Report Python import cycles, including imports inside functions."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def graph():
    files = {}
    for path in (ROOT / "generator").rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        files[module] = path
    edges = {name: set() for name in files}
    for name, path in files.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = (importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                        if node.level else node.module or "")
                candidates = [base, *(base + "." + alias.name for alias in node.names)]
            else:
                continue
            edges[name].update(candidate for candidate in candidates if candidate in files and candidate != name)
    return edges


def cycles(edges):
    """Find maximal groups whose members can all reach one another."""
    index, stack, active, indices, low, found = 0, [], set(), {}, {}, []

    def visit(name):
        nonlocal index
        indices[name] = low[name] = index
        index += 1
        stack.append(name)
        active.add(name)
        for other in sorted(edges[name]):
            if other not in indices:
                visit(other)
                low[name] = min(low[name], low[other])
            elif other in active:
                low[name] = min(low[name], indices[other])
        if low[name] == indices[name]:
            group = []
            while True:
                other = stack.pop()
                active.remove(other)
                group.append(other)
                if other == name:
                    break
            if len(group) > 1:
                found.append(sorted(group))

    for name in sorted(edges):
        if name not in indices:
            visit(name)
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if import cycles remain")
    parser.add_argument("--record", type=Path, help="Save the graph without overwriting a recording")
    args = parser.parse_args()
    edges = graph()
    result = {"modules": len(edges), "cycles": cycles(edges),
              "imports": {key: sorted(value) for key, value in sorted(edges.items())}}
    text = json.dumps(result, indent=2) + "\n"
    if args.record:
        with args.record.open("x") as stream:
            stream.write(text)
    print(json.dumps({"modules": result["modules"], "cycles": result["cycles"]}, indent=2))
    if args.check and result["cycles"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
