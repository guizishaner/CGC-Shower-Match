"""Reproduce the file consolidation from tests/build/reorganization/before.

The snapshot is made once, before changing sources. This script preserves comments
and function bodies while relocating definitions and resolving their imports.
"""

import ast
from collections import defaultdict
import importlib.util
from pathlib import Path
import re
import shutil
import io

from pyflakes.api import check
from pyflakes.reporter import Reporter

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT / "tests/build/reorganization/before"

# Each entry lists complete old modules, in definition order in their new file.
GROUPS = {
    "generator.config": ["config", "runtime"],
    "generator.files": ["io.weights", "io.events"],
    "generator.programs": ["io.model", "io.server_runtime"],
    "generator.kernels.coordinate": ["hard.coordinate_cache", "hard.h_coordinates"],
    "generator.kernels.build": ["hard.coordinate_cache", "hard.h_coordinates", "hard.gluon_geometry"],
    "generator.kernels.inclusive": ["hard.k1_inclusive", "hard.k1_radial"],
    "generator.kernels.four_point": ["hard.k1_four_point", "hard.k1_accuracy", "hard.h_projection"],
    "generator.hard.models": ["inputs.dipole", "inputs.coupling", "inputs.pdf"],
    "generator.hard.common_fraction": ["hard.confirmed.common_x"],
    "generator.hard.physical_fraction": ["hard.confirmed.physical_x"],
    "generator.hard.coefficients": ["hard.k1_kernel", "hard.confirmed.runtime", "hard.confirmed.matching", "hard.table_coefficients", "hard.gluon_projection"],
    "generator.tables": ["hard.table_geometry"],
    "generator.tables.read": ["hard.single_interpolation", "hard.h_interpolation", "hard.table_inputs", "hard.lookup"],
    "generator.tables.build": ["hard.single_panels", "table_chunks", "tables"],
    "generator.tables.refine": ["h_refinement"],
    "generator.events.phase_space": ["sampling.geometry", "matching.real_kinematics", "matching.real_counter", "hard.table_coefficients"],
    "generator.events.proposals": ["sampling.proposal_components", "sampling.born", "sampling.proposal_d", "sampling.window"],
    "generator.events.sampling": ["sampling.seeds", "sampling.proposals"],
    "generator.events.densities": ["sampling.densities"],
    "generator.events.partons": ["shower.physical", "shower.prepared", "shower.fake_event", "shower.requests"],
    "generator.events.programs": ["shower.chain", "shower.fake_event"],
    "generator.events.matching": ["matching.first_rates", "matching.hard_recoil", "matching.real_counter"],
    "generator.events.shower": ["shower.responses"],
    "generator.events.run": ["pipeline", "campaign", "matching.outside"],
    "generator.analysis.observables": ["analysis.observables"],
    "generator.analysis.statistics": ["analysis.ledger"],
    "generator.analysis.spectra": ["analysis.paired"],
    "generator.analysis.comparison": ["analysis.compare"],
    "generator.analysis.plots": ["analysis.plotting"],
    "generator.cli": ["cli"],
    "generator.__main__": ["__main__"],
}
GROUPS = {new: ["generator." + old for old in modules] for new, modules in GROUPS.items()}

COORDINATE = {"SOURCE", "ANGLE_INTERVALS", "LEVELS", "directory", "save_npz", "CoordinateIntegral"}
H_RECIPE = {"CACHE_NAME", "SCHEME", "BASE", "MAX_MODE", "axis", "support", "CoordinatePlan"}
PARTON_PROGRAMS = {"run_pb", "shower_inputs", "evolve", "first_step", "primordial", "gluon_fsr", "fragment"}


def names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)]
    return []


def destination(module, name):
    if module == "generator.hard.coordinate_cache":
        return "generator.kernels.coordinate" if name in COORDINATE else "generator.kernels.build"
    if module == "generator.hard.h_coordinates":
        return "generator.kernels.coordinate" if name in H_RECIPE else "generator.kernels.build"
    if module == "generator.shower.fake_event":
        return "generator.events.programs" if name in PARTON_PROGRAMS else "generator.events.partons"
    if module == "generator.matching.real_counter":
        return "generator.events.phase_space" if name == "local_region" else "generator.events.matching"
    if module == "generator.hard.table_coefficients":
        return "generator.events.phase_space" if name == "transverse_pair" else "generator.hard.coefficients"
    return next(new for new, modules in GROUPS.items() if module in modules)


def module_path(module, base):
    path = base / (module.replace(".", "/") + ".py")
    return path if path.is_file() else base / module.replace(".", "/") / "__init__.py"


def imports(node, module):
    if isinstance(node, ast.Import):
        return [(a.asname or a.name.split(".")[0], (a.name if a.asname else a.name.split(".")[0], None)) for a in node.names]
    if isinstance(node, ast.ImportFrom):
        package = module if module in PACKAGES else module.rpartition(".")[0]
        base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
        return [(a.asname or a.name, (base, a.name)) for a in node.names]
    return []


def definitions(tree):
    return {name: node for node in tree.body for name in names(node)}


def resolve(module, name=None):
    if name is None:
        return module, None
    if module + "." + name in TREES:
        return module + "." + name, None
    if name in DEFS.get(module, {}):
        return module, name
    imported = BINDINGS.get(module, {}).get(name)
    if imported:
        return resolve(*imported)
    return module, name


def target(origin):
    module, name = origin
    if module.startswith("generator"):
        if name is None:
            # Module values are used only as attribute namespaces in these sources.
            candidates = [new for new, old in GROUPS.items() if module in old]
            return (candidates[0] if candidates else module), None
        return destination(module, name), RENAMES.get((module, name), name)
    return origin


def prefix(module):
    return {"coordinate_cache": "coordinate", "h_coordinates": "h", "gluon_geometry": "gluon",
            "proposal_components": "components", "proposal_d": "d", "hard_recoil": "recoil",
            "first_rates": "native", "single_interpolation": "single", "h_interpolation": "inelastic",
            "fake_event": "parton", "requests": "request"}.get(module.rsplit(".", 1)[-1], module.rsplit(".", 1)[-1])


def qualified(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = qualified(node.value)
        return base + [node.attr] if base else None
    return None


class Rewrite(ast.NodeVisitor):
    """Patch identifiers/imports, respecting function and comprehension bindings."""

    def __init__(self, module, dest, text):
        self.module, self.dest, self.text = module, dest, text
        self.lines = text.splitlines(keepends=True)
        self.offsets = [0]
        for line in self.lines:
            self.offsets.append(self.offsets[-1] + len(line))
        self.edits = []
        self.scopes = []
        self.required = set()

    def span(self, node):
        return self.offsets[node.lineno - 1] + node.col_offset, self.offsets[node.end_lineno - 1] + node.end_col_offset

    def patch(self, node, value):
        start, end = self.span(node)
        self.edits.append((start, end, value))

    def binding(self, name):
        for scope in reversed(self.scopes):
            if name in scope[1]:
                return scope[1][name]
            if name in scope[0]:
                return None
        if name in DEFS.get(self.module, {}):
            return self.module, name
        return resolve(*BINDINGS[self.module][name]) if name in BINDINGS[self.module] else None

    def local_name(self, origin):
        new, name = target(origin)
        if origin == ("generator.runtime", "_configuration") and self.module != "generator.runtime":
            return "configuration_runtime._configuration"
        if name is None:
            return MODULE_ALIASES.get(new, new.replace(".", "_"))
        if new == self.dest:
            return name
        return IMPORT_NAMES.get((self.dest, origin), name)

    def import_line(self, origin):
        new, name = target(origin)
        if origin == ("generator.runtime", "_configuration") and self.module != "generator.runtime":
            return "import generator.config as configuration_runtime"
        if new == self.dest:
            return None
        alias = self.local_name(origin)
        if name is None:
            return f"import {new} as {alias}"
        return f"from {new} import {name}" + (f" as {alias}" if name != alias else "")

    def visit_ImportFrom(self, node):
        self.rewrite_import(node)

    def visit_Import(self, node):
        self.rewrite_import(node)

    def rewrite_import(self, node):
        result = []
        for binding, imported in imports(node, self.module):
            if not imported[0].startswith("generator"):
                # External imports retain their original spellings and aliases.
                alias = next(a for a in node.names if (a.asname or a.name.split(".")[0]) == binding)
                part = ast.Import(names=[alias]) if isinstance(node, ast.Import) else ast.ImportFrom(module=node.module, names=[alias], level=node.level)
                result.append(ast.unparse(part))
                continue
            origin = resolve(*imported)
            if not origin[0].startswith("generator"):
                base, name = origin
                if name is None:
                    result.append(f"import {base} as {binding}")
                else:
                    result.append(f"from {base} import {name}" + (f" as {binding}" if binding != name else ""))
                continue
            if origin[1] is None:
                # Split modules can have definitions in several new destinations.
                used = set()
                for other in ast.walk(self.current_root):
                    parts = qualified(other)
                    if parts and parts[0] == binding and len(parts) > 1:
                        candidate = resolve(origin[0], parts[1])
                        used.add(candidate)
                if not used:
                    used.add(origin)
                for candidate in sorted(used, key=str):
                    line = self.import_line(candidate)
                    if line:
                        result.append(line)
            else:
                line = self.import_line(origin)
                if line:
                    result.append(line)
        indentation = " " * node.col_offset
        self.patch(node, ("\n" + indentation).join(dict.fromkeys(result)) or "pass")

    def visit_Attribute(self, node):
        parts = qualified(node)
        if parts:
            origin = self.binding(parts[0])
            if origin and origin[1] is None and origin[0].startswith("generator") and len(parts) > 1:
                resolved = resolve(origin[0], parts[1])
                replacement = self.local_name(resolved)
                if len(parts) > 2:
                    replacement += "." + ".".join(parts[2:])
                self.patch(node, replacement)
                return
        self.generic_visit(node)

    def visit_Name(self, node):
        origin = self.binding(node.id)
        if origin and origin[0].startswith("generator"):
            if origin[0] == self.module and target(origin)[0] != self.dest:
                self.required.add(origin)
            value = self.local_name(origin)
            if value != node.id:
                self.patch(node, value)

    def visit_Global(self, node):
        new = [self.local_name((self.module, n)) if n in DEFS[self.module] else n for n in node.names]
        self.patch(node, "global " + ", ".join(new))

    def visit_FunctionDef(self, node):
        if not self.scopes:
            name = RENAMES.get((self.module, node.name), node.name)
            if name != node.name:
                start, _ = self.span(node)
                position = self.text.index(node.name, start)
                self.edits.append((position, position + len(node.name), name))
        for decorator in node.decorator_list:
            self.visit(decorator)
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default:
                self.visit(default)
        if node.returns:
            self.visit(node.returns)
        local, imported, glob = set(), {}, set()

        def scan(part):
            if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local.add(part.name)
                return
            if isinstance(part, ast.Global):
                glob.update(part.names)
            if isinstance(part, (ast.Import, ast.ImportFrom)):
                for binding, value in imports(part, self.module):
                    imported[binding] = resolve(*value)
                    local.add(binding)
                return
            if isinstance(part, ast.Name) and isinstance(part.ctx, (ast.Store, ast.Del)):
                local.add(part.id)
            if isinstance(part, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return
            for child in ast.iter_child_nodes(part):
                scan(child)
        for part in node.body:
            scan(part)
        for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg]:
            if arg:
                local.add(arg.arg)
                if arg.annotation:
                    self.visit(arg.annotation)
        self.scopes.append((local - glob, imported))
        for child in node.body:
            self.visit(child)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        # Methods use module globals, not the class attribute namespace.
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for child in node.body:
            self.visit(child)

    def visit_Lambda(self, node):
        for value in [*node.args.defaults, *node.args.kw_defaults]:
            if value:
                self.visit(value)
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg]
        self.scopes.append(({a.arg for a in args if a}, {}))
        self.visit(node.body)
        self.scopes.pop()

    def comprehension(self, node):
        self.scopes.append((set(), {}))
        for generator in node.generators:
            self.visit(generator.iter)
            self.scopes[-1][0].update(n.id for n in ast.walk(generator.target) if isinstance(n, ast.Name))
            for condition in generator.ifs:
                self.visit(condition)
        for value in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
            self.visit(value)
        self.scopes.pop()

    visit_ListComp = comprehension
    visit_SetComp = comprehension
    visit_DictComp = comprehension
    visit_GeneratorExp = comprehension

    def render(self, tree):
        self.current_root = tree
        self.visit(tree)
        text = self.text
        for start, end, value in sorted(set(self.edits), reverse=True):
            text = text[:start] + value + text[end:]
        return text


def main():
    global PACKAGES, TREES, DEFS, BINDINGS, RENAMES, IMPORT_NAMES, MODULE_ALIASES
    if not BEFORE.exists():
        BEFORE.mkdir(parents=True)
        for name in ("generator", "event_evolution", "tests", "scripts"):
            shutil.copytree(ROOT / name, BEFORE / name, ignore=shutil.ignore_patterns("build", "__pycache__"))
    paths = list((BEFORE / "generator").rglob("*.py"))
    PACKAGES = {".".join(p.relative_to(BEFORE).parts[:-1]) for p in paths if p.name == "__init__.py"}
    TREES = {}
    for path in paths:
        module = ".".join(path.relative_to(BEFORE).with_suffix("").parts)
        if module.endswith(".__init__"):
            module = module.removesuffix(".__init__")
        TREES[module] = ast.parse(path.read_text())
    DEFS = {m: definitions(t) for m, t in TREES.items()}
    BINDINGS = {m: dict(pair for n in t.body for pair in imports(n, m)) for m, t in TREES.items()}
    duplicates = defaultdict(list)
    for module, defs in DEFS.items():
        if module not in {m for old in GROUPS.values() for m in old}:
            continue
        for name in defs:
            duplicates[destination(module, name), name].append(module)
    RENAMES = {}
    for (dest, name), modules in duplicates.items():
        if len(modules) > 1:
            for module in modules:
                tag = prefix(module)
                RENAMES[module, name] = f"{tag.upper()}_{name}" if name.isupper() else f"{tag}_{name}"
    RENAMES["generator.sampling.born", "shape"] = "born_shape"
    RENAMES["generator.sampling.born", "variables"] = "sample_born"
    RENAMES["generator.sampling.window", "born_variables"] = "sample_born_window"
    # Prefixes introduced for duplicate names must not collide with another
    # original definition in the combined file.
    final_names = defaultdict(list)
    for module, defs in DEFS.items():
        if module in {m for old in GROUPS.values() for m in old}:
            for name in defs:
                final_names[target((module, name))].append((module, name))
    assert all(len(origins) == 1 for origins in final_names.values()), final_names
    # The function is also used by the independent four-point calculations.
    # Keep this small geometry calculation below hard-coefficient construction.
    MODULE_ALIASES = {}
    IMPORT_NAMES = {}
    symbol_uses = defaultdict(set)
    for module, tree in TREES.items():
        if module not in {m for old in GROUPS.values() for m in old}:
            continue
        for node in ast.walk(tree):
            for binding, imported in imports(node, module):
                if not imported[0].startswith("generator"):
                    continue
                origin = resolve(*imported)
                if origin[1] is not None:
                    symbol_uses[target(origin)[1]].add(origin)
        for name in DEFS[module]:
            origin = module, name
            symbol_uses[target(origin)[1]].add(origin)
    # Imported names that refer to distinct definitions get explicit qualifiers.
    for dest in GROUPS:
        for name, origins in symbol_uses.items():
            for origin in origins:
                if target(origin)[0] != dest and len(origins) > 1:
                    tag = prefix(origin[0])
                    IMPORT_NAMES[dest, origin] = f"{tag.upper()}_{name}" if name.isupper() else f"{tag}_{name}"
    # An old module attribute (e.g. cache.directory) becomes a bare name.
    # Reserve names assigned inside functions so that those references cannot
    # accidentally bind to a local variable after combining modules.
    for dest, modules in GROUPS.items():
        reserved = {node.id for module in modules for node in ast.walk(TREES[module])
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        reserved.update(node.arg for module in modules for node in ast.walk(TREES[module])
                        if isinstance(node, ast.arg))
        for origins in symbol_uses.values():
            for origin in origins:
                name = IMPORT_NAMES.get((dest, origin), target(origin)[1])
                if target(origin)[0] != dest and name in reserved:
                    tag = prefix(origin[0])
                    alias = f"{tag.upper()}_{name}" if name.isupper() else f"{tag}_{name}"
                    while alias in reserved:
                        alias = "imported_" + alias
                    IMPORT_NAMES[dest, origin] = alias
    for dest in GROUPS:
        fragments = []
        for module in GROUPS[dest]:
            path = module_path(module, BEFORE)
            source = path.read_text()
            original = TREES[module]
            selected = []
            for node in original.body:
                declared = names(node)
                if declared and destination(module, declared[0]) != dest:
                    continue
                if not declared and not isinstance(node, (ast.Import, ast.ImportFrom)):
                    # Module docstrings belong to the combined file's description.
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        continue
                selected.append(node)
            # Transform the whole module so import scanning can see references,
            # then retain only the selected top-level statements and comments.
            # Statement indices are not stable when an import becomes several.
            # Use the original source ranges with the same edit list instead.
            visitor = Rewrite(module, dest, source)
            visitor.current_root = ast.Module(body=selected, type_ignores=[])
            visitor.visit(visitor.current_root)
            for origin in sorted(visitor.required):
                line = visitor.import_line(origin)
                if line:
                    fragments.append(line)
            for index, node in enumerate(original.body):
                if node not in selected:
                    continue
                first = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", [])]])
                start = sum(len(line) for line in source.splitlines(keepends=True)[:first-1])
                # Retain the comments immediately preceding this statement.
                lines = source.splitlines(keepends=True)
                lower = original.body[index-1].end_lineno if index else 0
                while first - 1 > lower and (not lines[first-2].strip() or lines[first-2].lstrip().startswith("#")):
                    first -= 1
                start = sum(map(len, lines[:first-1]))
                end = sum(map(len, lines[:node.end_lineno]))
                piece = source[start:end]
                for a, b, value in sorted(set(visitor.edits), reverse=True):
                    if start <= a and b <= end:
                        piece = piece[:a-start] + value + piece[b-start:]
                fragments.append(piece.strip())
        output = '\n\n\n'.join(fragments) + '\n'
        # Empty imports left by definitions combined into the same module.
        output = re.sub(r"(?m)^pass\n+", "", output)
        output = re.sub(r"(?m)^ +pass\n(?=\n)", "", output)
        path = ROOT / (dest.replace(".", "/") + ".py")
        if dest == "generator.tables":
            path = ROOT / "generator/tables/__init__.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output)
    expected = {ROOT / (m.replace(".", "/") + ".py") for m in GROUPS if m != "generator.tables"}
    expected.add(ROOT / "generator/tables/__init__.py")
    for package in ("generator", "generator.kernels", "generator.hard", "generator.events", "generator.analysis"):
        path = ROOT / package.replace(".", "/") / "__init__.py"
        path.write_text('"""' + package.rsplit('.', 1)[-1].capitalize() + ' calculations and commands."""\n')
        expected.add(path)
    for path in (ROOT / "generator").rglob("*.py"):
        if path not in expected:
            path.unlink()
    for path in sorted((ROOT / "generator").rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    # Update test and operational entry points with the same binding resolution.
    for folder in ("tests", "scripts"):
        for path in (BEFORE / folder).rglob("*.py"):
            if path.name == Path(__file__).name:
                continue
            relative = path.relative_to(BEFORE)
            source = path.read_text()
            module = ".".join(relative.with_suffix("").parts)
            tree = ast.parse(source)
            BINDINGS[module] = dict(pair for node in tree.body for pair in imports(node, module))
            DEFS[module] = definitions(tree)
            updated = Rewrite(module, module, source).render(tree)
            (ROOT / relative).write_text(updated)
    clean_imports()
    finish_python()
    consolidate_cpp()
    print(f"Wrote {len(expected)} Python files; original sources retained in {BEFORE.relative_to(ROOT)}")


def clean_imports():
    """Remove imports made redundant by combining their original modules."""
    for path in (ROOT / "generator").rglob("*.py"):
        for _ in range(8):
            source = path.read_text()
            tree = ast.parse(source)
            report = io.StringIO()
            check(source, str(path), Reporter(report, report))
            unused = {int(line.split(":")[1]) for line in report.getvalue().splitlines()
                      if " imported but unused" in line}
            lines = source.splitlines(keepends=True)
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            seen, edits = set(), []
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                key = ast.dump(node, include_attributes=False)
                duplicate = node.col_offset == 0 and key in seen
                if node.col_offset == 0:
                    seen.add(key)
                if duplicate or node.lineno in unused:
                    edits.append((offsets[node.lineno-1], offsets[node.end_lineno],
                                  " " * node.col_offset + "pass\n" if node.col_offset else ""))
            if not edits:
                break
            for start, end, replacement in sorted(edits, reverse=True):
                source = source[:start] + replacement + source[end:]
            path.write_text(source)


def finish_python():
    descriptions = {
        "generator": "Hard scattering, showers and hadron observables.",
        "generator.kernels": "Coordinate and momentum integrals, with their cache builders.",
        "generator.hard": "Physical inputs and hard-scattering coefficients.",
        "generator.tables": "Hard-table axes, fields and geometric conventions.",
        "generator.events": "Sampling, matching, showers and event execution.",
        "generator.analysis": "Hadron observables, statistical estimates and plots.",
        "generator.config": "Configuration validation and explicitly selected runtime settings.",
        "generator.files": "JSON, event records, weights and run-file formats.",
        "generator.programs": "Native parameter files, process environment and CMake execution.",
        "generator.kernels.build": "Build, shard and publish coordinate and gluon kernel caches.",
        "generator.kernels.coordinate": "Coordinate quadrature, cache loading and integration recipes.",
        "generator.kernels.inclusive": "Inclusive radial integrals and their quadrature rules.",
        "generator.kernels.four_point": "Four-point integrals, convergence rules and H projection.",
        "generator.hard.models": "Dipole models, coupling and projectile PDFs.",
        "generator.hard.common_fraction": "Hard coefficients with a common momentum fraction.",
        "generator.hard.physical_fraction": "Hard coefficients with the physical momentum fractions.",
        "generator.hard.coefficients": "Inclusive, real-emission and subtraction coefficients.",
        "generator.tables.build": "Construct inclusive and inelastic hard tables in worker shards.",
        "generator.tables.read": "Validate, bind and interpolate hard-table bundles.",
        "generator.tables.refine": "Refine selected inelastic hard-table integrals.",
        "generator.events.phase_space": "Kinematics, support and transformations of sampled variables.",
        "generator.events.proposals": "Normalized Born and pair proposals, including finite windows.",
        "generator.events.sampling": "Seed allocation and construction of the hard-draw bank.",
        "generator.events.densities": "Independent arbitrary-precision proposal densities.",
        "generator.events.partons": "Calculate parton states, signed weights and shower requests.",
        "generator.events.programs": "Write native inputs and execute shower and fragmentation programs.",
        "generator.events.matching": "Evaluate native first-emission rates and inverse counters.",
        "generator.events.shower": "Run shower requests and collect their hadron records.",
        "generator.events.run": "Prepare runs, process draws and evaluate outside counterterms.",
        "generator.analysis.observables": "Measure hadron spectra and pair observables.",
        "generator.analysis.statistics": "Combine signed contributions and estimate uncertainties.",
        "generator.analysis.spectra": "Analyze one run and publish its spectra.",
        "generator.analysis.comparison": "Compare target profiles and summarize paired measurements.",
        "generator.analysis.plots": "Plot spectra, signed components and paired estimates.",
        "generator.cli": "Command-line entry points for the generator workflow.",
        "generator.__main__": "Run the generator command-line interface.",
    }
    for path in (ROOT / "generator").rglob("*.py"):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        source = path.read_text()
        if module in ("generator.events.run", "generator.tables.build"):
            source = source.replace("Path(__file__).resolve().parents[1]", "Path(__file__).resolve().parents[2]")
        source = source.replace("event_evolution/src/mgbw_coordinate.cpp", "event_evolution/src/coordinate_kernel.cpp")
        source = source.replace("event_evolution/include/mgbw_coordinate_kernel.hpp", "event_evolution/include/coordinate_kernel.hpp")
        source = source.replace("generator/hard/coordinate_cache.py", "generator/kernels/coordinate.py")
        if module == "generator.kernels.build":
            source = source.replace("+ Path(__file__).read_bytes()).hexdigest()",
                                    '+ Path(__file__).read_bytes()\n                                      + (COORDINATE_SOURCE / "generator/kernels/coordinate.py").read_bytes()).hexdigest()')
        # These two unused assignments were already present before consolidation.
        if module in ("generator.events.phase_space", "generator.events.proposals"):
            source = re.sub(r"(?m)^ +shape = p.shape\n", "", source)
        if module == "generator.events.sampling":
            source = source.replace("    pass\n    pass\n", "")
        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)
        header, body = [], []
        import_nodes = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        import_lines = {i for n in import_nodes for i in range(n.lineno-1, n.end_lineno)}
        doc = tree.body[0] if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str) else None
        for n in import_nodes:
            header.append("".join(lines[n.lineno-1:n.end_lineno]).strip())
        for i, line in enumerate(lines):
            if i not in import_lines and not (doc and doc.lineno-1 <= i < doc.end_lineno):
                body.append(line)
        # Group imports from the same source without rewriting function bodies.
        plain, grouped = set(), defaultdict(list)
        for item in header:
            node = ast.parse(item).body[0]
            if isinstance(node, ast.Import):
                plain.add(item)
            else:
                for alias in node.names:
                    text = alias.name + (f" as {alias.asname}" if alias.asname else "")
                    if text not in grouped[node.module]:
                        grouped[node.module].append(text)
        combined = []
        for origin, entries in sorted(grouped.items()):
            entry = f"from {origin} import " + ", ".join(sorted(entries))
            if len(entry) > 100:
                entry = f"from {origin} import (\n" + "".join(f"    {e},\n" for e in sorted(entries)) + ")"
            combined.append(entry)
        future = [s for s in combined if s.startswith("from __future__")]
        external = sorted(plain) + [s for s in combined if not s.startswith(("from generator.", "from __future__"))]
        internal = [s for s in combined if s.startswith("from generator.")]
        body_text = re.sub(r"\n{4,}", "\n\n\n", "".join(body)).strip()
        blocks = ['"""' + descriptions[module] + '"""', *["\n".join(group) for group in (future, external, internal) if group], body_text]
        path.write_text("\n\n".join(block for block in blocks if block) + "\n")
    check_file = ROOT / "tests/kernel_build_check.py"
    check_file.write_text(check_file.read_text().replace("src/mgbw_coordinate.cpp", "src/coordinate_kernel.cpp")
                          .replace("src/mgbw_h_projection.cpp", "src/projection_kernel.cpp"))


def consolidate_cpp():
    groups = {
        "event.hpp": ["incoming_types.hpp", "kinematics.hpp", "recoil_overlay.hpp"],
        "event_io.hpp": ["io.hpp"],
        "parameters.hpp": ["runtime_parameters.hpp"],
        "coupling.hpp": ["shared_coupling.hpp"],
        "precision.hpp": ["mp_budget.hpp"],
        "joint_shower.hpp": ["fsr_candidate_cutoff.hpp", "fsr_roundoff.hpp"],
        "pb_shower.hpp": ["pb_angular_proposal.hpp", "log_evolution_clock.hpp", "tmd_shower.hpp"],
        "pb_density.hpp": ["pb_target_density.hpp", "pb_momentum_bounds.hpp", "dipole_pb_density.hpp",
                           "native_pb_density.hpp", "pb_density_envelope.hpp"],
        "pb_recoil.hpp": ["recoil_support.hpp", "resume_certified_recoil_envelope.hpp",
                          "resume_certified_scale_upper.hpp"],
        "pb_resume.hpp": ["resume_pb_resume.hpp"],
        "pb_boundary.hpp": ["mp_boundary_veto.hpp"],
        "coordinate_kernel.hpp": ["mgbw_coordinate_kernel.hpp"],
    }
    sources = {
        "alpha_freeze.cpp": "alpha_freeze.cpp", "coupling_c_api.cpp": "coupling.cpp",
        "first_rates.cpp": "first_emission.cpp", "large_x_isr.cpp": "joint_shower.cpp",
        "gluon_fsr.cpp": "gluon_shower.cpp", "hadronization.cpp": "fragmentation.cpp",
        "pb_shower.cpp": "pb_shower.cpp", "recoil.cpp": "pb_recoil.cpp",
        "pb_boundary.cpp": "pb_boundary.cpp", "mgbw_coordinate.cpp": "coordinate_kernel.cpp",
        "mgbw_h_projection.cpp": "projection_kernel.cpp",
    }
    header_map = {old: new for new, old_names in groups.items() for old in old_names}
    replacements = {**header_map, **sources}
    original = BEFORE / "event_evolution"
    output = ROOT / "event_evolution"

    def rewrite(source, own=None):
        def replace(match):
            name = replacements.get(match[1], match[1])
            return "" if name == own else '#include "' + name + '"'
        source = re.sub(r'#include "([^"\n]+)"', replace, source)
        return source

    for new, old_names in groups.items():
        parts = []
        for old in old_names:
            source = (original / "include" / old).read_text()
            source = re.sub(r"(?m)^#pragma once\s*\n", "", source)
            parts.append(rewrite(source, new).strip())
        (output / "include" / new).write_text("#pragma once\n\n" + "\n\n".join(parts) + "\n")
    for path in (output / "include").glob("*.hpp"):
        if path.name not in groups:
            path.unlink()
    for old, new in sources.items():
        source = (original / "src" / old).read_text()
        if old == "large_x_isr.cpp":
            commit = (original / "include/commit_hard_isr.hpp").read_text()
            commit = re.sub(r"(?m)^#pragma once\s*\n", "", commit)
            source = source.replace('#include "commit_hard_isr.hpp"', commit.rstrip())
        source = rewrite(source)
        (output / "src" / new).write_text(source)
    for path in (output / "src").glob("*.cpp"):
        if path.name not in sources.values():
            path.unlink()
    for path in (original / "pythia8318").rglob("*"):
        if path.suffix in (".cc", ".h"):
            (output / path.relative_to(original)).write_text(rewrite(path.read_text()))
    for relative in ("CMakeLists.txt", "kernels/CMakeLists.txt"):
        source = (original / relative).read_text()
        for old, new in sources.items():
            source = source.replace(old, new)
        source = source.replace("generator/hard/coordinate_cache.py", "generator/kernels/build.py")
        source = source.replace("generator/hard/h_coordinates.py", "generator/kernels/build.py")
        source = source.replace("generator/hard/h_projection.py", "generator/kernels/four_point.py")
        (output / relative).write_text(source)


if __name__ == "__main__":
    main()
