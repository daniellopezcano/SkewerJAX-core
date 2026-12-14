"""The architecture of SkewerJAX as data: one specification of the dependency graph (DAG) of the ingredients, rendered by
``utils.plotting.plot_dag`` (matplotlib, the notebooks) and by ``dag_to_mermaid`` (the README; ``tests/test_utils.py``
checks that the README's diagram is the one of this specification, and that every module, function and import it names
exists).

* ``DagNode``: an ingredient, its realm (``DagSpec.realms``: the background band of the figure), its module(s) and key
  functions or classes (``api``), fully qualified;
* ``DagEdge``: a dependency of the code, from an ingredient to what needs it, with the functions that implement it
  (``impl``, "module:name", fully qualified) and the array it carries (``shape``);
* ``DagSpec``: the nodes, the edges, the external ones (drawn with ``external=True``), the notebooks of each ingredient,
  the realms, the slots of the figure (``grid``: (column, row)), the routes and ports of the edges that do not follow the
  default ones, and where the legend goes; ``CORE_DAG`` is the pipeline of this repository (the gas, the skewers, the
  deposition and tau). The sibling repositories (SkewerJAX-stats, -fake_spectra, -convergence) extend it with
  ``CORE_DAG.extend(...)``: their pipelines take core as an input;
* ``dag_to_mermaid``, ``module_tree``, ``readme_blocks``: the README texts.

Imports nothing from the other subpackages (standard library only).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import NamedTuple

PACKAGE = Path(__file__).resolve().parents[1]  # skewerjax/


class DagNode(NamedTuple):
    name: str
    detail: str  # mathtext (a short description; the figure draws the name, this and the module)
    text: str  # plain text (Mermaid)
    module: str  # the module(s), fully qualified, comma separated
    realm: str  # a key of DagSpec.realms (the background band), or "external"
    api: str  # the key functions and classes, comma separated (each defined in one of ``module``)


class DagEdge(NamedTuple):
    a: str
    b: str
    kind: str  # "solid": a required input | "optional": optional input or data only | "external"
    label: str | None  # what the edge carries (mathtext): numbered on the figure, in its key
    impl: tuple  # "module:name" (fully qualified): the functions or classes that implement the dependency
    shape: str | None = None  # the array (or object) the edge carries (Mermaid)


class DagSpec(NamedTuple):
    nodes: dict  # {key: DagNode}
    edges: tuple  # DagEdge
    external: tuple  # DagEdge, drawn with plot_dag(external=True)
    notebooks: dict  # {key: "01, 10"}: the notebooks of an ingredient (this repository's)
    realms: dict  # {realm: (label, PALETTE key of its band)}
    grid: dict  # {key: (column, row)}: the slots of the figure
    routes: dict  # {(a, b): "drop" | "back" | "below" | "around"}: the edges off the default routes
    ports: dict  # {(a, b): (start, end)}: the offsets of an edge's ends along their sides, in ports
    legend: tuple  # (columns, row): the legend at the mean of those columns' centres, on that row

    def extend(
        self, nodes=None, edges=(), external=(), notebooks=None, realms=None, grid=None, routes=None, ports=None, legend=None
    ):
        """This specification with more ingredients (a sibling repository's pipeline on top of this one); ``notebooks``
        replaces the notebooks of every ingredient (a repository lists its own)."""
        return DagSpec(
            {**self.nodes, **(nodes or {})},
            tuple(self.edges) + tuple(edges),
            tuple(self.external) + tuple(external),
            dict(notebooks if notebooks is not None else self.notebooks),
            {**self.realms, **(realms or {})},
            {**self.grid, **(grid or {})},
            {**self.routes, **(routes or {})},
            {**self.ports, **(ports or {})},
            self.legend if legend is None else legend,
        )


N = DagNode
CORE_NODES = {
    "lines": N("lines", "LineBundle", "LineBundle", "skewerjax.core.lines", "core", "LineBundle, get_line, get_mass_amu"),
    "cosmology": N("cosmology", "Cosmology, a(x)", "Cosmology, a(x)", "skewerjax.core.cosmology", "core", "Cosmology"),
    "skewers": N(
        "skewers",
        "SkewerBundle, lattice",
        "SkewerBundle; lattice of paths",
        "skewerjax.core.skewers",
        "core",
        "SkewerBundle, lattice_columns, lattice_points",
    ),
    "samplers": N(
        "toy fields",
        "PowerLawGRF → cells",
        "PowerLawGRF → cells",
        "skewerjax.simulations.grf, skewerjax.simulations.toy_cells",
        "simulations",
        "PowerLawGRF, grf_cells",
    ),
    "simulation": N(
        "simulation outputs",
        "snapshot → cells",
        "TNG snapshot → cells",
        "skewerjax.simulations.snapshot_cells",
        "simulations",
        "snapshot_cells, select_cells_in_region",
    ),
    "fields": N("gas cells", "Cells: n, T, v", "Cells: n, T, v", "skewerjax.core.cells", "core", "Cells, cells_on_grid"),
    "deposition": N(
        "deposition",
        "cells → pieces",
        "cells → pieces",
        "skewerjax.core.absorbers, skewerjax.core.deposition",
        "core",
        "cell_pieces, voronoi_segments, absorber_pieces",
    ),
    "profiles": N(
        "line profiles",
        r"Voigt $\phi_j(v)$ per piece",
        "Voigt φ_j(v) per piece",
        "skewerjax.core.line_profiles",
        "core",
        "line_profiles, voigt_widths_GHz",
    ),
    "tau": N(
        "optical depth",
        r"$\tau(v)$, $T=e^{-\tau}$",
        "τ(v), T = e^−τ",
        "skewerjax.core.optical_depth",
        "core",
        "compute_optical_depth, Pieces",
    ),
}
E = DagEdge
CORE_EDGES = (
    E("cosmology", "skewers", "optional", "a(x) (or manual)", ("skewerjax.core.skewers:SkewerBundle",), "a(x)"),
    E(
        "lines",
        "simulation",
        "optional",
        "ion masses",
        ("skewerjax.simulations.gas_physics:Ion", "skewerjax.core.lines:get_mass_amu"),
    ),
    E("samplers", "fields", "solid", None, ("skewerjax.simulations.toy_cells:grf_cells",), "Cells (N³)"),
    E("simulation", "fields", "solid", None, ("skewerjax.simulations.snapshot_cells:snapshot_cells",), "Cells (N_cells)"),
    E(
        "fields",
        "deposition",
        "solid",
        None,
        ("skewerjax.core.absorbers:cell_pieces", "skewerjax.core.deposition:voronoi_segments"),
    ),
    E(
        "skewers",
        "deposition",
        "solid",
        "points, a(x)",
        ("skewerjax.core.absorbers:bundle_frame", "skewerjax.core.skewers:lattice_points"),
        "points (N_sk, N_pt, 3)",
    ),
    E("deposition", "profiles", "solid", r"T, $v_\parallel$, a", ("skewerjax.core.optical_depth:optical_depth_kernel",)),
    E(
        "deposition",
        "tau",
        "solid",
        r"$n\,\ell/a^2$ of the pieces",
        ("skewerjax.core.optical_depth:compute_optical_depth",),
        "Pieces (N_lines, N_sk, N_p)",
    ),
    E("lines", "profiles", "solid", "atomic data: λ, A₂₁, m", ("skewerjax.core.line_profiles:voigt_widths_GHz",)),
    E(
        "lines",
        "tau",
        "solid",
        "f, λ, line offsets Δv",
        ("skewerjax.core.spectral:frequency_offset_GHz", "skewerjax.core.optical_depth:wrap_to_ref_line"),
    ),
    E("profiles", "tau", "solid", None, ("skewerjax.core.line_profiles:line_profiles",)),
)
CORE_DAG = DagSpec(
    nodes=CORE_NODES,
    edges=CORE_EDGES,
    external=(),
    notebooks={
        "lines": "01",
        "cosmology": "02",
        "skewers": "03, 07, 08",
        "samplers": "04",
        "fields": "04, 05, 07, 08, 09, 10, 11",
        "simulation": "05, 07, 08, 09, 10, 11",
        "profiles": "06, 07, 10",
        "deposition": "07, 08, 09",
        "tau": "07, 08, 09, 10, 11",
    },
    realms={"core": ("core", "grey"), "simulations": ("simulations", "green")},
    grid={  # (column, row); rows in units of the row unit of ``plotting._dag_layout`` (rows ±1 only where row 0 is free)
        "simulation": (0, 1),
        "samplers": (0, -1),
        "fields": (1, 0),
        "deposition": (2, 0),
        "skewers": (2, -2),
        "cosmology": (3, -2),
        "profiles": (3, 0),
        "lines": (3, 2),
        "tau": (4, 0),
    },
    routes={("lines", "simulation"): "back", ("deposition", "tau"): "below"},
    ports={
        ("samplers", "fields"): (0, -1),
        ("skewers", "deposition"): (-1, -1),
        ("deposition", "tau"): (1, -1),
        ("lines", "tau"): (0, -1),
        ("lines", "simulation"): (0, 1),
    },
    legend=((4,), -2),
)


# ---------------------------------------------------------------------------------------------------- Mermaid
def _mm(text: str) -> str:
    """Text for a Mermaid label (quoted: no double quotes, no backticks inside)."""
    return text.replace('"', "'").replace("`", "")


def dag_to_mermaid(spec: DagSpec = CORE_DAG, *, external: bool = False) -> str:
    """A Mermaid flowchart of ``spec``: the ingredients as boxes (name, plain detail and module), grouped in the bands of
    their realm; the edges labelled with the functions that implement them and the array they carry; optional edges
    dotted; ``external`` adds the external ones."""
    nodes = {k: v for k, v in spec.nodes.items() if external or v.realm != "external"}
    out = ["flowchart LR"]

    def box(k, n):
        return f'{k}["<b>{_mm(n.name)}</b><br/>{_mm(n.text)}<br/><code>{n.module}</code>"]'

    for realm, (label, _) in spec.realms.items():
        members = [k for k, n in nodes.items() if n.realm == realm]
        if not members:
            continue
        out.append(f'    subgraph {realm}_band["{label}"]')
        out += [f"        {box(k, nodes[k])}" for k in members]
        out.append("    end")
    out += [f"    {box(k, n)}" for k, n in nodes.items() if n.realm not in spec.realms]
    for e in list(spec.edges) + (list(spec.external) if external else []):
        if e.a not in nodes or e.b not in nodes:
            continue
        funcs = ", ".join(i.split(":")[1] for i in e.impl)
        lab = _mm(funcs + (f"<br/>{e.shape}" if e.shape else ""))
        arrow = "-.->" if e.kind in ("optional", "external") else "-->"
        out.append(f'    {e.a} {arrow}|"{lab}"| {e.b}')
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------- the module tree
_SKIP = {"__pycache__", "cloudy_tables"}  # not modules (cloudy_tables: the CLOUDY data, NOTICE)


def _first_line(path: Path, width: int = 84) -> str:
    """The first sentence of a module's docstring (its first line; a sentence ends at ". " before a capital, not after
    an abbreviation), cut at a word to ``width`` characters (empty if none)."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text()))
    except SyntaxError:
        return ""
    line = doc.strip().splitlines()[0] if doc else ""
    m = re.search(r"(?<!\bal)(?<!\bEqs)(?<!\bEq)(?<!\be\.g)\.\s+(?=[A-Z])", line)
    line = line[: m.start()] if m else line.rstrip(".")
    return line if len(line) <= width else line[: width - 1].rsplit(" ", 1)[0].rstrip(",;:(") + " …"


def module_tree(root: Path = PACKAGE) -> str:
    """The tree of a package's modules (``root``: the package folder), each with the first sentence of its docstring (a
    folder: that of its ``__init__.py``)."""
    rows = [f"{root.name}/".ljust(30) + f"# {_first_line(root / '__init__.py')}"]

    def walk(d: Path, indent: str):
        kids = sorted(
            p
            for p in d.iterdir()
            if p.name not in _SKIP and p.name != "__init__.py" and (p.suffix == ".py" or (p / "__init__.py").exists())
        )
        for i, p in enumerate(kids):
            last = i == len(kids) - 1
            branch = "└── " if last else "├── "
            if p.is_dir():
                rows.append(f"{indent}{branch}{p.name}/".ljust(30) + f"# {_first_line(p / '__init__.py')}")
                walk(p, indent + ("    " if last else "│   "))
            else:
                rows.append(f"{indent}{branch}{p.name}".ljust(30) + f"# {_first_line(p)}")

    walk(root, "")
    return "\n".join(r.rstrip() for r in rows)


def readme_blocks(spec: DagSpec = CORE_DAG, root: Path = PACKAGE, *, external: bool = False) -> dict:
    """The generated blocks of a README, {marker: text}: the pipeline (Mermaid) and the module tree. The README holds
    each between ``<!-- BEGIN <marker> -->`` and ``<!-- END <marker> -->``."""
    return {
        "pipeline": "```mermaid\n" + dag_to_mermaid(spec, external=external) + "\n```",
        "tree": "```\n" + module_tree(root) + "\n```",
    }


def readme_block(text: str, marker: str) -> str:
    """The text between ``<!-- BEGIN marker -->`` and ``<!-- END marker -->`` of a README (stripped)."""
    m = re.search(rf"<!-- BEGIN {marker} -->\n(.*?)\n<!-- END {marker} -->", text, re.S)
    if m is None:
        raise ValueError(f"no block {marker!r} in the README.")
    return m.group(1).strip()
