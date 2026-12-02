"""Select and load the shared solver for limit-aware PowerFactory exports."""

import sys
from collections import defaultdict
from functools import cache
from math import isfinite
from numbers import Integral, Real
from pathlib import Path


LIMIT_AWARE_SOLVER = "powerfactory_limit_aware"
STANDARD_SOLVER = "pandapower"


def solver_name(net) -> str:
    """Ordinary exports can contain operating-point data without a slack model."""
    if "powerfactory_slack_limits" not in net:
        return STANDARD_SOLVER

    limits = net["powerfactory_slack_limits"]
    context = net.get("powerfactory_operating_point")
    options = context.get("pandapower_options") if isinstance(context, dict) else None
    if not isinstance(limits, dict) or not isinstance(options, dict):
        raise ValueError("Expected powerfactory_slack_limits and powerfactory_operating_point.pandapower_options.")
    for key in ("enforce_q_lims", "enforce_p_lims", "run_control"):
        if type(options.get(key)) is not bool:
            raise ValueError(f"Expected a boolean pandapower option {key!r} in the PowerFactory export.")
    if not isinstance(limits.get("source"), str) or not limits["source"].strip():
        raise ValueError("Expected a source identifier in the PowerFactory slack-limit metadata.")
    for key in ("ext_grid_index", "bus_index"):
        value = limits.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"Expected an integer {key!r} in the PowerFactory slack-limit metadata.")
    voltage = limits.get("vm_set_pu")
    if not _finite_number(voltage) or voltage <= 0:
        raise ValueError("Expected a positive nominal voltage in the PowerFactory slack-limit metadata.")
    if options["enforce_q_lims"]:
        low, high = limits.get("min_q_mvar"), limits.get("max_q_mvar")
        if not (_finite_number(low) and _finite_number(high) and low <= high):
            raise ValueError("Expected finite, ordered PowerFactory slack reactive-power limits.")
    return LIMIT_AWARE_SOLVER


def _finite_number(value) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
    except OverflowError:
        return False


@cache
def _shared_solver():
    scripts = Path(__file__).resolve().parents[2] / "powerfactory-to-pandapower" / "scripts"
    if scripts.is_dir() and str(scripts) not in sys.path:
        sys.path.append(str(scripts))
    try:
        from load_flow_solver import solve_with_limits
    except ImportError as exc:
        raise RuntimeError("The shared PowerFactory load-flow solver is unavailable in this CONDUCTOR installation.") from exc
    return solve_with_limits


def solve_limit_aware(net):
    """Return a solved copy without changing the imported starting point."""
    return _shared_solver()(net)


def generator_outages(net) -> tuple[dict, list]:
    """Match PowerFactory generating assets to rows in older notebook exports."""
    sources = net.powerfactory_operating_point.get("generators")
    if not isinstance(sources, list):
        return {}, [{"reason": "Export is missing PowerFactory generator source metadata."}]

    rows_by_name = defaultdict(list)
    for table in ("gen", "sgen"):
        for idx, name in net[table]["name"].items():
            if isinstance(name, str):
                rows_by_name[name].append((table, int(idx)))

    sources_by_name = defaultdict(list)
    pending = []
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("source"), str) or "active" not in source:
            pending.append({"reason": "Export contains incomplete PowerFactory generator source metadata."})
            continue
        path = source["source"]
        name, _, source_type = path.replace("\\", "/").rsplit("/", 1)[-1].rpartition(".")
        if source_type in ("ElmSym", "ElmGenstat", "ElmPvsys"):
            sources_by_name[name].append(source)

    assets = {}
    for name, sources in sources_by_name.items():
        active = [source for source in sources if source["active"] and not source.get("is_motor")]
        if not active:
            continue
        rows = rows_by_name[name]
        if len(sources) != 1 or len(rows) != 1:
            pending.append({"name": name, "reason": "Generator could not be matched to one exported row."})
        elif active[0].get("parallel_units") not in (None, 1):
            pending.append({"name": name, "reason": "Exported row represents multiple physical units."})
        else:
            assets[rows[0]] = name
    return assets, pending
