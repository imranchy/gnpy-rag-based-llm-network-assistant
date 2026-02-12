"""
gnpy_adapter.py (GNPy 2.13 compatible)

What this does (robust + sane defaults)
- Builds a minimal *line-system* GNPy topology JSON for ONLY the requested path:
    TRX_src -> (Fiber -> EDFA)* -> TRX_dst
- Reads *real* type_variety values from your installed eqpt_config.json (supports list-style sections)
- Loads and propagates a small WDM comb (default 3 channels)
- Computes OSNR on the middle channel

Key fixes implemented
1) eqpt_config.json may store categories as LISTS -> we extract type_variety from list entries.
2) Fiber params must include loss_coef (required), and we set att_in/con_in/con_out to 0.0 to avoid None math.
   (We do NOT set att_out because your YANG schema rejects it.)
3) EDFA out_voa can be None in some installs -> we patch it to 0.0 after load_network().
4) We skip Transceiver nodes in propagation (they may expect service context).
5) IMPORTANT: EDFA gain is now set per-span based on estimated span loss:
     gain_target = (fiber_loss + connectors + margin)
   This prevents unrealistic power decay and absurd OSNR.

You can tune all modeling knobs via compute_osnr_db_for_path() parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import tempfile
import inspect
import traceback

import networkx as nx

from gnpy.tools.json_io import load_equipment, load_network
from gnpy.core.info import create_input_spectral_information


# -------------------------- defaults you can override --------------------------

DEFAULT_LOSS_COEF_DB_PER_KM = 0.2     # dB/km (typical SSMF starting point)
DEFAULT_CONNECTOR_LOSS_DB = 0.0       # dB per fiber end (con_in/con_out). Set >0 if desired.
DEFAULT_EDFA_MARGIN_DB = 0.0          # dB margin added to span-loss when setting gain_target
DEFAULT_GAIN_MIN_DB = 0.0             # optional clamp
DEFAULT_GAIN_MAX_DB = 35.0            # typical EDFA max gain range (varies by amplifier)
DEFAULT_OSNR_REF_BW_HZ = 12.5e9       # 0.1 nm reference bandwidth ~ 12.5 GHz

# If True, we return OSNR normalized to DEFAULT_OSNR_REF_BW_HZ using baud_rate_hz as noise BW proxy.
# If False, we return raw 10log10(signal/ase) as stored in SI.
DEFAULT_NORMALIZE_OSNR_TO_REF_BW = True


# -------------------------- helpers --------------------------

def dbm_to_watt(p_dbm: float) -> float:
    """Convert dBm to Watts."""
    return 10 ** ((p_dbm - 30.0) / 10.0)


def _uid(s: str) -> str:
    return str(s).replace(" ", "_").replace("-", "_")


def _safe_edge_distance_km(G: nx.Graph, u: str, v: str) -> float:
    d = G.get_edge_data(u, v) or {}
    if "distance_km" in d and d["distance_km"] is not None:
        return float(d["distance_km"])
    if "weight" in d and d["weight"] is not None:
        return float(d["weight"])
    return 0.0


def _pick_first_variety_from_eqpt_json(eqpt_json: Path, category: str) -> Optional[str]:
    """
    Extract a valid type_variety from eqpt_config.json for a given category.

    Supports both schemas:
      A) category is a dict mapping variety_name -> params
      B) category is a list of dicts, each with "type_variety"
    """
    data = json.loads(eqpt_json.read_text(encoding="utf-8"))
    block = data.get(category)

    # Schema A: mapping (dict)
    if isinstance(block, dict) and block:
        # prefer "real variety entries" that map to dicts
        for k, v in block.items():
            if isinstance(v, dict):
                return k
        return next(iter(block.keys()))

    # Schema B: list
    if isinstance(block, list) and block:
        for item in block:
            if isinstance(item, dict):
                tv = item.get("type_variety")
                if isinstance(tv, str) and tv.strip():
                    return tv.strip()

    return None


def _make_wdm_comb(
    *,
    f_center_hz: float = 193.1e12,
    spacing_hz: float = 75e9,
    n_ch: int = 3,
    baud_rate_hz: float = 64e9,
    roll_off: float = 0.1,
    tx_power_dbm: float = 0.0,
    tx_osnr_db: float = 100.0,
):
    """
    Create a small WDM comb.
    We inspect installed signature for portability across minor GNPy changes.
    """
    sig = inspect.signature(create_input_spectral_information)
    names = list(sig.parameters.keys())

    half = (n_ch - 1) / 2.0
    f_min = f_center_hz - half * spacing_hz
    f_max = f_center_hz + half * spacing_hz

    kwargs: Dict[str, Any] = {}
    for p in names:
        if p == "f_min":
            kwargs[p] = f_min
        elif p == "f_max":
            kwargs[p] = f_max
        elif p == "roll_off":
            kwargs[p] = roll_off
        elif p == "baud_rate":
            kwargs[p] = baud_rate_hz
        elif p == "spacing":
            kwargs[p] = spacing_hz
        elif p == "tx_osnr":
            kwargs[p] = tx_osnr_db
        elif p in ("tx_power", "power"):
            kwargs[p] = dbm_to_watt(tx_power_dbm)
        elif p == "delta_pdb":
            kwargs[p] = 0

    si = create_input_spectral_information(**kwargs)

    # Some elements expect this reference to exist
    if getattr(si, "ref_pch_in_dbm", None) is None:
        si.ref_pch_in_dbm = float(tx_power_dbm)

    return si


def _extract_osnr_db_from_si(
    si,
    *,
    baud_rate_hz: float,
    normalize_to_ref_bw: bool,
    ref_bw_hz: float,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Compute OSNR on the middle channel.

    If normalize_to_ref_bw:
      OSNR_ref(dB) = 10log10( P_signal / (P_ASE * (B_ref / B_noise)) )
    Here we use B_noise ~= baud_rate_hz as a practical proxy for SI noise integration BW.
    (This is a “good default” for planning-like outputs; refine later if you need strict compliance.)

    Returns: (center_thz, osnr_db, p_sig_w, p_ase_w)
    """
    sig = getattr(si, "signal", None)
    ase = getattr(si, "ase", None)
    if sig is None or ase is None or len(sig) == 0 or len(ase) == 0:
        return None, None, None, None

    idx = len(sig) // 2
    p_sig = float(sig[idx])
    p_ase = float(ase[idx])

    if not (p_sig > 0 and p_ase > 0):
        return None, None, p_sig, p_ase

    if normalize_to_ref_bw and baud_rate_hz > 0 and ref_bw_hz > 0:
        ase_ref = p_ase * (float(ref_bw_hz) / float(baud_rate_hz))
        if ase_ref <= 0:
            return None, None, p_sig, p_ase
        osnr_db = 10.0 * math.log10(p_sig / ase_ref)
    else:
        osnr_db = 10.0 * math.log10(p_sig / p_ase)

    # best-effort center frequency
    center_thz = None
    carriers = getattr(si, "carriers", None)
    if carriers:
        try:
            c_list = list(carriers)
            if idx < len(c_list):
                f = getattr(c_list[idx], "frequency", None)
                if f is not None:
                    center_thz = float(f) / 1e12
        except Exception:
            pass

    return center_thz, osnr_db, p_sig, p_ase


# -------------------------- topology builder --------------------------

def _build_path_network_json(
    eqpt_json: Path,
    path_nodes: List[str],
    G: nx.Graph,
    *,
    loss_coef_db_per_km: float,
    connector_loss_db: float,
    edfa_margin_db: float,
    gain_min_db: float,
    gain_max_db: float,
) -> Dict[str, Any]:
    """
    Minimal line topology:
      TRX_src -> (Fiber -> EDFA)* -> TRX_dst

    Fiber params (YANG-safe in your install):
      - length, length_units, loss_coef
      - att_in, con_in, con_out
    DO NOT include att_out (your YANG loader rejects it).
    """

    trx_var = _pick_first_variety_from_eqpt_json(eqpt_json, "Transceiver")
    edfa_var = _pick_first_variety_from_eqpt_json(eqpt_json, "Edfa")
    fiber_var = _pick_first_variety_from_eqpt_json(eqpt_json, "Fiber")

    if not fiber_var:
        raise RuntimeError("Could not find any Fiber type_variety in eqpt_config.json.")
    if not trx_var:
        raise RuntimeError("Could not find any Transceiver type_variety in eqpt_config.json.")
    if not edfa_var:
        raise RuntimeError("Could not find any Edfa type_variety in eqpt_config.json.")

    elements: List[Dict[str, Any]] = []
    connections: List[Dict[str, str]] = []

    src_uid = f"TRX_{_uid(path_nodes[0])}"
    dst_uid = f"TRX_{_uid(path_nodes[-1])}"

    elements.append({
        "uid": src_uid,
        "type": "Transceiver",
        "type_variety": trx_var,
    })

    prev_uid = src_uid

    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        dist_km = _safe_edge_distance_km(G, u, v)
        if dist_km <= 0:
            raise RuntimeError(f"Edge distance missing/invalid for {u}->{v}. Got dist_km={dist_km}")

        fiber_uid = f"Fiber_{_uid(u)}_{_uid(v)}"
        edfa_uid = f"Edfa_{_uid(u)}_{_uid(v)}"

        # Fiber (schema-valid params)
        elements.append({
            "uid": fiber_uid,
            "type": "Fiber",
            "type_variety": fiber_var,
            "params": {
                "length": float(dist_km),
                "length_units": "km",
                "loss_coef": float(loss_coef_db_per_km),

                # Prevent NoneType issues in Fiber.propagate()
                "att_in": 0.0,
                "con_in": float(connector_loss_db),
                "con_out": float(connector_loss_db),
            },
        })

        # Compute a sane gain target from span loss:
        # span_loss = fiber_loss + connectors + margin
        fiber_loss_db = float(dist_km) * float(loss_coef_db_per_km)
        connectors_db = 2.0 * float(connector_loss_db)
        span_loss_db = fiber_loss_db + connectors_db + float(edfa_margin_db)

        # Clamp to avoid absurd values if someone passes huge distances or weird coefficients
        gain_target_db = max(float(gain_min_db), min(float(gain_max_db), span_loss_db))

        elements.append({
            "uid": edfa_uid,
            "type": "Edfa",
            "type_variety": edfa_var,
            "operational": {
                "gain_target": float(gain_target_db),
                "tilt_target": 0.0,
            },
        })

        connections.append({"from_node": prev_uid, "to_node": fiber_uid})
        connections.append({"from_node": fiber_uid, "to_node": edfa_uid})
        prev_uid = edfa_uid

    elements.append({
        "uid": dst_uid,
        "type": "Transceiver",
        "type_variety": trx_var,
    })
    connections.append({"from_node": prev_uid, "to_node": dst_uid})

    return {
        "gnpy-network-topology:topology": {
            "elements": elements,
            "connections": connections,
        }
    }


# -------------------------- public API --------------------------

def compute_osnr_db_for_path(
    G: nx.Graph,
    path_nodes: List[str],
    *,
    equipment_json: Optional[str | Path] = None,

    # Fiber/span modeling knobs
    loss_coef_db_per_km: float = DEFAULT_LOSS_COEF_DB_PER_KM,
    connector_loss_db: float = DEFAULT_CONNECTOR_LOSS_DB,
    edfa_margin_db: float = DEFAULT_EDFA_MARGIN_DB,
    gain_min_db: float = DEFAULT_GAIN_MIN_DB,
    gain_max_db: float = DEFAULT_GAIN_MAX_DB,

    # WDM / signal knobs
    f_center_hz: float = 193.1e12,
    spacing_hz: float = 75e9,
    n_ch: int = 3,
    baud_rate_hz: float = 64e9,
    roll_off: float = 0.1,
    tx_power_dbm: float = 0.0,
    tx_osnr_db: float = 100.0,

    # OSNR definition knobs
    normalize_osnr_to_ref_bw: bool = DEFAULT_NORMALIZE_OSNR_TO_REF_BW,
    osnr_ref_bw_hz: float = DEFAULT_OSNR_REF_BW_HZ,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """
    Compute OSNR(dB) along the given path using GNPy.

    Returns:
      (osnr_db, details)

    details include:
      - method
      - center_frequency_thz
      - signal_w / ase_w (raw values from SI arrays)
      - warnings
      - modeling_params (what assumptions were used)
    """
    details: Dict[str, Any] = {
        "method": "gnpy",
        "center_frequency_thz": None,
        "signal_w": None,
        "ase_w": None,
        "warnings": [],
        "modeling_params": {
            "loss_coef_db_per_km": float(loss_coef_db_per_km),
            "connector_loss_db": float(connector_loss_db),
            "edfa_margin_db": float(edfa_margin_db),
            "gain_min_db": float(gain_min_db),
            "gain_max_db": float(gain_max_db),
            "normalize_osnr_to_ref_bw": bool(normalize_osnr_to_ref_bw),
            "osnr_ref_bw_hz": float(osnr_ref_bw_hz),
            "baud_rate_hz": float(baud_rate_hz),
            "n_ch": int(n_ch),
            "spacing_hz": float(spacing_hz),
            "tx_power_dbm": float(tx_power_dbm),
        },
    }

    # Choose equipment library
    if equipment_json is None:
        import gnpy as _gnpy
        ex_dir = Path(_gnpy.__file__).resolve().parent / "example-data"
        equipment_json = ex_dir / "eqpt_config.json"
    eqpt_path = Path(equipment_json)

    # Validate equipment file
    try:
        _ = load_equipment(eqpt_path)
    except Exception:
        details["warnings"].append("load_equipment failed:\n" + traceback.format_exc())
        return None, details

    # Build topology JSON for this path
    try:
        topo = _build_path_network_json(
            eqpt_path,
            path_nodes,
            G,
            loss_coef_db_per_km=float(loss_coef_db_per_km),
            connector_loss_db=float(connector_loss_db),
            edfa_margin_db=float(edfa_margin_db),
            gain_min_db=float(gain_min_db),
            gain_max_db=float(gain_max_db),
        )
    except Exception:
        details["warnings"].append("build_topology failed:\n" + traceback.format_exc())
        return None, details

    # load_network expects a file path
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(topo, f, indent=2)
        topo_path = Path(f.name)

    try:
        equipment = load_equipment(eqpt_path)
        net = load_network(topo_path, equipment)
    except Exception:
        details["warnings"].append("load_network failed:\n" + traceback.format_exc())
        return None, details
    finally:
        try:
            topo_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Patch EDFAs whose out_voa is None (prevents float - NoneType crash)
    try:
        for node in net.nodes():
            if node.__class__.__name__.lower() == "edfa":
                if getattr(node, "out_voa", None) is None:
                    node.out_voa = 0.0
    except Exception:
        details["warnings"].append("EDFA out_voa patch warning:\n" + traceback.format_exc())

    # Find endpoints
    def _node_by_uid(uid: str):
        for n in net.nodes():
            if getattr(n, "uid", None) == uid:
                return n
        return None

    src_uid = f"TRX_{_uid(path_nodes[0])}"
    dst_uid = f"TRX_{_uid(path_nodes[-1])}"
    src = _node_by_uid(src_uid)
    dst = _node_by_uid(dst_uid)
    if src is None or dst is None:
        details["warnings"].append(f"Endpoints not found: {src_uid}->{dst_uid}")
        return None, details

    # Create WDM comb
    si = _make_wdm_comb(
        f_center_hz=f_center_hz,
        spacing_hz=spacing_hz,
        n_ch=n_ch,
        baud_rate_hz=baud_rate_hz,
        roll_off=roll_off,
        tx_power_dbm=tx_power_dbm,
        tx_osnr_db=tx_osnr_db,
    )

    # Propagate through the line system (skip Transceiver nodes)
    try:
        path_elems = nx.shortest_path(net, src, dst)

        for elem in path_elems:
            uid = getattr(elem, "uid", "")
            etype = elem.__class__.__name__

            if str(uid).startswith("TRX_") or etype.lower() == "transceiver":
                continue

            if hasattr(elem, "ref_pch_in_dbm") and getattr(elem, "ref_pch_in_dbm") is None:
                elem.ref_pch_in_dbm = float(tx_power_dbm)

            si = elem(si)

            if si is None:
                raise RuntimeError(f"Element {uid} ({etype}) returned None SpectralInformation")

    except Exception:
        details["warnings"].append("propagate failed:\n" + traceback.format_exc())
        return None, details

    # Extract OSNR
    center_thz, osnr_db, p_sig, p_ase = _extract_osnr_db_from_si(
        si,
        baud_rate_hz=float(baud_rate_hz),
        normalize_to_ref_bw=bool(normalize_osnr_to_ref_bw),
        ref_bw_hz=float(osnr_ref_bw_hz),
    )
    details["center_frequency_thz"] = center_thz
    details["signal_w"] = p_sig
    details["ase_w"] = p_ase

    return osnr_db, details
