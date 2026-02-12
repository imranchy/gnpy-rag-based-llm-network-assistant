"""llm_agent.py

Hybrid deterministic network analytics + strict-JSON LLM fallback.

Deterministic handlers cover:
- topology build from CSV (+ optional visualization)
- shortest path (Dijkstra), fewest hops (BFS)
- longest path policy: longest simple path within hop cutoff
  * If user doesn't specify cutoff, uses max(12, 2 * shortest_hops)
- bounded all-paths listing (within hop cutoff)
- graph stats (degree stats, isolated, average shortest-path length in hops)
- link stats (ML/AL filters, averages, max, top-k)
- equipment deployment + summaries and counts
- link/power budget (deterministic, with breakdown)
- equipment spec queries (per-instance params, comparisons, filters)
- propagation delay & fiber-type comparisons (uses qot_utils.calc_qot_metrics)
- ILA-constrained routing (min ILAs, paths containing edges with ILA threshold)
- HCF upgrade recommendation (heuristic)

The LLM is used only as a strict-JSON fallback for unsupported queries.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

import networkx as nx
try:
    import ollama  # type: ignore
except Exception:  # ollama python package may be missing
    ollama = None
import pandas as pd

# GNPy integration (path-OSNR)
from gnpy_adapter import compute_osnr_db_for_path

from equipment_manager import EquipmentManager
from graph_processor import NetworkGraph
from qot_utils import calc_qot_metrics
from graph_utils import resolve_nodes

# ------------------------------ Model registry ------------------------------
VALID_MODELS = {
    "qwen2.5:14b-instruct",
    "llama3.1:8b",
    "mistral-nemo:12b",
    "gemma2:9b",
}

_ACTIVE_MODEL = "qwen2.5:14b-instruct"

def set_model(name: str) -> None:
    global _ACTIVE_MODEL
    if name not in VALID_MODELS:
        raise ValueError(
            f"Model '{name}' is not installed. Update VALID_MODELS or pull it via ollama."
        )
    _ACTIVE_MODEL = name

def get_model() -> str:
    return _ACTIVE_MODEL

# ------------------------------ Shared state ------------------------------
net = NetworkGraph(os.path.join(BASE_DIR,"distance.csv"), os.path.join(BASE_DIR,"city.csv"))
eqp_mngr = EquipmentManager(net)
_TOPO_READY = True
_EQUIP_READY = False

def _reset_state() -> None:
    global _TOPO_READY, _EQUIP_READY, net, eqp_mngr
    net = NetworkGraph(os.path.join(BASE_DIR,"distance.csv"), os.path.join(BASE_DIR,"city.csv"))
    eqp_mngr = EquipmentManager(net)
    _TOPO_READY = True
    _EQUIP_READY = False

def _ensure_equipment() -> None:
    global _EQUIP_READY
    if not _EQUIP_READY:
        eqp_mngr.deploy_equipment()
        _EQUIP_READY = True

# ------------------------------ Ollama call ------------------------------
_DEF_SEED = 42

def _decode_options() -> dict:
    return {"seed": _DEF_SEED, "top_p": 1.0, "temperature": 0.0, "num_predict": 700}

def call_llm(messages: List[Dict[str, str]]) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    """Call Ollama.

    Uses the `ollama` Python package when available; otherwise falls back to the local HTTP API
    (default Ollama endpoint: http://127.0.0.1:11434).
    """
    opts = _decode_options()

    # Preferred: python package
    if ollama is not None:
        r = ollama.chat(model=_ACTIVE_MODEL, messages=messages, options=opts)
        content = (r["message"]["content"] or "").strip()
        prompt_tokens = r.get("prompt_eval_count")
        completion_tokens = r.get("eval_count")
        total_tokens = None
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        return content, prompt_tokens, completion_tokens, total_tokens

    # Fallback: local HTTP API
    import json as _json
    import urllib.request

    payload = _json.dumps(
        {"model": _ACTIVE_MODEL, "messages": messages, "options": opts, "stream": False}
    ).encode("utf-8")

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = _json.loads(resp.read().decode("utf-8"))

    msg = (data.get("message") or {}).get("content") or ""
    content = str(msg).strip()

    # HTTP API may expose token counts under `prompt_eval_count` / `eval_count` as well
    prompt_tokens = data.get("prompt_eval_count")
    completion_tokens = data.get("eval_count")
    total_tokens = None
    if prompt_tokens is not None and completion_tokens is not None:
        total_tokens = int(prompt_tokens) + int(completion_tokens)

    return content, prompt_tokens, completion_tokens, total_tokens

# ------------------------------ JSON extraction ------------------------------
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

def _extract_first_json(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"```\s*(json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()
    m = _JSON_RE.search(cleaned)
    if not m:
        raise ValueError("No JSON object found in model response")
    return json.loads(m.group(0))

# ------------------------------ Query flags / parsing ------------------------------
# ------------------------------ LLM planning (LLM-first) ------------------------------
# The model decides the intent + parameters, then Python executes deterministically.

_INTENTS = {
    "TOPOLOGY_BUILD",
    "SHORTEST_PATH",
    "FEWEST_HOPS",
    "LONGEST_PATH",
    "ALL_PATHS",
    "GRAPH_STATS",
    "LINK_STATS",
    "EQUIPMENT",
    "PROP_DELAY",
    "FIBER_CHOICE",
    "HCF_UPGRADE",
    "ILA_MIN_ROUTE",
    "ILA_THRESH_PATHS",
    "LINK_BUDGET",
    "ZR_FEASIBILITY"
}

def _llm_disabled() -> bool:
    return str(os.environ.get("OLLAMA_DISABLE", "")).strip().lower() in {"1","true","yes","on"}

def llm_plan(query: str) -> Optional[Dict[str, Any]]:
    """Ask the selected Ollama model for a strict JSON plan."""
    if _llm_disabled():
        return None

    sys = (
        "You are a router for a network analytics app. "
        "Return ONLY one JSON object (no markdown, no backticks). "
        "Choose intent from this list: "
        + ", ".join(sorted(_INTENTS))
        + ". "
        "Extract src/dst nodes for path questions. "
        "Set visualize=true if user asks to plot/draw/visualize; otherwise false. "
        "Set path_only=true only when user asks to plot only the path. "
        "If a question is about ML/AL links, set link_type to 'ML' or 'AL'. If a question asks for link budget or power budget, use intent LINK_BUDGET. "
        "If a threshold is mentioned (e.g., ILAs >= 4, links under 5 km), set threshold/distance_km. "
        "If top-k is requested, set k."
    )
    user = "Question: " + (query or "").strip()

    try:
        raw, *_ = call_llm([{"role":"system","content":sys},{"role":"user","content":user}])
        plan = _extract_first_json(raw)
        if not isinstance(plan, dict):
            return None
        intent = str(plan.get("intent","")).strip().upper()
        if intent not in _INTENTS:
            return None
        for bkey in ("visualize","path_only","want_table"):
            if bkey in plan:
                plan[bkey] = bool(plan[bkey])
        if "link_type" in plan and plan["link_type"] is not None:
            lt = str(plan["link_type"]).upper().strip()
            if lt in {"ML","AL"}:
                plan["link_type"] = lt
        return plan
    except Exception:
        return None


def _query_flags(q: str) -> Dict[str, bool]:
    ql = (q or "").lower()

    no_plot = bool(re.search(r"\b(no plot|no visualization|without visualization)\b", ql))
    viz_any = bool(re.search(r"\b(plot|draw|visuali[sz]e|render)\b", ql)) and not no_plot

    ql_norm = ql.replace("≥", ">=").replace("≤", "<=")

    return {
        "no_plot": no_plot,
        "viz_any": viz_any,
        "path_only": bool(re.search(r"\b(path only|only the path|plot that path only|not the full topology|not the topology)\b", ql_norm)),

        "topology": bool(re.search(
            r"(\b(create|build|draw|visuali[sz]e)\b.*\b(topology|network)\b)|(\bfrom csv\b)|(\bcsv files?\b)",
            ql_norm
        )),

        "path": bool(re.search(r"\b(shortest path|longest path|fewest hops|list all paths|all paths)\b", ql_norm)),

        "graph_stats": bool(re.search(r"(highest degree|lowest degree|average node degree|degree 1|degree\s*(?:>=|>|=|≥)\s*\d+|isolated|top 3|average shortest[- ]path length|diameter)", ql_norm)),

        "link_stats": bool(re.search(r"\b(ml links|al links|average .* link distance|average ml|average al|max(?:imum)? ml|longest links|\d+ longest links|top \d+ longest)\b", ql_norm)),

        # IMPORTANT: action-based equip flag (avoid hijacking TRx_4 / ROADM filter queries)
        "equip": bool(re.search(
            r"\b(deploy|equipment|how many|count|total number|number of|list links|show|specs?|compare|top \d+|noisiest|highest|lowest)\b",
            ql_norm
        )),

        "budget": bool(re.search(r"\b(link budget|power budget|osnr|ase)\b", ql_norm)),

        "delay": bool(re.search(r"\b(propagation delay|delay|latency)\b", ql_norm)),
        "fiber_choice": bool(re.search(r"\b(which fiber|fiber type|min(imum)? delay|hcf|ssmf)\b", ql_norm)),
        "hcf_upgrade": bool(re.search(r"\bhcf\b.*\b(only|\d+)\b.*\blinks\b|\bdeploy\s+hcf\b|\bplace\s+hcf\b", ql_norm)),

        "ila_min": bool(re.search(r"\b(minimum(?:\s+number\s+of)?\s+ilas|minimize\s+ilas|fewest\s+ilas|min\s+ilas)\b", ql_norm)),
        "ila_thresh": bool(re.search(r"\b(?:ilas|ila)\s*(?:>=|≥)\s*\d+\b", ql_norm)),

        "distance_labels": bool(re.search(r"\b(label each link|label each edge|with distances)\b", ql_norm)),
        
        "zr_feas": bool(re.search(r"\b(400\s*zr|400zr|zr\+?)\b", ql_norm)) 
    }



def _clean_endpoint(s: str) -> str:
    s = (s or "").strip().strip('"').strip("'").strip()
    s = s.split(",")[0].strip()
    s = re.split(r"\s*[\(\[]", s, maxsplit=1)[0].strip()
    s = re.split(r"\s+and\s+(?:plot|draw|render|visuali[sz]e|show|return|list|count|compute|calculate)\b", s, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    s = re.split(r"\s+(?:plot|draw|render|visuali[sz]e|show|return|list|count|compute|calculate)\b", s, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    s = re.split(r"\s+by\s+.*$", s, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return s.strip(" .?;,:")

def extract_src_dst(query: str) -> Tuple[Optional[str], Optional[str]]:
    q = (query or "").strip()

    # from X to Y ...
    m = re.search(
        r"\bfrom\s+(.+?)\s+to\s+(.+?)(?=\s+and\s+(?:plot|draw|render|visuali[sz]e|show|return|list|count|compute|calculate)\b|[\?\.]?$|\s*$)",
        q,
        flags=re.IGNORECASE,
    )
    if m:
        a = _clean_endpoint(m.group(1))
        b = _clean_endpoint(m.group(2))
        if re.fullmatch(r"M\d+", a, flags=re.IGNORECASE):
            a = a.upper()
        if re.fullmatch(r"M\d+", b, flags=re.IGNORECASE):
            b = b.upper()
        return a, b

    # between X and Y ... [stop before "and plot/return/..."]
    m = re.search(
        r"\bbetween\s+(.+?)\s+and\s+(.+?)(?=\s+and\s+(?:plot|draw|render|visuali[sz]e|show|return|list|count|compute|calculate)\b|[\?\.]?$|\s*$)",
        q,
        flags=re.IGNORECASE,
    )
    if m:
        a = _clean_endpoint(m.group(1))
        b = _clean_endpoint(m.group(2))
        if re.fullmatch(r"M\d+", a, flags=re.IGNORECASE):
            a = a.upper()
        if re.fullmatch(r"M\d+", b, flags=re.IGNORECASE):
            b = b.upper()
        return a, b

    # fallback: match any node names mentioned in query
    ql = q.lower()
    hits: List[str] = []
    for n in net.G.nodes():
        ns = str(n)
        if ns.lower() in ql:
            hits.append(ns)
    if len(hits) >= 2:
        return hits[0], hits[1]

    return None, None

def _parse_max_hops(query: str) -> Optional[int]:
    ql = (query or "").lower().replace("≥", ">=")
    m = re.search(r"\b(?:within|max(?:imum)?|at most)\s*(\d{1,3})\s*hops\b", ql)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

def _path_edges(path: List[Any]) -> List[List[str]]:
    if not isinstance(path, list) or len(path) < 2:
        return []
    return [[str(path[i]), str(path[i + 1])] for i in range(len(path) - 1)]

def _path_total_distance_km(path: List[str]) -> float:
    total = 0.0
    for u, v in zip(path, path[1:]):
        data = net.G.get_edge_data(u, v) or {}
        w = data.get("weight", 0.0)
        try:
            total += float(w)
        except Exception:
            pass
    return float(total)

def _edges_df() -> pd.DataFrame:
    rows = []
    for u, v, d in net.G.edges(data=True):
        link_id = str(d.get("link_id") or "")
        dist = d.get("weight")
        try:
            dist = float(dist)
        except Exception:
            dist = None
        typ = str(d.get("type") or "").upper()
        inferred = ""
        m = re.match(r"^(ML|AL)", link_id.upper())
        if m:
            inferred = m.group(1)
        if typ not in {"ML", "AL"}:
            typ = inferred or typ
        rows.append({"u": str(u), "v": str(v), "link_id": link_id, "type": typ, "distance_km": dist})
    return pd.DataFrame(rows)

# ------------------------------ Deterministic handlers ------------------------------
def _answer_topology(flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any]:
    out: Dict[str, Any] = {"result": {"value": "TOPOLOGY_READY"}}
    fig = None
    if flags["viz_any"] and not flags["no_plot"]:
        out["plot"] = {
            "title": "Network topology",
            "highlight_edges": "ALL",
            "highlight_nodes": "ALL",
            "only_highlight": False,
            "show_edge_labels": bool(flags.get("distance_labels", False)),
            "label_font_size": 6,
            "edge_label_font_size": 6,
        }
        _, fig = net.render_plot(out["plot"])
    return out, fig

def _answer_paths(query: str, flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any, pd.DataFrame, pd.DataFrame]:
    ql = (query or "").lower().replace("≥", ">=")
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH", "message": "Could not extract SRC/DST from query."}}, None, pd.DataFrame(), pd.DataFrame()

    a, b = resolve_nodes(net.G, src, dst)

    mode: Optional[str] = None
    if re.search(r"\bshortest\b", ql):
        mode = "shortest"
    elif re.search(r"\bfewest\s+hops\b", ql):
        mode = "fewest_hops"
    elif re.search(r"\blongest\b", ql):
        mode = "longest"
    elif re.search(r"\blist\s+all\s+paths\b|\ball\s+paths\b", ql):
        mode = "all"

    if mode is None:
        return {"result": {"error": "NOT_IMPLEMENTED"}}, None, pd.DataFrame(), pd.DataFrame()

    fig = None

    if mode == "shortest":
        try:
            path = nx.dijkstra_path(net.G, source=a, target=b, weight="weight")
        except Exception:
            return {"result": {"error": "NO_PATH", "message": f"No path found between {src} and {dst}."}}, None, pd.DataFrame(), pd.DataFrame()

        total_km = _path_total_distance_km(path)
        out = {"result": {"path": path, "hop_count": len(path) - 1, "total_distance_km": round(total_km, 6)}}

        if flags["viz_any"] and not flags["no_plot"]:
            out["plot"] = {
                "title": f"Shortest Path: {src} → {dst}",
                "highlight_nodes": path,
                "highlight_edges": _path_edges(path),
                "only_highlight": True,
                "path_only": True,
                "highlight_only": True,
                "show_edge_labels": False,
                "label_font_size": 7,
            }
            _, fig = net.render_plot(out["plot"])
        return out, fig, pd.DataFrame([{"Nodes": path, "Hop Count": len(path) - 1, "Total Distance (km)": total_km}]), pd.DataFrame()

    if mode == "fewest_hops":
        try:
            path = nx.shortest_path(net.G, source=a, target=b)
        except Exception:
            return {"result": {"error": "NO_PATH", "message": f"No path found between {src} and {dst}."}}, None, pd.DataFrame(), pd.DataFrame()
        total_km = _path_total_distance_km(path)
        out = {"result": {"path": path, "hop_count": len(path) - 1}}
        if flags["viz_any"] and not flags["no_plot"]:
            out["plot"] = {
                "title": f"Fewest Hops: {src} → {dst}",
                "highlight_nodes": path,
                "highlight_edges": _path_edges(path),
                "only_highlight": True,
                "path_only": True,
                "highlight_only": True,
                "show_edge_labels": False,
                "label_font_size": 7,
            }
            _, fig = net.render_plot(out["plot"])
        return out, fig, pd.DataFrame([{"Nodes": path, "Hop Count": len(path) - 1, "Total Distance (km)": total_km}]), pd.DataFrame()

    # longest / all: bounded simple paths
    user_hops = _parse_max_hops(query)
    try:
        shortest_hops = len(nx.shortest_path(net.G, source=a, target=b)) - 1
    except Exception:
        return {"result": {"error": "NO_PATH", "message": f"No path found between {src} and {dst}."}}, None, pd.DataFrame(), pd.DataFrame()

    max_hops = user_hops if user_hops is not None else max(12, 2 * shortest_hops)

    # enumerate bounded simple paths
    paths = []
    for p in nx.all_simple_paths(net.G, source=a, target=b, cutoff=max_hops):
        paths.append(list(p))

    if not paths:
        return {"result": {"error": "NO_PATH", "message": f"No paths found within {max_hops} hops."}}, None, pd.DataFrame(), pd.DataFrame()

    if mode == "all":
        out = {"result": {"count": len(paths), "max_hops": max_hops, "paths": paths}}
        return out, None, pd.DataFrame(), pd.DataFrame()

    # mode == longest
    best = None
    best_dist = None
    for p in paths:
        d = _path_total_distance_km(p)
        if best_dist is None or d > best_dist:
            best_dist = d
            best = p

    assert best is not None and best_dist is not None
    out = {
        "result": {
            "path": best,
            "hop_count": len(best) - 1,
            "total_distance_km": round(float(best_dist), 6),
            "max_hops": int(max_hops),
            "note": "Longest path computed among simple paths with hop_count <= max_hops.",
        }
    }
    if flags["viz_any"] and not flags["no_plot"]:
        out["plot"] = {
            "title": f"Longest (≤{max_hops} hops): {src} → {dst}",
            "highlight_nodes": best,
            "highlight_edges": _path_edges(best),
            "only_highlight": True,
            "path_only": True,
            "highlight_only": True,
            "show_edge_labels": False,
            "label_font_size": 7,
        }
        _, fig = net.render_plot(out["plot"])
    return out, fig, pd.DataFrame([{"Nodes": best, "Hop Count": len(best) - 1, "Total Distance (km)": best_dist}]), pd.DataFrame()

def _answer_graph_stats(query: str) -> Dict[str, Any]:
    ql = (query or "").lower().replace("≥", ">=")
    deg = dict(net.G.degree())
    if not deg:
        return {"result": {"error": "EMPTY_TOPOLOGY"}}

    if "highest degree" in ql:
        n = max(deg, key=lambda k: deg[k])
        return {"result": {"node_id": str(n), "degree": int(deg[n])}}

    if "lowest degree" in ql:
        n = min(deg, key=lambda k: deg[k])
        return {"result": {"node_id": str(n), "degree": int(deg[n])}}

    if "average node degree" in ql:
        vals = list(deg.values())
        return {"result": {"average_degree": float(sum(vals) / len(vals)), "min_degree": int(min(vals)), "max_degree": int(max(vals))}}

    if "degree 1" in ql:
        return {"result": {"value": int(sum(1 for v in deg.values() if v == 1))}}

    m = re.search(r"degree\s*(?:>=|≥)\s*(\d+)", ql)
    if m:
        k = int(m.group(1))
        return {"result": {"value": int(sum(1 for v in deg.values() if v >= k))}}

    if "isolated" in ql:
        return {"result": {"value": bool(any(v == 0 for v in deg.values()))}}

    if "top 3" in ql:
        top = sorted(deg.items(), key=lambda kv: (-kv[1], str(kv[0])))[:3]
        return {"result": {"top3": [{"node_id": str(n), "degree": int(d)} for n, d in top]}}

    if "average shortest" in ql:
        # hops; use largest CC if disconnected
        if nx.is_connected(net.G):
            asp = nx.average_shortest_path_length(net.G)
            return {"result": {"average_shortest_path_length_hops": float(asp)}}
        comps = sorted(nx.connected_components(net.G), key=len, reverse=True)
        g = net.G.subgraph(comps[0]).copy()
        asp = nx.average_shortest_path_length(g)
        return {"result": {"average_shortest_path_length_hops": float(asp), "note": "Graph disconnected; computed on largest connected component."}}

    return {"result": {"error": "NOT_IMPLEMENTED"}}

def _answer_link_stats(query: str, flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any, pd.DataFrame]:
    ql = (query or "").lower().replace("≥", ">=")
    df = _edges_df()
    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    fig = None

    m = re.search(r"\b(ml|al)\s+links\s+under\s+(\d+(?:\.\d+)?)\s*km\b", ql)
    if m:
        lt = m.group(1).upper()
        th = float(m.group(2))
        sub = df[df["type"].str.upper().eq(lt) & (df["distance_km"] <= th)].copy()
        out = {"result": {"count": int(len(sub))}, "tables": {"links": sub[["u","v","link_id","distance_km","type"]].to_dict(orient="records")}}
        return out, None, sub

    m = re.search(r"\baverage\s+(ml|al)\b.*\bdistance\b", ql)
    if m:
        lt = m.group(1).upper()
        sub = df[df["type"].str.upper().eq(lt)]
        if sub.empty:
            return {"result": {"value": 0, "note": f"No {lt} links found in the CSV topology."}}, None, pd.DataFrame()
        avg_val = sub["distance_km"].mean()
        if pd.isna(avg_val):
            return {"result": {"value": 0, "note": f"No {lt} links found in the CSV topology."}}, None, pd.DataFrame()
        return {"result": {"value": float(avg_val)}}, None, sub

    if re.search(r"\b(max(?:imum)?\s+ml|max\s+ml)\b", ql):
        sub = df[df["type"].str.upper().eq("ML")]
        if sub.empty:
            return {"result": {"value": 0, "note": "No ML links found in the CSV topology."}}, None, pd.DataFrame()
        idx = sub["distance_km"].idxmax()
        row = sub.loc[idx]
        u, v = str(row["u"]), str(row["v"])
        out = {"result": {"u": u, "v": v, "link_id": row.get("link_id"), "distance_km": float(row["distance_km"])}}
        if flags["viz_any"] and not flags["no_plot"]:
            out["plot"] = {"title": "Max ML link", "highlight_edges": [[u, v]], "highlight_nodes": [u, v], "only_highlight": True, "highlight_only": True, "show_edge_labels": True, "label_font_size": 7, "edge_label_font_size": 7}
            _, fig = net.render_plot(out["plot"])
        return out, fig, sub

    m = re.search(r"\b(\d+)\s+longest\s+links\b", ql)
    if m:
        k = int(m.group(1))
        sub = df.dropna(subset=["distance_km"]).sort_values("distance_km", ascending=False).head(k)
        return {"result": {"k": k, "links": sub[["u","v","link_id","distance_km","type"]].to_dict(orient="records")}}, None, sub

    if "5 longest links" in ql or ("longest links" in ql and "5" in ql):
        sub = df.dropna(subset=["distance_km"]).sort_values("distance_km", ascending=False).head(5)
        return {"result": {"k": 5, "links": sub[["u","v","link_id","distance_km","type"]].to_dict(orient="records")}}, None, sub

    return {"result": {"error": "NOT_IMPLEMENTED"}}, None, pd.DataFrame()


def _parse_link_endpoints(query: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse link endpoints for patterns like:
    - 'On link X–Y' / 'link X-Y'
    - 'between X and Y'
    - 'on link X and Y' / 'link X and Y'
    Works with multi-word node names and avoids matching unrelated hyphens (e.g., top-5).
    """
    q = (query or "").strip()

    # Normalize separators
    qn = (
        q.replace("—", "-")
         .replace("–", "-")
         .replace("↔", "-")
         .replace("→", "-")
    )

    # Helper: strip punctuation at ends
    def _strip(s: str) -> str:
        return _clean_endpoint(s).strip(" \t\n\r,;:()[]{}\"'")

    # 1) 'between X and Y' (do this early)
    m = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:[?\.!,;:]|\s*$)", qn, flags=re.IGNORECASE)
    if m:
        return _strip(m.group(1)), _strip(m.group(2))

    # 2) 'on link X and Y' / 'link X and Y'
    m = re.search(r"\b(?:on\s+)?link\s+(.+?)\s+and\s+(.+?)(?:[?\.!,;:]|\s*$)", qn, flags=re.IGNORECASE)
    if m:
        return _strip(m.group(1)), _strip(m.group(2))

    # 3) 'on link X-Y' / 'link X-Y' (allow spaces around endpoints)
    m = re.search(r"\b(?:on\s+)?link\s+(.+?)\s*-\s*(.+?)(?:[?\.!,;:]|\s*$)", qn, flags=re.IGNORECASE)
    if m:
        return _strip(m.group(1)), _strip(m.group(2))

    # 4) Generic 'X-Y' but ONLY if we see "link" near it (prevents matching top-5 etc.)
    if re.search(r"\blink\b", qn, flags=re.IGNORECASE):
        m = re.search(r"\blink\b.*?\b(.+?)\s*-\s*(.+?)(?:[?\.!,;:]|\s*$)", qn, flags=re.IGNORECASE)
        if m:
            return _strip(m.group(1)), _strip(m.group(2))

    return None, None



def _canonicalize_equipment_label(label: str) -> str:
    """Normalize common equipment labels so queries like 'roadm_2' or 'trx_4' still match deployed instances."""
    s = (label or "").strip()
    if not s:
        return s
    m = re.match(r"^([a-zA-Z]+)[\s_\-]*(\d+)$", s)
    if not m:
        return s
    prefix = m.group(1).lower()
    idx = m.group(2)
    if prefix == "roadm":
        return f"ROADM_{idx}"
    if prefix in {"trx", "tr"}:
        return f"TRx_{idx}"
    if prefix == "ila":
        return f"ILA_{idx}"
    if prefix == "preamp":
        return f"PreAmp_{idx}"
    if prefix == "amp":
        return f"Amp_{idx}"
    if prefix == "booster":
        return f"Booster_{idx}"
    return f"{m.group(1)}_{idx}"


def _find_equipment_instance(label: str) -> Dict[str, Any]:
    """Find where an equipment instance is deployed and return its scope + params/meta."""
    _ensure_equipment()
    lab = str(label or "").strip()
    if not lab:
        return {"found": False}

    # Match case-insensitively and with normalized prefixes (roadm_2 -> ROADM_2, trx_4 -> TRx_4, etc.)
    lab_canon = _canonicalize_equipment_label(lab)
    wanted = {lab, lab_canon}
    wanted_l = {w.lower() for w in wanted if w}

    for n, d in net.G.nodes(data=True):
        eqs = d.get("equipment_list") or []
        if isinstance(eqs, str):
            eqs = [x.strip() for x in eqs.split("|") if x.strip()]
        eq_map = {str(x).lower(): str(x) for x in eqs}
        hit = None
        for w in wanted_l:
            if w in eq_map:
                hit = eq_map[w]
                break
        if hit is not None:
            params = eqp_mngr.get_node_equipment_params(n, hit)
            meta = (d.get("equipment_meta_by_id") or {}).get(hit) if isinstance(d.get("equipment_meta_by_id"), dict) else None
            overrides = (d.get("equipment_params_by_id") or {}).get(hit) if isinstance(d.get("equipment_params_by_id"), dict) else None
            return {"found": True, "scope": "node", "node": str(n), "params": params, "meta": meta, "overrides": overrides, "label": hit}

    for u, v, d in net.G.edges(data=True):
        eqs = d.get("equipment_list") or []
        if isinstance(eqs, str):
            eqs = [x.strip() for x in eqs.split("|") if x.strip()]
        eq_map = {str(x).lower(): str(x) for x in eqs}
        hit = None
        for w in wanted_l:
            if w in eq_map:
                hit = eq_map[w]
                break
        if hit is not None:
            params = eqp_mngr.get_link_equipment_params(u, v, hit)
            meta = (d.get("equipment_meta_by_id") or {}).get(hit) if isinstance(d.get("equipment_meta_by_id"), dict) else None
            overrides = (d.get("equipment_params_by_id") or {}).get(hit) if isinstance(d.get("equipment_params_by_id"), dict) else None
            return {"found": True, "scope": "link", "u": str(u), "v": str(v), "params": params, "meta": meta, "overrides": overrides, "label": hit}

    return {"found": False}

def _answer_link_budget(query: str, flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any, pd.DataFrame, pd.DataFrame]:
    """Compute deterministic link/power budget from SRC to DST with breakdown."""
    _ensure_equipment()
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH", "message": "Could not extract SRC/DST from query."}}, None, pd.DataFrame(), pd.DataFrame()

    a, b = resolve_nodes(net.G, src, dst)
    if a is None or b is None:
        return {"result": {"error": "NO_PATH", "message": "Could not resolve SRC/DST nodes in topology."}}, None, pd.DataFrame(), pd.DataFrame()

    ql2 = (query or '').lower().replace('≥','>=').replace('≤','<=')
    include_ase = bool(re.search(r"\b(osnr|ase)\b", ql2))
    try:
        budget = eqp_mngr.compute_link_budget(a, b, include_ase=include_ase)
    except TypeError:
        # Backward compatible with older EquipmentManager
        budget = eqp_mngr.compute_link_budget(a, b)

    breakdown = budget.get("breakdown") or []

    path_nodes = budget.get("path") or []

    # --- If the question asks about OSNR/ASE, prefer GNPy OSNR (more realistic) ---
    osnr_db_gnpy = None
    gnpy_details = {}
    if include_ase and path_nodes:
        try:
            from gnpy_adapter import compute_osnr_db_for_path
            osnr_db_gnpy, gnpy_details = compute_osnr_db_for_path(net.G, path_nodes)
        except Exception as e:
            # keep deterministic breakdown, but surface why GNPy failed
            gnpy_details = {"warning": f"GNPy OSNR failed: {e}"}
    link_df = pd.DataFrame(breakdown)
    for col in ["scope","element","gain_dB","loss_dB"]:
        if col not in link_df.columns:
            link_df[col] = None
    cols = ["scope","element","gain_dB","loss_dB"]
    for extra in ["signal_dBm","ase_added_dBm","ase_total_dBm","osnr_dB"]:
        if extra in link_df.columns:
            cols.append(extra)
    link_df = link_df[cols]

    out = {
        "result": {
            "path": budget.get("path") or [],
            "total_gain_dB": float(budget.get("total_gain_dB", 0.0) or 0.0),
            "total_loss_dB": float(budget.get("total_loss_dB", 0.0) or 0.0),
            "net_budget_dB": float(budget.get("net_budget_dB", 0.0) or 0.0),
            "osnr_dB": osnr_db_gnpy if osnr_db_gnpy is not None else budget.get("osnr_dB"),
            "osnr_dB_gnpy": osnr_db_gnpy,
            "gnpy": gnpy_details,
            "signal_power_dBm": budget.get("signal_power_dBm"),
            "ase_noise_power_dBm": budget.get("ase_noise_power_dBm"),
        },
        "tables": {"breakdown": breakdown},
    }

    fig = None
    if flags.get("viz_any") and not flags.get("no_plot") and out["result"]["path"]:
        path = out["result"]["path"]
        out["plot"] = {
            "title": f"Link budget path: {src} → {dst}",
            "highlight_nodes": path,
            "highlight_edges": _path_edges(path),
            "only_highlight": True,
            "path_only": True,
            "highlight_only": True,
            "show_edge_labels": False,
            "label_font_size": 7,
        }
        _, fig = net.render_plot(out["plot"])

    node_df = pd.DataFrame([{
        "Source": str(src),
        "Destination": str(dst),
        "Total Gain (dB)": out["result"]["total_gain_dB"],
        "Total Loss (dB)": out["result"]["total_loss_dB"],
        "Net Budget (dB)": out["result"]["net_budget_dB"],
        "Hop Count": max(0, len(out["result"]["path"]) - 1),
    }])

    return out, fig, node_df, link_df


def _answer_equipment(query: str) -> Tuple[Dict[str, Any], Any, pd.DataFrame, pd.DataFrame]:
    _ensure_equipment()
    ql = (query or "").lower()
    ql = ql.replace("≥", ">=").replace("≤", "<=")

    # ---------------- Summary ----------------
    # summary table (only when explicitly asked)
    if re.search(r"\b(show\s+)?summary\b", ql):
        summary = eqp_mngr.summarize_equipment(visualize=False)
        return (
            {"result": {"value": "EQUIPMENT_READY"}},
            None,
            summary.get("node_df", pd.DataFrame()),
            summary.get("link_df", pd.DataFrame()),
        )

    # ---------------- Counts (explicit intent only) ----------------
    count_intent = r"(?:how\s+many|count|number\s+of|total)"

    # ROADMs count (avoid collisions with "Which ROADMs have insertion loss > ...")
    if re.search(rf"\b{count_intent}\b.*\broadms?\b|\broadms?\b.*\b{count_intent}\b", ql):
        n = sum(
            1
            for _, d in net.G.nodes(data=True)
            for e in (d.get("equipment_list") or [])
            if str(e).startswith("ROADM_")
        )
        return {"result": {"value": int(n)}}, None, pd.DataFrame(), pd.DataFrame()

    # TRx count (avoid triggering on TRx_4 vendor/spec questions)
    if re.search(r"\b(vendor\s+model|specs?|parameters?)\b", ql) is None and re.search(
        rf"\b{count_intent}\b.*\btrxs?\b|\btrxs?\b.*\b{count_intent}\b", ql
    ):
        n = sum(
            1
            for _, d in net.G.nodes(data=True)
            for e in (d.get("equipment_list") or [])
            if str(e).startswith("TRx_")
        )
        return {"result": {"value": int(n)}}, None, pd.DataFrame(), pd.DataFrame()

    # Total ILAs (across all links)
    if re.search(rf"\b{count_intent}\b.*\bilas?\b", ql):
        total = int(sum(int(d.get("ila_count", 0) or 0) for _, _, d in net.G.edges(data=True)))
        return {"result": {"value": total}}, None, pd.DataFrame(), pd.DataFrame()

    # ---------------- Link listing helpers ----------------
    def _links_with(prefix: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for u, v, d in net.G.edges(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            if any(str(e).startswith(prefix) for e in eqs):
                rows.append({"u": str(u), "v": str(v), "equipment": " | ".join(map(str, eqs))})
        return rows

    # Links that include an ILA
    if re.search(r"\b(?:list|show)\b.*\blinks?\b.*\b(?:have|has|with|include|including|containing)\b.*\bila\b", ql):
        rows = _links_with("ILA_")
        return {"result": {"count": len(rows)}, "tables": {"links": rows}}, None, pd.DataFrame(), pd.DataFrame()

    # Links that include a PreAmp (fix precedence bug + accept pre amp / preamp)
    if re.search(
        r"\b(?:list|show)\b.*\blinks?\b.*\b(?:have|has|with|include|including|containing)\b.*\b(pre\s*amp|preamp)\b",
        ql,
    ):
        rows = _links_with("PreAmp_")
        return {"result": {"count": len(rows)}, "tables": {"links": rows}}, None, pd.DataFrame(), pd.DataFrame()

    # Links that include an Amp (accept amp / amplifier; exclude preamp so we don't double-hit)
    if (
        re.search(
            r"\b(?:list|show)\b.*\blinks?\b.*\b(?:have|has|with|include|including|containing)\b.*\b(amp|amplifier)\b",
            ql,
        )
        and "preamp" not in ql
        and "pre amp" not in ql
    ):
        rows = _links_with("Amp_")
        return {"result": {"count": len(rows)}, "tables": {"links": rows}}, None, pd.DataFrame(), pd.DataFrame()

    # ---------------- Per-instance spec queries ----------------
    # Accept:
    # - "Show specs for ILA_7 ..."
    # - "ILA_7 specs"
    # - "What are the parameters of ROADM_3"
    m = re.search(
        r"\b(specs?|parameters?)\b.*\b([A-Za-z]+_\d+)\b|\b([A-Za-z]+_\d+)\b.*\b(specs?|parameters?)\b",
        ql,
    )
    if m:
        label = (m.group(2) or m.group(3) or "").strip()
        info = _find_equipment_instance(label)
        if not info.get("found"):
            return (
                {"result": {"error": "NOT_FOUND", "message": f"Equipment '{label}' not found."}},
                None,
                pd.DataFrame(),
                pd.DataFrame(),
            )
        params = info.get("params") or {}
        out = {
            "result": {
                "label": label,
                "scope": info.get("scope"),
                "where": {"node": info.get("node"), "u": info.get("u"), "v": info.get("v")},
                "params": params,
                "meta": info.get("meta"),
            }
        }
        node_df = pd.DataFrame([{"Label": label, **{k: params.get(k) for k in sorted(params.keys())}}])
        return out, None, node_df, pd.DataFrame()

    # Compare two instances: "Compare PreAmp_2 vs PreAmp_5 specs"
    m = re.search(r"\bcompare\b.*\b([A-Za-z]+_\d+)\b\s*(?:vs|versus)\s*\b([A-Za-z]+_\d+)\b", ql)
    if m:
        a_lab, b_lab = m.group(1), m.group(2)
        a_info = _find_equipment_instance(a_lab)
        b_info = _find_equipment_instance(b_lab)
        if not a_info.get("found") or not b_info.get("found"):
            return (
                {"result": {"error": "NOT_FOUND", "message": "One or both equipment instances were not found."}},
                None,
                pd.DataFrame(),
                pd.DataFrame(),
            )
        rows = []
        for lab, info in [(a_lab, a_info), (b_lab, b_info)]:
            params = info.get("params") or {}
            where = info.get("node") or (f"{info.get('u')}–{info.get('v')}" if info.get("u") else None)
            rows.append({"Label": lab, "Scope": info.get("scope"), "Where": where, **params})
        df = pd.DataFrame(rows)
        return {"result": {"a": a_lab, "b": b_lab}}, None, df, pd.DataFrame()

    # Which ILAs have gain above X dB?
    m = re.search(r"\bwhich\s+ilas\b.*\bgain\b.*\b(?:above|>)\s*(\d+(?:\.\d+)?)\s*d?b\b", ql)
    if m:
        thr = float(m.group(1))
        rows = []
        for u, v, d in net.G.edges(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            for lab in eqs:
                if str(lab).startswith("ILA_"):
                    p = eqp_mngr.get_link_equipment_params(u, v, lab)
                    g = float(p.get("gain_dB", 0.0) or 0.0)
                    if g > thr:
                        rows.append(
                            {
                                "ILA": str(lab),
                                "u": str(u),
                                "v": str(v),
                                "gain_dB": g,
                                "noise_figure_dB": p.get("noise_figure_dB"),
                            }
                        )
        df = (
            pd.DataFrame(rows).sort_values(by="gain_dB", ascending=False)
            if rows
            else pd.DataFrame(columns=["ILA", "u", "v", "gain_dB", "noise_figure_dB"])
        )
        return {"result": {"threshold_dB": thr, "count": int(len(df))}}, None, df, pd.DataFrame()

    # Top-k noisiest amplifiers (highest noise figure) and where deployed
    m = re.search(r"\btop\s*(\d+)\b.*\bnoisiest\b.*\b(amplifiers?|amps?)\b", ql)
    if m:
        k = int(m.group(1))
        rows = []
        amp_prefixes = ("ILA_", "Amp_", "PreAmp_", "Booster_")
        for u, v, d in net.G.edges(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            for lab in eqs:
                if any(str(lab).startswith(px) for px in amp_prefixes):
                    p = eqp_mngr.get_link_equipment_params(u, v, lab)
                    nf = float(p.get("noise_figure_dB", 0.0) or 0.0)
                    rows.append(
                        {
                            "Label": str(lab),
                            "u": str(u),
                            "v": str(v),
                            "noise_figure_dB": nf,
                            "gain_dB": p.get("gain_dB"),
                        }
                    )
        df = (
            pd.DataFrame(rows).sort_values(by="noise_figure_dB", ascending=False).head(k)
            if rows
            else pd.DataFrame(columns=["Label", "u", "v", "noise_figure_dB", "gain_dB"])
        )
        return {"result": {"k": k, "count": int(len(df))}}, None, df, pd.DataFrame()

    # On link X–Y, show each/every amplifier and its individual gain/NF (not the total)
    if re.search(r"\bon\s+link\b", ql) and re.search(
        r"\b(every|each)\s+amplifier\b|\bindividual\b.*\bgain\b|\bindividual\b.*\bnf\b|\bgain\b.*\bnoise\s*figure\b",
        ql,
    ):
        su, sv = _parse_link_endpoints(query)
        if su and sv:
            u, v = resolve_nodes(net.G, su, sv)
            if u is None or v is None or not net.G.has_edge(u, v):
                return {"result": {"error": "NOT_FOUND", "message": "Link not found."}}, None, pd.DataFrame(), pd.DataFrame()
            d = net.G.get_edge_data(u, v) or {}
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            amp_prefixes = ("ILA_", "Amp_", "PreAmp_", "Booster_")
            rows = []
            for lab in eqs:
                if any(str(lab).startswith(px) for px in amp_prefixes):
                    p = eqp_mngr.get_link_equipment_params(u, v, lab)
                    rows.append({"Label": str(lab), "gain_dB": p.get("gain_dB"), "noise_figure_dB": p.get("noise_figure_dB")})
            df = pd.DataFrame(rows)
            return {"result": {"link": f"{u}–{v}", "count": int(len(df))}}, None, df, pd.DataFrame()

    # Total gain and total NF on link X–Y, and contribution by device
    if re.search(r"\btotal\s+gain\b", ql) and re.search(r"\btotal\s+(noise\s+figure|nf)\b", ql):
        su, sv = _parse_link_endpoints(query)
        if su and sv:
            u, v = resolve_nodes(net.G, su, sv)
            if u is None or v is None or not net.G.has_edge(u, v):
                return {"result": {"error": "NOT_FOUND", "message": "Link not found."}}, None, pd.DataFrame(), pd.DataFrame()
            d = net.G.get_edge_data(u, v) or {}
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            rows = []
            total_g = 0.0
            total_nf = 0.0
            for lab in eqs:
                p = eqp_mngr.get_link_equipment_params(u, v, lab)
                g = float(p.get("gain_dB", 0.0) or 0.0)
                nf = float(p.get("noise_figure_dB", 0.0) or 0.0)
                total_g += g
                total_nf += nf
                rows.append({"Label": str(lab), "gain_dB": g, "noise_figure_dB": nf})
            df = pd.DataFrame(rows)
            out = {"result": {"link": f"{u}–{v}", "total_gain_dB": total_g, "total_noise_figure_dB": total_nf}}
            return out, None, df, pd.DataFrame()

    # Which ROADMs have insertion loss > X dB?
    m = re.search(r"\bwhich\s+roadms\b.*\b(insertion\s+loss|loss)\b.*\b(?:>|above)\s*(\d+(?:\.\d+)?)\s*d?b\b", ql)
    if m:
        thr = float(m.group(2))
        rows = []
        for n, d in net.G.nodes(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            for lab in eqs:
                if str(lab).startswith("ROADM_"):
                    p = eqp_mngr.get_node_equipment_params(n, lab)
                    il = float(p.get("roadm_insertion_loss_dB", 0.0) or 0.0)
                    if il > thr:
                        rows.append(
                            {
                                "ROADM": str(lab),
                                "node": str(n),
                                "insertion_loss_dB": il,
                                "noise_figure_dB": p.get("noise_figure_dB"),
                            }
                        )
        df = (
            pd.DataFrame(rows).sort_values(by="insertion_loss_dB", ascending=False)
            if rows
            else pd.DataFrame(columns=["ROADM", "node", "insertion_loss_dB", "noise_figure_dB"])
        )
        return {"result": {"threshold_dB": thr, "count": int(len(df))}}, None, df, pd.DataFrame()

    # Instances still using default vendor specs (no overrides)
    if re.search(r"\b(default\s+vendor\s+specs|no\s+overrides)\b", ql):
        rows = []
        for n, d in net.G.nodes(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            overrides_map = d.get("equipment_params_by_id") or {}
            for lab in eqs:
                if not (isinstance(overrides_map, dict) and lab in overrides_map):
                    rows.append({"Label": str(lab), "Scope": "node", "Where": str(n)})
        for u, v, d in net.G.edges(data=True):
            eqs = d.get("equipment_list") or []
            if isinstance(eqs, str):
                eqs = [x.strip() for x in eqs.split("|") if x.strip()]
            overrides_map = d.get("equipment_params_by_id") or {}
            for lab in eqs:
                if not (isinstance(overrides_map, dict) and lab in overrides_map):
                    rows.append({"Label": str(lab), "Scope": "link", "Where": f"{u}–{v}"})
        df = pd.DataFrame(rows)
        return {"result": {"count": int(len(df))}}, None, df, pd.DataFrame()

    # Vendor model assigned to TRx_X (if meta exists)
    # Accept: "For TRx_4, what vendor model..." or "vendor model trx_4"
    m = re.search(r"\bvendor\s+model\b.*\b(trx_\d+)\b|\b(trx_\d+)\b.*\bvendor\s+model\b", ql)
    if m:
        label = (m.group(1) or m.group(2) or "").strip()
        info = _find_equipment_instance(label)
        if not info.get("found"):
            return (
                {"result": {"error": "NOT_FOUND", "message": f"Equipment '{label}' not found."}},
                None,
                pd.DataFrame(),
                pd.DataFrame(),
            )
        meta = info.get("meta") or {}
        out = {"result": {"label": label, "meta": meta, "params": info.get("params")}}
        df = pd.DataFrame(
            [
                {
                    "Label": label,
                    **(meta if isinstance(meta, dict) else {}),
                    **(info.get("params") or {}),
                }
            ]
        )
        return out, None, df, pd.DataFrame()

    return {"result": {"value": "EQUIPMENT_READY"}}, None, pd.DataFrame(), pd.DataFrame()


# ------------------------------ RAG helpers (lazy load) ------------------------------

_RAG_CACHE: Dict[str, Any] = {"loaded": False}

def _rag_load() -> None:
    """Lazy-load FAISS + metadata + embedding model if rag_index exists."""
    if _RAG_CACHE.get("loaded"):
        return

    rag_dir = os.path.join(BASE_DIR, "rag_index")
    faiss_path = os.path.join(rag_dir, "index.faiss")
    meta_path = os.path.join(rag_dir, "chunks_meta.jsonl")

    _RAG_CACHE["available"] = bool(os.path.exists(faiss_path) and os.path.exists(meta_path))
    _RAG_CACHE["faiss_path"] = faiss_path
    _RAG_CACHE["meta_path"] = meta_path
    _RAG_CACHE["rag_dir"] = rag_dir

    if not _RAG_CACHE["available"]:
        _RAG_CACHE["loaded"] = True
        return

    try:
        import faiss  # type: ignore
        import numpy as np  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        # load FAISS
        index = faiss.read_index(faiss_path)

        # load metadata
        meta = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                meta.append(json.loads(line))

        # load embedding model (same one you used in rag_build_index.py)
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        _RAG_CACHE.update({
            "faiss": faiss,
            "np": np,
            "index": index,
            "meta": meta,
            "model": model,
        })
    except Exception as e:
        _RAG_CACHE["available"] = False
        _RAG_CACHE["error"] = str(e)

    _RAG_CACHE["loaded"] = True


def _rag_search(question: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Return top-k RAG matches:
      [{score, source_file, page, text}, ...]
    """
    _rag_load()
    if not _RAG_CACHE.get("available"):
        return []

    faiss = _RAG_CACHE["faiss"]
    np = _RAG_CACHE["np"]
    index = _RAG_CACHE["index"]
    meta = _RAG_CACHE["meta"]
    model = _RAG_CACHE["model"]

    q_emb = model.encode([question])
    q_emb = np.asarray(q_emb, dtype=np.float32)
    faiss.normalize_L2(q_emb)

    scores, idxs = index.search(q_emb, k)

    out: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], idxs[0]):
        if int(idx) < 0 or int(idx) >= len(meta):
            continue
        row = meta[int(idx)]
        out.append({
            "score": float(score),
            "source_file": row.get("source_file"),
            "page": row.get("page"),
            "text": row.get("text", ""),
        })
    return out


def _extract_osnr_requirement_from_rag(matches: List[Dict[str, Any]]) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """
    Heuristic: look for OSNR-ish dB values in retrieved snippets.
    We keep only plausible OSNR requirement values and pick a conservative number.

    Returns: (required_osnr_db or None, evidence list)
    """
    vals: List[float] = []
    evidence: List[Dict[str, Any]] = []

    # Look for patterns like "OSNR ... 18 dB" or "required OSNR 21.5 dB"
    rx_db = re.compile(r"(?i)\b(\d{1,2}(?:\.\d+)?)\s*dB\b")
    rx_osnr = re.compile(r"(?i)\bosnr\b")

    for m in matches:
        txt = m.get("text", "") or ""
        if not txt:
            continue
        if not rx_osnr.search(txt):
            continue

        # collect all dB numbers in snippets mentioning OSNR
        for g in rx_db.findall(txt):
            try:
                v = float(g)
            except Exception:
                continue
            # plausible OSNR requirement range
            if 5.0 <= v <= 40.0:
                vals.append(v)

        # store trimmed evidence (don’t dump huge text)
        evidence.append({
            "score": m.get("score"),
            "source_file": m.get("source_file"),
            "page": m.get("page"),
            "snippet": (txt[:450].replace("\n", " ") + ("..." if len(txt) > 450 else "")),
        })

    if not vals:
        return None, evidence

    # Conservative choice: take the MAX seen requirement-like number
    req = max(vals)
    return req, evidence


def _parse_margin_db(q: str, default_margin_db: float = 3.0) -> float:
    """
    Extract margin from query like:
      "with 3 dB margin", "margin 2db", "keep 1.5 dB headroom"
    """
    ql = (q or "").lower()
    m = re.search(r"(?i)\b(?:margin|headroom)\s*(?:of)?\s*(\d+(?:\.\d+)?)\s*d?b\b", ql)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass
    return float(default_margin_db)


# ------------------------------ 400ZR feasibility handler ------------------------------

def _answer_400zr_feasibility(query: str, flags: Dict[str, Any]) -> Tuple[Dict[str, Any], Any, pd.DataFrame, pd.DataFrame]:
    """
    Deterministic 400ZR feasibility:
    1) Resolve endpoints
    2) Compute shortest path and OSNR via GNPy adapter
    3) Use RAG to estimate required OSNR (if available)
    4) Decide feasible based on margin rule
    """
    global _TOPO_READY
    if not _TOPO_READY:
        _reset_state()

    # 1) endpoints
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return (
            {"result": {"error": "MISSING_ENDPOINTS", "message": "Please specify src and dst cities."}},
            None,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    # 2) resolve node names against graph (YOUR resolve_nodes returns only 2 values)
    src_r, dst_r = resolve_nodes(net.G, src, dst)
    notes = []
    if not src_r or not dst_r:
        return (
            {"result": {"error": "UNKNOWN_NODES", "message": f"Could not resolve nodes: {src}, {dst}"}},
            None,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    # 3) compute shortest path
    try:
        path_nodes = nx.dijkstra_path(net.G, src_r, dst_r, weight="weight")
    except Exception as e:
        return (
            {"result": {"error": "NO_PATH", "message": str(e)}},
            None,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    # 4) OSNR via GNPy
    osnr_db, details = compute_osnr_db_for_path(net.G, path_nodes)

    if osnr_db is None:
        return (
            {
                "result": {
                    "error": "OSNR_FAILED",
                    "message": "Could not compute OSNR with GNPy.",
                    "details": details,
                    "path": path_nodes,
                }
            },
            None,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    # 5) user margin (default 3 dB)
    margin_db = _parse_margin_db(query, default_margin_db=3.0)

    # 6) RAG: try to find required OSNR for 400ZR
    rag_matches = _rag_search("400ZR required OSNR dB", k=5)
    req_osnr_db, evidence = _extract_osnr_requirement_from_rag(rag_matches)

    assumed_req_osnr_db = 20.0  # fallback if RAG doesn't find anything
    used_req_osnr_db = req_osnr_db if req_osnr_db is not None else assumed_req_osnr_db
    req_source = "rag" if req_osnr_db is not None else "assumption_default"

    # 7) feasibility rule: osnr >= required + margin
    osnr_margin_db = float(osnr_db) - float(used_req_osnr_db) - float(margin_db)
    feasible = osnr_margin_db >= 0.0

    # 8) DataFrames for UI
    node_df = pd.DataFrame({"node": path_nodes})

    # _path_edges exists in your handlers.py; use it if present, otherwise build links inline
    try:
        link_df = pd.DataFrame(_path_edges(net.G, path_nodes))
    except Exception:
        rows = []
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            d = net.G.get_edge_data(a, b) or {}
            rows.append({"src": a, "dst": b, "distance_km": d.get("distance_km"), "weight": d.get("weight")})
        link_df = pd.DataFrame(rows)

    result = {
        "intent": "ZR_FEASIBILITY",
        "result": {
            "src": src_r,
            "dst": dst_r,
            "path": path_nodes,
            "osnr_db": float(osnr_db),
            "required_osnr_db": float(used_req_osnr_db),
            "required_osnr_source": req_source,
            "design_margin_db": float(margin_db),
            "osnr_margin_db": float(osnr_margin_db),
            "feasible": bool(feasible),
            "notes": notes,
            "gnpy_details": details,
            "rag_evidence": (evidence[:5] if isinstance(evidence, list) else []),
        },
    }

    fig = None
    return result, fig, node_df, link_df




def _answer_propagation_delay(query: str, flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any]:
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH", "message": "Could not extract SRC/DST from query."}}, None
    a, b = resolve_nodes(net.G, src, dst)
    try:
        path = nx.dijkstra_path(net.G, source=a, target=b, weight="weight")
    except Exception:
        return {"result": {"error": "NO_PATH"}}, None
    total_km = _path_total_distance_km(path)
    metrics = calc_qot_metrics(total_km, fiber_type="SSMF", optical_params=None)
    delay_ms = float(metrics.get("Total Propagation Delay (ms)", 0.0) or 0.0)
    # Fallback: if qot_utils returns 0/null, approximate using v≈2e8 m/s (~5 µs/km => 0.005 ms/km)
    if (delay_ms is None or delay_ms == 0.0) and total_km and total_km > 0:
        delay_ms = float(total_km) * 0.005
    out = {"result": {"path": path, "hop_count": len(path)-1, "total_distance_km": round(total_km,6), "propagation_delay_ms": round(delay_ms,6)}}
    fig = None
    if flags["viz_any"] and not flags["no_plot"]:
        out["plot"] = {"title": f"Propagation delay path: {src} → {dst}", "highlight_nodes": path, "highlight_edges": _path_edges(path), "only_highlight": True, "path_only": True, "highlight_only": True, "show_edge_labels": False, "label_font_size": 7}
        _, fig = net.render_plot(out["plot"])
    return out, fig

def _answer_fiber_min_delay(query: str) -> Dict[str, Any]:
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH", "message": "Could not extract SRC/DST from query."}}
    a, b = resolve_nodes(net.G, src, dst)
    try:
        path = nx.dijkstra_path(net.G, source=a, target=b, weight="weight")
    except Exception:
        return {"result": {"error": "NO_PATH"}}
    total_km = _path_total_distance_km(path)
    candidates = ["SSMF", "HCF"]
    rows = []
    best_ft = None
    best_delay = None
    for ft in candidates:
        m = calc_qot_metrics(total_km, fiber_type=ft, optical_params=None)
        d = float(m.get("Total Propagation Delay (ms)", 0.0) or 0.0)
        if (d is None or d == 0.0) and total_km and total_km > 0:
            # same baseline approximation; HCF assumed slightly faster (2% here) if qot_utils missing
            baseline = float(total_km) * 0.005
            d = baseline * (0.98 if ft == "HCF" else 1.0)
        rows.append({"fiber_type": ft, "propagation_delay_ms": round(d,6)})
        if best_delay is None or d < best_delay:
            best_delay = d
            best_ft = ft
    return {"result": {"src": src, "dst": dst, "total_distance_km": round(total_km,6), "best_fiber_type": best_ft, "best_propagation_delay_ms": round(float(best_delay or 0.0),6)}, "tables": {"fiber_delay_comparison": rows}}

def _answer_hcf_upgrade(query: str) -> Dict[str, Any]:
    ql = (query or "").lower()
    m = re.search(r"\bonly\s+(\d+)\s+links\b", ql)
    k = int(m.group(1)) if m else 2
    df = _edges_df().dropna(subset=["distance_km"]).sort_values("distance_km", ascending=False).head(k)
    links = df[["u","v","link_id","distance_km","type"]].to_dict(orient="records")
    return {"result": {"k": k, "recommended_links": links, "note": "Heuristic: upgrade the longest-distance links to HCF for maximum delay reduction (uniform traffic assumption)."}}

def _answer_min_ila_route(query: str, flags: Dict[str, bool]) -> Tuple[Dict[str, Any], Any]:
    _ensure_equipment()
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH"}}, None
    a, b = resolve_nodes(net.G, src, dst)

    # Dijkstra with ila_count weights
    def w(u, v, d):
        try:
            return float(d.get("ila_count", 0) or 0)
        except Exception:
            return 0.0
    try:
        path = nx.dijkstra_path(net.G, source=a, target=b, weight=w)
    except Exception:
        return {"result": {"error": "NO_PATH"}}, None

    total_ilas = 0
    for u, v in zip(path, path[1:]):
        total_ilas += int((net.G.get_edge_data(u, v) or {}).get("ila_count", 0) or 0)

    out = {"result": {"path": path, "total_ilas": int(total_ilas), "hop_count": len(path)-1, "total_distance_km": round(_path_total_distance_km(path),6)}}
    fig = None
    if flags["viz_any"] and not flags["no_plot"]:
        out["plot"] = {"title": f"Min-ILA path: {src} → {dst}", "highlight_nodes": path, "highlight_edges": _path_edges(path), "only_highlight": True, "path_only": True, "highlight_only": True, "show_edge_labels": False, "label_font_size": 7}
        _, fig = net.render_plot(out["plot"])
    return out, fig

def _answer_paths_with_ila_threshold(query: str) -> Dict[str, Any]:
    _ensure_equipment()
    src, dst = extract_src_dst(query)
    if not src or not dst:
        return {"result": {"error": "NO_PATH"}}
    a, b = resolve_nodes(net.G, src, dst)
    ql = (query or "").lower().replace("≥", ">=")
    m = re.search(r"\b(?:ilas|ila)\s*(?:>=|≥)\s*(\d+)\b", ql)
    th = int(m.group(1)) if m else 4

    max_hops = _parse_max_hops(query) or 12
    paths = []
    for p in nx.all_simple_paths(net.G, source=a, target=b, cutoff=max_hops):
        p = list(p)
        # path qualifies if any edge has ila_count >= th
        qualifies = False
        for u, v in zip(p, p[1:]):
            ila = int((net.G.get_edge_data(u, v) or {}).get("ila_count", 0) or 0)
            if ila >= th:
                qualifies = True
                break
        if qualifies:
            paths.append(p)

    return {"result": {"src": src, "dst": dst, "threshold": th, "max_hops": max_hops, "count": len(paths), "paths": paths}}

# ------------------------------ LLM fallback prompt ------------------------------
_SYSTEM_PROMPT = """You are an assistant for optical network analytics.

OUTPUT FORMAT (HARD RULE):
- Return exactly ONE valid JSON object.
- No markdown, no code fences, no extra text.
- Allowed top-level keys ONLY: result, tables, plot.
- 'plot' MUST be top-level (never nested inside result).

FAIL-INSTEAD-OF-GUESS (HARD RULE):
- If you cannot answer exactly from the provided payload, return:
  { "result": { "error": "NOT_IMPLEMENTED" } }
"""

def _llm_fallback(query: str) -> Tuple[Dict[str, Any], str, Optional[int], Optional[int], Optional[int]]:
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": query}]
    raw, pt, ct, tt = call_llm(messages)
    try:
        js = _extract_first_json(raw)
    except Exception:
        js = {"result": {"error": "NOT_IMPLEMENTED"}}
    return js, raw, pt, ct, tt

