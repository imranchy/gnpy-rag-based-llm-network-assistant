"""llm_agent.py (refactored entrypoint)

This file is intentionally small.
All deterministic handlers and parsing live in `agent/handlers.py`.

Public API used by Streamlit (`app.py`):
- set_model(name)
- get_model()
- run(query) -> {llm_json, fig, node_df, link_df, qot_df, raw}

"""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd

# The legacy implementation (all deterministic logic + LLM planning helpers)
from agent import handlers as H


# --------------------------- Model registry ---------------------------
# Streamlit uses this to populate the model dropdown.
# If agent.handlers defines VALID_MODELS we reuse it; otherwise we provide a safe default list.
VALID_MODELS = getattr(
    H,
    "VALID_MODELS",
    {
        "qwen2.5:14b-instruct",
        "llama3.1:8b",
        "mistral-nemo:12b",
        "gemma2:9b",
    },
)

def _reset_state() -> None:
    """Reset any cached state between demo questions (no-op if not implemented)."""
    fn = getattr(H, "_reset_state", None)
    if callable(fn):
        fn()


# Re-export model selection helpers
set_model = H.set_model
get_model = H.get_model


def run(query: str) -> Dict[str, Any]:
    """Main entry point for Streamlit."""
    flags = H._query_flags(query)

    plan = H.llm_plan(query)  # may be None
    llm_json: Dict[str, Any] = {"result": {"error": "NOT_IMPLEMENTED"}}
    fig = None
    node_df = pd.DataFrame()
    link_df = pd.DataFrame()
    qot_df = pd.DataFrame()
    qot_df = pd.DataFrame()
    

    def want_viz() -> bool:
        if isinstance(plan, dict) and "visualize" in plan:
            return bool(plan["visualize"])
        return bool(flags.get("viz_any", False)) and not bool(flags.get("no_plot", False))

    # ---------- LLM-plan dispatch ----------
    try:
        if isinstance(plan, dict):
            intent = plan.get("intent")

            if intent == "TOPOLOGY_BUILD":
                llm_json, fig = H._answer_topology(
                    {"viz_any": want_viz(), "no_plot": not want_viz(), "distance_labels": bool(flags.get("distance_labels", False))}
                )

            elif intent in {"SHORTEST_PATH", "FEWEST_HOPS", "LONGEST_PATH", "ALL_PATHS"}:
                src = plan.get("src")
                dst = plan.get("dst")
                if not src or not dst:
                    src, dst = H.extract_src_dst(query)
                key = {
                    "SHORTEST_PATH": "shortest",
                    "FEWEST_HOPS": "fewest hops",
                    "LONGEST_PATH": "longest",
                    "ALL_PATHS": "all paths",
                }[intent]
                q2 = f"{key} path from {src} to {dst}"
                llm_json, fig, node_df, link_df = H._answer_paths(q2, {"viz_any": want_viz(), "no_plot": not want_viz()})

            elif intent == "GRAPH_STATS":
                llm_json = H._answer_graph_stats(query)

            elif intent == "LINK_STATS":
                llm_json, fig, link_df = H._answer_link_stats(query, {"viz_any": want_viz(), "no_plot": not want_viz()})

            elif intent == "EQUIPMENT":
                llm_json, fig, node_df, link_df = H._answer_equipment(query)

            elif intent == "LINK_BUDGET":
                llm_json, fig, node_df, link_df = H._answer_link_budget(query, {"viz_any": want_viz(), "no_plot": not want_viz()})
            elif intent == "ZR_FEASIBILITY":
                llm_json, fig, node_df, link_df = H._answer_400zr_feasibility(query, {"viz_any": want_viz(), "no_plot": not want_viz(), **flags})

            elif intent == "PROP_DELAY":
                llm_json, fig = H._answer_propagation_delay(query, {"viz_any": want_viz(), "no_plot": not want_viz()})

            elif intent == "FIBER_CHOICE":
                llm_json = H._answer_fiber_min_delay(query)

            elif intent == "HCF_UPGRADE":
                llm_json = H._answer_hcf_upgrade(query)

            elif intent == "ILA_MIN_ROUTE":
                llm_json, fig = H._answer_min_ila_route(query, {"viz_any": want_viz(), "no_plot": not want_viz()})

            elif intent == "ILA_THRESH_PATHS":
                llm_json = H._answer_paths_with_ila_threshold(query)
                
            elif intent == "QOT_OSNR":
                llm_json, fig, qot_df = H._answer_qot_osnr(query)
                
    except Exception:
        # ignore and fall back
        pass

    # ---------- Deterministic fallback ----------
    if not isinstance(llm_json, dict) or llm_json.get("result", {}).get("error") in {"NOT_IMPLEMENTED"}:
        try:
            if flags.get("topology"):
                llm_json, fig = H._answer_topology(flags)
            elif flags.get("path"):
                llm_json, fig, node_df, link_df = H._answer_paths(query, flags)
            elif flags.get("graph_stats"):
                llm_json = H._answer_graph_stats(query)
            elif flags.get("link_stats"):
                llm_json, fig, link_df = H._answer_link_stats(query, flags)
            elif flags.get("zr_feas"):
                llm_json, fig, node_df, link_df = H._answer_400zr_feasibility(query, {"viz_any": want_viz(), "no_plot": not want_viz(), **flags})
            elif flags.get("budget"):
                llm_json, fig, node_df, link_df = H._answer_link_budget(query, {"viz_any": want_viz(), "no_plot": not want_viz()})
            elif flags.get("equip"):
                llm_json, fig, node_df, link_df = H._answer_equipment(query)
            elif flags.get("delay"):
                llm_json, fig = H._answer_propagation_delay(query, {"viz_any": want_viz(), "no_plot": not want_viz()})
            elif flags.get("fiber_choice"):
                llm_json = H._answer_fiber_min_delay(query)
            elif flags.get("hcf_upgrade"):
                llm_json = H._answer_hcf_upgrade(query)
            elif flags.get("ila_min"):
                llm_json, fig = H._answer_min_ila_route(query, {"viz_any": want_viz(), "no_plot": not want_viz()})
            elif flags.get("ila_thresh"):
                llm_json = H._answer_paths_with_ila_threshold(query)
            elif flags.get("qot"):
                llm_json = H._answer_qot_osnr(query)
        except Exception as e:
            llm_json = {"result": {"error": "EXCEPTION", "message": str(e)}}

    return {
        "llm_json": llm_json,
        "fig": fig,
        "node_df": node_df if isinstance(node_df, pd.DataFrame) else pd.DataFrame(),
        "link_df": link_df if isinstance(link_df, pd.DataFrame) else pd.DataFrame(),
        "qot_df": qot_df if isinstance(qot_df, pd.DataFrame) else pd.DataFrame(),
        "raw": json.dumps(llm_json, indent=2),
    }
