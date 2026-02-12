"""qot_analyzer.py

QoTAnalyzer now supports:
- deterministic propagation delay (existing)
- optional OSNR via GNPy (path-only simulation) when GNPy is installed

Design choice:
- We run GNPy only on the *selected path* (cheap, interactive) rather than
  simulating the full network (expensive).
"""

from __future__ import annotations

from typing import Any, Dict, List

import networkx as nx

from qot_utils import calc_qot_metrics


class QoTAnalyzer:
    def __init__(self, net: Any):
        self.net = net  # expects an object with .G (networkx graph)

    def _edge_distance_km(self, u: str, v: str) -> float:
        d = (self.net.G.get_edge_data(u, v) or {})
        # project uses distance_km; keep fallbacks for safety
        for k in ("distance_km", "weight", "distance"):
            if k in d and d.get(k) is not None:
                try:
                    return float(d.get(k))
                except Exception:
                    pass
        return 0.0

    def _path_distance_km(self, path: List[str]) -> float:
        return float(sum(self._edge_distance_km(u, v) for u, v in zip(path, path[1:])))

    def _try_osnr_gnpy(self, path: List[str]) -> Dict[str, Any]:
        """Best-effort OSNR computation via GNPy. Returns dict with osnr_dB or an error."""
        try:
            from gnpy_adapter import compute_osnr_db_for_path  # local file you add
        except Exception as e:
            return {"osnr_dB": None, "gnpy_error": f"GNPY_IMPORT_FAILED: {e}"}

        try:
            res = compute_osnr_db_for_path(self.net.G, path, channels=3, launch_power_dbm=0.0)
            return {
                "osnr_dB": float(res.osnr_db),
                "gnpy_path_uids": res.path_uids,
                "gnpy_center_freq_hz": res.center_freq_hz,
                "gnpy_meta": res.meta,
            }
        except Exception as e:
            return {"osnr_dB": None, "gnpy_error": str(e)}

    def calculate_path_qot(self, src: str, dst: str, visualize: bool = False, fiber_type: str = "SSMF") -> Dict[str, Any]:
        # 1) Graph layer path (cheap)
        try:
            path = nx.shortest_path(self.net.G, source=src, target=dst, weight="weight")
        except Exception as e:
            return {"error": "NO_PATH", "message": str(e)}

        # 2) Deterministic delay (existing)
        total_km = self._path_distance_km(path)
        metrics_simple = calc_qot_metrics(total_km, fiber_type=fiber_type, optical_params=None)

        # 3) Optional GNPy OSNR (path-only)
        gnpy = self._try_osnr_gnpy(path)

        return {
            "path": path,
            "metrics": {
                "latency_ms": float(metrics_simple.get("Total Propagation Delay (ms)", 0.0) or 0.0),
                "ber": None,
                "osnr_dB": gnpy.get("osnr_dB"),
                "gsnr_dB": None,
                "rop_dBm": None,
            },
            "advanced_qot": {
                "fiber_type": str(fiber_type).upper(),
                "distance_km": float(total_km),
                # include GNPy debug info (helpful during integration)
                "gnpy": gnpy,
            },
        }
