import pandas as pd
import math
from typing import Any, Dict, List, Optional, Tuple, Union

# QoT is not the focus right now, but summarize_equipment currently uses it for delay/attenuation.
# Keep it importable so you don't break current UI flows; link budget does NOT depend on QoT.
from qot_utils import calc_qot_metrics


class EquipmentManager:
    """
    Handles node/link equipment deployment, per-instance vendor/spec overrides,
    optical summaries, and deterministic link budget calculations (power-domain only).
    """

    def __init__(self, graph_processor):
        self.net = graph_processor

        # ---------------- Default Equipment Parameters (Type-level) ----------------
        # These are defaults used when an equipment instance doesn't have an explicit override.
        # You can treat these as "baseline vendor" values.
        self.equipment_params: Dict[str, Dict[str, float]] = {
            "ROADM": {"roadm_insertion_loss_dB": 10, "noise_figure_dB": 6},
            "TRx": {"trx_insertion_loss_dB": 2, "noise_figure_dB": 4},

            # Amplifying elements (placed on links)
            "PreAmp": {"gain_dB": 20, "noise_figure_dB": 6},
            "Booster": {"gain_dB": 20, "noise_figure_dB": 6},
            "Amp": {"gain_dB": 20, "noise_figure_dB": 6},
            "ILA": {"gain_dB": 20, "noise_figure_dB": 6},
        }

        # ---------------- Fiber Defaults for Link Budget (NOT QoT) ----------------
        # If net.qot_params contains "Fiber attenuation (dB/km)" we will use it; otherwise fallback here.
        self.default_fiber_attenuation_dB_per_km: float = 0.22  # common SSMF-ish placeholder

    # --------------------------------------------------------------------------
    # Internal helpers for graph storage
    # --------------------------------------------------------------------------
    @staticmethod
    def _normalize_equipment_list(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            # Support existing " | " concatenation
            parts = [p.strip() for p in value.split("|") if p.strip()]
            return parts
        # last resort
        try:
            return list(value)
        except Exception:
            return []

    def _ensure_node_maps(self, node: Any) -> Dict[str, Any]:
        nd = self.net.G.nodes[node]
        if nd.get("equipment_list") is None:
            nd["equipment_list"] = []
        if not isinstance(nd.get("equipment_list"), list):
            nd["equipment_list"] = self._normalize_equipment_list(nd.get("equipment_list"))
        if nd.get("equipment_params_by_id") is None or not isinstance(nd.get("equipment_params_by_id"), dict):
            nd["equipment_params_by_id"] = {}
        if nd.get("equipment_meta_by_id") is None or not isinstance(nd.get("equipment_meta_by_id"), dict):
            nd["equipment_meta_by_id"] = {}
        return nd

    def _ensure_edge_maps(self, u: Any, v: Any) -> Dict[str, Any]:
        ed = self.net.G[u][v]
        if ed.get("equipment_list") is None:
            ed["equipment_list"] = []
        if not isinstance(ed.get("equipment_list"), list):
            ed["equipment_list"] = self._normalize_equipment_list(ed.get("equipment_list"))
        if ed.get("equipment_params_by_id") is None or not isinstance(ed.get("equipment_params_by_id"), dict):
            ed["equipment_params_by_id"] = {}
        if ed.get("equipment_meta_by_id") is None or not isinstance(ed.get("equipment_meta_by_id"), dict):
            ed["equipment_meta_by_id"] = {}
        return ed

    # --------------------------------------------------------------------------
    # Node/Link Equipment Helpers (now support per-instance overrides)
    # --------------------------------------------------------------------------
    def _add_node_equipment(
        self,
        node: Any,
        label: str,
        params_override: Optional[Dict[str, float]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        nd = self._ensure_node_maps(node)
        eq = nd["equipment_list"]

        if label not in eq:
            eq.append(label)
            nd["equipment_list"] = eq

        if params_override:
            nd["equipment_params_by_id"][label] = dict(params_override)

        if meta:
            nd["equipment_meta_by_id"][label] = dict(meta)

        return True

    def _add_link_equipment(
        self,
        u: Any,
        v: Any,
        label: str,
        params_override: Optional[Dict[str, float]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        ed = self._ensure_edge_maps(u, v)
        existing = ed["equipment_list"]

        if label not in existing:
            existing.append(label)
            ed["equipment_list"] = existing
            ed["equipment"] = " | ".join(existing)

        if params_override:
            ed["equipment_params_by_id"][label] = dict(params_override)

        if meta:
            ed["equipment_meta_by_id"][label] = dict(meta)

        return True

    # --------------------------------------------------------------------------
    # Per-instance params: get/set helpers
    # --------------------------------------------------------------------------
    def _default_params_for_label(self, label: str) -> Dict[str, float]:
        base = label.split("_")[0]
        return dict(self.equipment_params.get(base, {}) or {})

    def _instance_params_from_holder(self, holder: Dict[str, Any], label: str) -> Dict[str, float]:
        per_id = holder.get("equipment_params_by_id", {}) or {}
        if isinstance(per_id, dict) and label in per_id and isinstance(per_id[label], dict):
            # Merge: defaults + overrides (override wins)
            d = self._default_params_for_label(label)
            d.update({k: float(v) for k, v in per_id[label].items()})
            return d
        return self._default_params_for_label(label)

    def set_node_equipment_params(self, node: Any, label: str, params: Dict[str, float]) -> None:
        nd = self._ensure_node_maps(node)
        nd["equipment_params_by_id"][label] = dict(params)
        self.assign_equipment_optical_params()

    def set_link_equipment_params(self, u: Any, v: Any, label: str, params: Dict[str, float]) -> None:
        ed = self._ensure_edge_maps(u, v)
        ed["equipment_params_by_id"][label] = dict(params)
        self.assign_equipment_optical_params()

    def get_node_equipment_params(self, node: Any, label: str) -> Dict[str, float]:
        nd = self._ensure_node_maps(node)
        return self._instance_params_from_holder(nd, label)

    def get_link_equipment_params(self, u: Any, v: Any, label: str) -> Dict[str, float]:
        ed = self._ensure_edge_maps(u, v)
        return self._instance_params_from_holder(ed, label)

    # --------------------------------------------------------------------------
    # Deployment (fixed multi-ILA placement)
    # --------------------------------------------------------------------------
    def deploy_equipment(self) -> None:
        """
        Deploy equipment based on node/link type and spacing rules:
        - Metro nodes get ROADM_x and TRx_x.
        - Metro links store ila_count; if ila_count>0 deploy that many ILA_x instances.
        - Access links (AL) get no placed equipment (but keep ila_count/fiber_type stored).
        """
        G = self.net.G
        if G is None or len(G.nodes) == 0:
            return

        ila_spacing = float(getattr(self.net, "ila_spacing_km", 70.0))

        # Counters for unique equipment IDs
        roadm_counter = 1
        trx_counter = 1
        ila_counter = 1
        amp_counter = 1
        preamp_counter = 1
        booster_counter = 1

        # --- Node Equipment Deployment ---
        for node in G.nodes():
            is_metro_node = any(
                str(d.get("link_id", "")).upper().startswith("ML")
                for _, _, d in G.edges(node, data=True)
            )
            if is_metro_node:
                self._add_node_equipment(node, f"ROADM_{roadm_counter}")
                self._add_node_equipment(node, f"TRx_{trx_counter}")
                roadm_counter += 1
                trx_counter += 1

        # --- Link Equipment Deployment ---
        for u, v, data in G.edges(data=True):
            link_id = str(data.get("link_id", "")).upper()
            dist = float(data.get("weight", 0.0) or 0.0)

            # Ensure fiber_type exists (used elsewhere)
            if not data.get("fiber_type"):
                data["fiber_type"] = "SSMF"

            # Compute and store ILA count for EVERY link (even if we don't place equipment on AL)
            if ila_spacing > 0:
                ila_count = max(0, int(math.ceil(dist / ila_spacing) - 1))
            else:
                ila_count = 0
            data["ila_count"] = int(ila_count)

            # Skip access links for placement
            if link_id.startswith("AL"):
                continue

            # Place ILAs on metro links according to ila_count
            if link_id.startswith("ML") and ila_count > 0:
                # Place ila_count distinct ILAs
                for _ in range(int(ila_count)):
                    self._add_link_equipment(u, v, f"ILA_{ila_counter}")
                    ila_counter += 1

                # Keep your existing pattern of adding one Amp + one PreAmp (simple baseline).
                # If later you want Amp per span, you can change this to a loop.
                self._add_link_equipment(u, v, f"Amp_{amp_counter}")
                self._add_link_equipment(u, v, f"PreAmp_{preamp_counter}")
                # Optional:
                # self._add_link_equipment(u, v, f"Booster_{booster_counter}")

                amp_counter += 1
                preamp_counter += 1
                booster_counter += 1

        # Update optical parameters
        self.assign_equipment_optical_params()

    # --------------------------------------------------------------------------
    # Optical Parameters Aggregation (now instance-aware)
    # --------------------------------------------------------------------------
    def assign_equipment_optical_params(self) -> None:
        """
        Aggregate optical parameters per node/link.

        Behavior:
        - For each equipment instance label, use per-instance overrides if present,
          otherwise fall back to type-level defaults in self.equipment_params.
        - Aggregation is a simple sum of numeric keys (keeps behavior compatible with your UI).
        """
        G = self.net.G
        if G is None:
            return

        # Nodes
        for node, data in G.nodes(data=True):
            eqs = self._normalize_equipment_list(data.get("equipment_list", [])) or []
            optical: Dict[str, float] = {}
            for eq in eqs:
                params = self._instance_params_from_holder(data, eq)
                for k, v in params.items():
                    try:
                        optical[k] = optical.get(k, 0.0) + float(v)
                    except Exception:
                        # ignore non-numeric
                        continue
            if optical:
                data["optical_params"] = optical
            else:
                data.pop("optical_params", None)

        # Links
        for u, v, data in G.edges(data=True):
            eqs = self._normalize_equipment_list(data.get("equipment_list", [])) or []
            optical: Dict[str, float] = {}
            for eq in eqs:
                params = self._instance_params_from_holder(data, eq)
                for k, v in params.items():
                    try:
                        optical[k] = optical.get(k, 0.0) + float(v)
                    except Exception:
                        continue
            if optical:
                data["optical_params"] = optical
            else:
                data.pop("optical_params", None)

    # --------------------------------------------------------------------------
    # Link Budget (Power-domain only; no QoT)
    # --------------------------------------------------------------------------
    def _fiber_attenuation_dB_per_km(self) -> float:
        # Prefer net.qot_params if present (even if QoT not used)
        qp = getattr(self.net, "qot_params", None)
        if isinstance(qp, dict):
            val = qp.get("Fiber attenuation (dB/km)")
            if val is not None:
                try:
                    return float(val)
                except Exception:
                    pass
        return float(self.default_fiber_attenuation_dB_per_km)

    @staticmethod
    def _is_gain_key(k: str) -> bool:
        return k.lower().startswith("gain")

    @staticmethod
    def _is_loss_key(k: str) -> bool:
        kl = k.lower()
        return "loss" in kl or "attenuation" in kl

    def _extract_gain_loss_from_params(self, params: Dict[str, float]) -> Tuple[float, float]:
        """
        Translate a params dict into (gain_dB, loss_dB) contributions.
        Convention:
        - gain_dB contributes to gain
        - any *_loss_* or *insertion_loss* contributes to loss
        """
        gain = 0.0
        loss = 0.0

        for k, v in (params or {}).items():
            try:
                fv = float(v)
            except Exception:
                continue

            kl = k.lower()
            if kl == "gain_db" or self._is_gain_key(k):
                gain += fv
            elif "insertion_loss" in kl or self._is_loss_key(k):
                loss += fv

        return gain, loss

 
    def compute_link_budget(
        self,
        src: Any,
        dst: Any,
        path: Optional[List[Any]] = None,
        include_fiber_loss: bool = True,
        include_node_equipment: bool = True,
        include_ase: bool = False,
        launch_power_dBm: float = 0.0,
        osnr_bw_hz: float = 12.5e9,
        wavelength_nm: float = 1550.0,
    ) -> Dict[str, Any]:
        """
        Deterministic link budget from src to dst (power-domain), with optional ASE/OSNR.

        Definition:
          net_budget_dB = total_gain_dB - total_loss_dB

        Loss terms include:
          - fiber attenuation (distance * attenuation_dB_per_km) if include_fiber_loss=True
          - ROADM/TRx insertion loss (or any *_loss_* keys) if include_node_equipment=True
          - any equipment insertion loss on links

        Gain terms include:
          - ILA/Amp/PreAmp/Booster gain_dB (or any gain_* keys)

        Optional (include_ase=True):
          - Adds ASE noise per amplifier using a standard approximation:
              P_ASE ≈ 2 * n_sp * h*nu * (G - 1) * B
            where n_sp ≈ NF_linear / 2 (high-gain approximation), B=osnr_bw_hz.
          - Propagates signal and accumulated ASE through subsequent gains/losses.
          - Returns end-to-end OSNR in dB (signal / ASE within B).

        Caveat fix:
          - Node equipment lists can contain multiple instances. For link budgets we apply:
              * endpoints (src/dst): TRx_* and ROADM_*
              * intermediate nodes: ROADM_* only
            This avoids double-counting TRx losses at intermediate nodes.

        Returns:
          {
            "path": [...],
            "total_gain_dB": float,
            "total_loss_dB": float,
            "net_budget_dB": float,
            "end_signal_dBm": Optional[float],
            "end_ase_noise_dBm": Optional[float],
            "end_osnr_dB": Optional[float],
            "breakdown": [
              {
                "scope": "node|link|fiber",
                "element": "...",
                "gain_dB": x,
                "loss_dB": y,
                "net_dB": (gain-loss),
                "signal_dBm": Optional[float],
                "ase_added_dBm": Optional[float],
                "ase_total_dBm": Optional[float],
                "osnr_dB": Optional[float],
              }, ...
            ]
          }
        """
        G = self.net.G
        if G is None or len(G.nodes) == 0:
            return {
                "path": [],
                "total_gain_dB": 0.0,
                "total_loss_dB": 0.0,
                "net_budget_dB": 0.0,
                "breakdown": [],
                "end_signal_dBm": None,
                "end_ase_noise_dBm": None,
                "end_osnr_dB": None,
            }

        # Resolve path if not provided
        if path is None:
            try:
                import networkx as nx
                path = nx.shortest_path(G, source=src, target=dst, weight="weight")
            except Exception:
                return {
                    "path": [],
                    "total_gain_dB": 0.0,
                    "total_loss_dB": 0.0,
                    "net_budget_dB": 0.0,
                    "breakdown": [],
                    "end_signal_dBm": None,
                    "end_ase_noise_dBm": None,
                    "end_osnr_dB": None,
                }

        if not path or len(path) < 2:
            return {
                "path": path or [],
                "total_gain_dB": 0.0,
                "total_loss_dB": 0.0,
                "net_budget_dB": 0.0,
                "breakdown": [],
                "end_signal_dBm": None,
                "end_ase_noise_dBm": None,
                "end_osnr_dB": None,
            }

        # Fiber attenuation
        att = None
        try:
            att = float((self.net.qot_params or {}).get("Fiber attenuation (dB/km)", None))
        except Exception:
            att = None
        attenuation_dB_per_km = att if att is not None else self.default_fiber_attenuation_dB_per_km

        breakdown: List[Dict[str, Any]] = []
        total_gain = 0.0
        total_loss = 0.0

        # ASE tracking (mW)
        signal_mW = 10 ** (launch_power_dBm / 10.0)
        ase_mW = 0.0

        # constants for ASE
        if include_ase:
            h = 6.62607015e-34  # J*s
            c = 299792458.0     # m/s
            lam_m = max(1e-12, wavelength_nm * 1e-9)
            nu = c / lam_m      # Hz

        def _mw_to_dbm(p_mw: float) -> Optional[float]:
            if p_mw is None or p_mw <= 0:
                return None
            return 10.0 * math.log10(p_mw)

        def _apply_net_db(net_db: float):
            nonlocal signal_mW, ase_mW
            scale = 10 ** (net_db / 10.0)
            signal_mW *= scale
            ase_mW *= scale

        def _maybe_add_ase(element_label: str, gain_dB: float, params: Dict[str, Any]) -> float:
            """
            Returns ase_added_mW for this amplifier, 0.0 for passive elements.
            Uses NF and gain (linear) in a common high-gain approximation.
            """
            if not include_ase:
                return 0.0

            # Determine whether this element is an amplifier by label/type and by having positive gain.
            lab = (element_label or "")
            is_amp = any(lab.startswith(pfx) for pfx in ("ILA_", "Amp_", "PreAmp_", "Booster_"))
            if not is_amp:
                return 0.0

            g_db = float(params.get("gain_dB", gain_dB) or 0.0)
            if g_db <= 0:
                return 0.0

            nf_db = float(params.get("noise_figure_dB", 0.0) or 0.0)
            nf_lin = 10 ** (nf_db / 10.0)
            n_sp = max(0.0, nf_lin / 2.0)

            G_lin = 10 ** (g_db / 10.0)

            # P_ASE in Watts: 2 * n_sp * h*nu * (G-1) * B
            P_w = 2.0 * n_sp * h * nu * (G_lin - 1.0) * float(osnr_bw_hz)
            return max(0.0, P_w * 1000.0)  # mW

        def _select_node_equipment(node: Any, is_src: bool, is_dst: bool) -> List[str]:
            nd = G.nodes[node] if node in G.nodes else {}
            eqs = self._normalize_equipment_list(nd.get("equipment_list"))

            # Apply caveat fix:
            # - endpoints: TRx_* and ROADM_*
            # - intermediate nodes: ROADM_* only
            selected: List[str] = []
            if include_node_equipment:
                if is_src or is_dst:
                    # Keep at most one TRx and one ROADM if present, preserving order
                    for prefix in ("TRx_", "ROADM_"):
                        for e in eqs:
                            if str(e).startswith(prefix):
                                selected.append(str(e))
                                break
                else:
                    for e in eqs:
                        if str(e).startswith("ROADM_"):
                            selected.append(str(e))
                            break
            return selected

        # Walk path in order; apply node equipment at each node and fiber/link equipment on each edge
        for i, n in enumerate(path):
            is_src = (i == 0)
            is_dst = (i == len(path) - 1)

            # Node equipment (filtered)
            if include_node_equipment:
                for eq_label in _select_node_equipment(n, is_src=is_src, is_dst=is_dst):
                    params = self.get_node_equipment_params(n, eq_label)
                    g, l = self._extract_gain_loss_from_params(params)
                    net_db = float(g) - float(l)

                    # budget totals
                    total_gain += float(g)
                    total_loss += float(l)

                    # apply gain/loss to existing signal/noise
                    _apply_net_db(net_db)

                    # ASE addition (node amps unlikely, but safe)
                    ase_added = _maybe_add_ase(eq_label, float(g), params)
                    if include_ase and ase_added > 0:
                        ase_mW += ase_added

                    row = {
                        "scope": "node",
                        "element": f"{n}:{eq_label}",
                        "gain_dB": float(g),
                        "loss_dB": float(l),
                        "net_dB": net_db,
                    }
                    if include_ase:
                        row.update(
                            {
                                "signal_dBm": _mw_to_dbm(signal_mW),
                                "ase_added_dBm": _mw_to_dbm(ase_added) if ase_added > 0 else None,
                                "ase_total_dBm": _mw_to_dbm(ase_mW) if ase_mW > 0 else None,
                                "osnr_dB": (10.0 * math.log10(signal_mW / ase_mW)) if ase_mW > 0 else None,
                            }
                        )
                    breakdown.append(row)

            # Edge processing (skip after last node)
            if i == len(path) - 1:
                break

            u = path[i]
            v = path[i + 1]
            ed = G.get_edge_data(u, v) or {}

            # Fiber loss for this span
            if include_fiber_loss:
                dist_km = float(ed.get("distance_km", ed.get("distance", ed.get("weight", 0.0))) or 0.0)
                fiber_loss = float(dist_km) * float(attenuation_dB_per_km)

                total_loss += fiber_loss
                _apply_net_db(-fiber_loss)

                row = {
                    "scope": "fiber",
                    "element": f"{u}-{v}",
                    "gain_dB": 0.0,
                    "loss_dB": float(fiber_loss),
                    "net_dB": -float(fiber_loss),
                }
                if include_ase:
                    row.update(
                        {
                            "signal_dBm": _mw_to_dbm(signal_mW),
                            "ase_added_dBm": None,
                            "ase_total_dBm": _mw_to_dbm(ase_mW) if ase_mW > 0 else None,
                            "osnr_dB": (10.0 * math.log10(signal_mW / ase_mW)) if ase_mW > 0 else None,
                        }
                    )
                breakdown.append(row)

            # Link equipment on this span
            eqs = self._normalize_equipment_list(ed.get("equipment_list"))
            for eq_label in eqs:
                params = self.get_link_equipment_params(u, v, eq_label)
                g, l = self._extract_gain_loss_from_params(params)
                net_db = float(g) - float(l)

                # totals
                total_gain += float(g)
                total_loss += float(l)

                # propagate existing
                _apply_net_db(net_db)

                # add ASE after this amplifier element
                ase_added = _maybe_add_ase(str(eq_label), float(g), params)
                if include_ase and ase_added > 0:
                    ase_mW += ase_added

                row = {
                    "scope": "link",
                    "element": f"{u}-{v}:{eq_label}",
                    "gain_dB": float(g),
                    "loss_dB": float(l),
                    "net_dB": net_db,
                }
                if include_ase:
                    row.update(
                        {
                            "signal_dBm": _mw_to_dbm(signal_mW),
                            "ase_added_dBm": _mw_to_dbm(ase_added) if ase_added > 0 else None,
                            "ase_total_dBm": _mw_to_dbm(ase_mW) if ase_mW > 0 else None,
                            "osnr_dB": (10.0 * math.log10(signal_mW / ase_mW)) if ase_mW > 0 else None,
                        }
                    )
                breakdown.append(row)

        net_budget = total_gain - total_loss

        end_signal_dBm = _mw_to_dbm(signal_mW) if include_ase else None
        end_ase_dBm = _mw_to_dbm(ase_mW) if (include_ase and ase_mW > 0) else None
        end_osnr = (10.0 * math.log10(signal_mW / ase_mW)) if (include_ase and ase_mW > 0) else None

        return {
            "path": path,
            "total_gain_dB": float(total_gain),
            "total_loss_dB": float(total_loss),
            "net_budget_dB": float(net_budget),
            "end_signal_dBm": end_signal_dBm,
            "end_ase_noise_dBm": end_ase_dBm,
            "end_osnr_dB": end_osnr,
            "breakdown": breakdown,
        }
    def _format_instance_details(self, holder: Dict[str, Any], eqs: List[str]) -> str:
        """
        Create a compact per-instance string like:
          ILA_3(g=22,nf=6) | PreAmp_2(g=20,nf=6) | ROADM_1(il=10,nf=6)
        """
        parts = []
        for eq in eqs:
            params = self._instance_params_from_holder(holder, eq)
            # common fields
            g = params.get("gain_dB", None)
            nf = params.get("noise_figure_dB", None)
            il = params.get("roadm_insertion_loss_dB", params.get("trx_insertion_loss_dB", None))

            tokens = []
            if g is not None:
                tokens.append(f"g={float(g):g}")
            if il is not None:
                tokens.append(f"il={float(il):g}")
            if nf is not None:
                tokens.append(f"nf={float(nf):g}")

            if tokens:
                parts.append(f"{eq}({','.join(tokens)})")
            else:
                parts.append(eq)
        return " | ".join(parts) if parts else ""

    def summarize_equipment(self, path: Optional[List[Any]] = None, visualize: bool = False, include_instance_details: bool = True):
        """
        Summarize equipment and optical parameters for all nodes/links,
        or for a specific path (if provided).
        Returns dict with node_df, link_df, fig.

        Note: QoT is NOT a focus, but delay/attenuation columns remain for compatibility.
        """
        G = self.net.G
        if G is None or len(G.nodes) == 0:
            return {"node_df": pd.DataFrame(), "link_df": pd.DataFrame(), "fig": None}

        node_subset = path if path else list(G.nodes)
        link_subset = list(zip(path, path[1:])) if path else list(G.edges)

        node_rows, link_rows = [], []
        total_insertion = total_gain = total_noise = 0.0

        # Node Table
        for node in node_subset:
            d = G.nodes[node]
            eqs = self._normalize_equipment_list(d.get("equipment_list", [])) or []
            optical = d.get("optical_params", {}) or {}
            insertion = float(optical.get("roadm_insertion_loss_dB", 0.0)) + float(optical.get("trx_insertion_loss_dB", 0.0))
            noise = float(optical.get("noise_figure_dB", 0.0))

            total_insertion += insertion
            total_noise += noise

            row = {
                "Node": node,
                "Equipment": " | ".join(eqs) if eqs else "None",
                "Insertion Loss (dB)": insertion,
                "Noise Figure (dB)": noise,
            }
            if include_instance_details:
                row["Equipment Details"] = self._format_instance_details(d, eqs) if eqs else ""
            node_rows.append(row)

        total_row = {
            "Node": "TOTAL",
            "Equipment": "",
            "Insertion Loss (dB)": total_insertion,
            "Noise Figure (dB)": total_noise,
        }
        if include_instance_details:
            total_row["Equipment Details"] = ""
        node_rows.append(total_row)

        # Link Table (kept; QoT fields remain but not required for your new features)
        default_fiber_type = None
        try:
            qp = getattr(self.net, "qot_params", None)
            if isinstance(qp, dict):
                default_fiber_type = qp.get("fiber_type")
        except Exception:
            default_fiber_type = None

        for edge in link_subset:
            u, v = (edge if len(edge) == 2 else (edge[0], edge[1]))
            d = G[u][v]
            eqs = self._normalize_equipment_list(d.get("equipment_list", [])) or []
            optical = d.get("optical_params", {}) or {}

            gain = float(optical.get("gain_dB", 0.0))
            noise = float(optical.get("noise_figure_dB", 0.0))
            distance = float(d.get("weight", 0.0) or 0.0)

            total_gain += gain
            total_noise += noise

            edge_fiber_type = d.get("fiber_type") or default_fiber_type
            qot_metrics = calc_qot_metrics(distance, fiber_type=edge_fiber_type, optical_params=optical)
            attenuation = float(qot_metrics.get("Total Attenuation (dB)", 0.0) or 0.0)
            delay = float(qot_metrics.get("Total Propagation Delay (ms)", 0.0) or 0.0)

            row = {
                "Source": u,
                "Destination": v,
                "Link": f"{u} ↔ {v}",
                "Equipment": " | ".join(eqs) if eqs else "None",
                "Gain (dB)": gain,
                "Noise Figure (dB)": noise,
                "Distance (km)": distance,
                "Total Attenuation (dB)": round(attenuation, 2),
                "Total Propagation Delay (ms)": round(delay, 4),
            }
            if include_instance_details:
                row["Equipment Details"] = self._format_instance_details(d, eqs) if eqs else ""
            link_rows.append(row)

        total_row = {
            "Source": "",
            "Destination": "",
            "Link": "TOTAL",
            "Equipment": "",
            "Gain (dB)": total_gain,
            "Noise Figure (dB)": total_noise,
            "Distance (km)": 0,
            "Total Attenuation (dB)": 0,
            "Total Propagation Delay (ms)": 0,
        }
        if include_instance_details:
            total_row["Equipment Details"] = ""
        link_rows.append(total_row)

        node_df = pd.DataFrame(node_rows)
        link_df = pd.DataFrame(link_rows)

        # Optional visualization
        fig = None
        if visualize:
            try:
                viz = self.net._visualize_graph(highlight_edges=link_subset, title="Network with Equipment (Link Budget Ready)")
                if isinstance(viz, tuple):
                    import matplotlib.figure as mfig
                    for item in viz:
                        if isinstance(item, mfig.Figure):
                            fig = item
                            break
            except Exception as e:
                print(f"[Warning] Visualization failed in summarize_equipment: {e}")
                fig = None

        return {"node_df": node_df, "link_df": link_df, "fig": fig}
