"""
gnpy_preflight_topology.py

Quick sanity check:
"Can my generated GNPy line-topology run end-to-end OSNR for a path in my
*own* city/distance CSV topology?"

CLI:
  python gnpy_preflight_topology.py --city city.csv --distance distance.csv --src Berlin --dst Munich

Spyder-friendly:
- Just run the file; it will use defaults relative to THIS script folder.
- It also ignores extra Spyder-injected args like --wdir.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
import networkx as nx
import gnpy  # uses your installed gnpy package

from gnpy_adapter import compute_osnr_db_for_path


# ----------------------- CSV -> NetworkX graph -----------------------
def load_graph(city_csv: Path, distance_csv: Path) -> nx.Graph:
    cities = pd.read_csv(city_csv)
    dist = pd.read_csv(distance_csv)

    # City name column heuristic
    name_col = "city" if "city" in cities.columns else ("name" if "name" in cities.columns else cities.columns[0])
    city_names = set(cities[name_col].astype(str))

    G = nx.Graph()
    for c in city_names:
        G.add_node(str(c))

    # Distance file heuristic
    src_col = "src" if "src" in dist.columns else ("source" if "source" in dist.columns else dist.columns[0])
    dst_col = "dst" if "dst" in dist.columns else ("target" if "target" in dist.columns else dist.columns[1])
    d_col = "distance_km" if "distance_km" in dist.columns else ("distance" if "distance" in dist.columns else dist.columns[2])

    for _, r in dist.iterrows():
        u = str(r[src_col])
        v = str(r[dst_col])
        d = float(r[d_col])
        G.add_edge(u, v, distance_km=d, weight=d)

    return G


# ----------------------- GNPy discovery helpers -----------------------
def find_gnpy_example_data_dir() -> Path:
    """Locate installed GNPy example-data folder."""
    gnpy_pkg_dir = Path(gnpy.__file__).resolve().parent
    ex_dir = gnpy_pkg_dir / "example-data"
    if not ex_dir.exists():
        raise RuntimeError(
            f"Could not find GNPy example-data directory at: {ex_dir}\n"
            f"Your GNPy install may be missing example-data."
        )
    return ex_dir


# ----------------------- Main -----------------------
def main(
    city: Optional[str] = None,
    distance: Optional[str] = None,
    src: Optional[str] = None,
    dst: Optional[str] = None,
):
    script_dir = Path(__file__).resolve().parent

    # Defaults: look next to this script (Spyder-safe)
    city_csv = Path(city) if city else (script_dir / "city.csv")
    distance_csv = Path(distance) if distance else (script_dir / "distance.csv")
    src = src or "Berlin"
    dst = dst or "Munich"

    if not city_csv.exists():
        raise FileNotFoundError(f"city CSV not found: {city_csv}")
    if not distance_csv.exists():
        raise FileNotFoundError(f"distance CSV not found: {distance_csv}")

    print("Using city CSV:", city_csv)
    print("Using distance CSV:", distance_csv)
    print(f"Endpoints: {src} -> {dst}")

    # 1) Build graph from CSVs and get shortest path
    G = load_graph(city_csv, distance_csv)
    path = nx.dijkstra_path(G, src, dst, weight="weight")

    # 2) Find installed GNPy equipment
    ex_dir = find_gnpy_example_data_dir()
    eqpt_file = ex_dir / "eqpt_config.json"
    if not eqpt_file.exists():
        raise RuntimeError(f"Missing GNPy equipment file: {eqpt_file}")

    print("\nGNPy package:", Path(gnpy.__file__).resolve())
    print("GNPy example-data:", ex_dir)
    print("Using eqpt_config:", eqpt_file)

    # 3) Run adapter
    osnr_db, details = compute_osnr_db_for_path(G, path, equipment_json=eqpt_file)

    print("\nPath:", " -> ".join(path))
    print("OSNR (dB):", osnr_db)
    print("Details:", details)


if __name__ == "__main__":
    # IMPORTANT: ignore Spyder/Notebook injected args like --wdir
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--city", required=False, help="Path to city.csv")
    ap.add_argument("--distance", required=False, help="Path to distance.csv")
    ap.add_argument("--src", required=False, help="Source city name")
    ap.add_argument("--dst", required=False, help="Destination city name")

    args, _unknown = ap.parse_known_args()

    main(
        city=args.city,
        distance=args.distance,
        src=args.src,
        dst=args.dst,
    )
