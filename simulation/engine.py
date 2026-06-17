"""
simulation/engine.py
====================
SimPy discrete-event simulation engine for O-RDC and FC baseline.

Paper Section V-B:
  "We compare the total cost accumulated across 1000 time slots."

Each SimPy time unit = one time slot. At each slot:
  1. Request generator produces λ per (zone, service)
  2. Algorithm step is called (ordc_step or fc.step)
  3. Costs are accumulated

Results are returned as a dict for analysis and plotting.
"""

import simpy
import numpy as np
import pandas as pd
import copy
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from algorithms.dist import dist, DISTResult
from algorithms.rdc import NodeState, SlotResult
from algorithms.ordc import (
    ZoneState, ordc_step,
    build_zone_states, build_cost_lookup, build_latency_lookup,
)
from algorithms.baselines import FixedCaching, HistogramCaching, WarmQueue
from simulation.request_generator import RequestGenerator


@dataclass
class SimResult:
    """Accumulated results for one simulation run."""
    algorithm      : str
    alpha          : float
    beta           : float
    user_scale     : float
    T              : int
    total_cost     : float = 0.0
    instantiation  : float = 0.0
    retention      : float = 0.0
    network        : float = 0.0
    cold_starts    : int   = 0
    warm_starts    : int   = 0
    slot_costs     : list  = field(default_factory=list)

    @property
    def cold_start_frequency(self) -> float:
        total = self.cold_starts + self.warm_starts
        return self.cold_starts / total if total > 0 else 0.0


def _build_dist_results(
    nodes_df, costs_df, alpha: float, svc_types: List[int]
) -> Dict[int, DISTResult]:
    """
    Precompute DIST for every service type (called once per simulation).

    DIST requires strictly non-increasing d (and non-decreasing r).  Our 125
    nodes have only 5 unique (d, r) pairs (one per CPU tier), so feeding all
    125 rows produces 0/0 breakpoints for within-tier duplicates → x_star ≈ 0
    for 124/125 nodes.

    Fix: run DIST on the 5 unique tiers, then fan the results back out so that
    every node in a tier inherits its tier's x_star and an equal share of the
    tier's DIST weight.
    """
    results = {}
    for svc in svc_types:
        svc_costs = (
            costs_df[costs_df["service_type"] == svc]
            .sort_values("d_nk", ascending=False)
            .reset_index(drop=True)
        )
        if len(svc_costs) == 0:
            continue

        # ── 1. Unique tiers (preserving d-descending order) ──────────────────
        seen_keys: list  = []
        seen_set:  set   = set()
        for _, row in svc_costs.iterrows():
            key = (round(float(row["d_nk"]), 6), round(float(row["r_nk"]), 6))
            if key not in seen_set:
                seen_keys.append(key)
                seen_set.add(key)

        d_tier = np.array([k[0] for k in seen_keys])
        r_tier = np.array([k[1] for k in seen_keys])

        # ── 2. Run DIST on unique tiers only ─────────────────────────────────
        tier_result = dist(d_tier, r_tier, alpha,
                           node_ids=np.arange(len(d_tier)))

        # ── 3. Count nodes per tier ───────────────────────────────────────────
        key_to_tier = {k: i for i, k in enumerate(seen_keys)}
        node_tiers  = [
            key_to_tier[(round(float(row["d_nk"]), 6),
                         round(float(row["r_nk"]), 6))]
            for _, row in svc_costs.iterrows()
        ]
        tier_counts = np.bincount(node_tiers, minlength=len(seen_keys))

        # ── 4. Fan tier x_star / weight back to every node ───────────────────
        n_nodes     = len(svc_costs)
        x_star_full = np.array([tier_result.x_star[t] for t in node_tiers], dtype=int)
        weights_full = np.array(
            [tier_result.weights[t] / max(1, tier_counts[t]) for t in node_tiers]
        )

        nid_arr = svc_costs["node_id"].astype(int).values
        d_arr   = svc_costs["d_nk"].values
        r_arr   = svc_costs["r_nk"].values

        results[svc] = DISTResult(
            N          = n_nodes,
            alpha      = alpha,
            d          = d_arr,
            r          = r_arr,
            theta      = d_arr / (alpha * r_arr),
            breakpoints= np.zeros(n_nodes + 1),   # not used downstream
            phi        = np.zeros(n_nodes),        # not used downstream
            x_star     = x_star_full,
            weights    = weights_full,
            node_ids   = nid_arr,
        )
    return results



def run_simulation(
    nodes_df      : pd.DataFrame,
    costs_df      : pd.DataFrame,
    latency_df    : pd.DataFrame,
    services_df   : pd.DataFrame,
    azure_mults   : np.ndarray,
    alpha         : float,
    beta          : float,
    user_scale    : float,
    T             : int   = 1000,
    base_load     : int   = 20,
    seed          : int   = 42,
    verbose       : bool  = False,
) -> List[SimResult]:
    """
    Run one (alpha, beta, user_scale) configuration for both O-RDC and FC.

    Returns
    -------
    list of four SimResult objects: [ordc_result, fc_result, hist_result, wq_result]
    """
    svc_types     = list(services_df["service_type"].astype(int))
    service_sizes = dict(zip(
        services_df["service_type"].astype(int),
        services_df["size_mb"].astype(float),
    ))
    cost_lookup   = build_cost_lookup(costs_df)
    latency_lookup= build_latency_lookup(latency_df)

    # Zone user counts for request generator
    # (use zone_id from nodes; users per zone ∝ node count as proxy)
    zone_user_counts = nodes_df.groupby("zone_id").size().to_dict()

    # Precompute DIST once per alpha (shared between O-RDC slots)
    if verbose:
        print(f"  [DIST] precomputing for α={alpha}, {len(svc_types)} services...")
    dist_results = _build_dist_results(nodes_df, costs_df, alpha, svc_types)

    # ── Pre-generate ALL requests before either algorithm runs ───────────────
    # Fix: the original code called req_gen.generate(t) inside each SimPy
    # process, which meant O-RDC and FC consumed the same RNG in sequence
    # (O-RDC first, then FC), so FC saw a different Zipf-distributed request
    # mix than O-RDC.  Pre-generating all T slots here ensures both algorithms
    # see exactly the same requests, making the comparison fair.
    req_gen = RequestGenerator(
        zone_user_counts  = zone_user_counts,
        n_services        = len(svc_types),
        beta              = beta,
        azure_multipliers = azure_mults,
        user_scale        = user_scale,
        base_load         = base_load,
        seed              = seed,
    )
    all_requests = [req_gen.generate(t) for t in range(T)]   # shape: T × zone × svc

    # ── SimPy environment ─────────────────────────────────────────────────────
    results = {
        "ordc": SimResult("O-RDC", alpha, beta, user_scale, T),
        "fc":   SimResult("FC",    alpha, beta, user_scale, T),
        "hist": SimResult("HIST",  alpha, beta, user_scale, T),
        "wq":   SimResult("WQ",    alpha, beta, user_scale, T),
    }

    def simulation_process(env, algo_name: str):
        """SimPy process: one step per time slot."""
        # Fresh state for this algorithm
        if algo_name == "ordc":
            zone_states = build_zone_states(nodes_df)
        elif algo_name == "fc":
            # FC uses a flat list of all nodes (no zone routing).
            # Paper Section V-B: "the above two strategies distribute
            # requests evenly to each node."
            all_nodes = [
                NodeState(
                    node_id  = int(row["node_id"]),
                    capacity = float(row["memory_gb"]) * 1024,
                )
                for _, row in nodes_df.iterrows()
            ]
            fc = FixedCaching(all_nodes, cost_lookup, service_sizes, alpha)
        elif algo_name == "hist":
            # HIST: same flat node list, even distribution
            all_nodes = [
                NodeState(
                    node_id  = int(row["node_id"]),
                    capacity = float(row["memory_gb"]) * 1024,
                )
                for _, row in nodes_df.iterrows()
            ]
            hist_algo = HistogramCaching(all_nodes, cost_lookup, service_sizes, alpha)
        elif algo_name == "wq":
            all_nodes = [
                NodeState(
                    node_id  = int(row["node_id"]),
                    capacity = float(row["memory_gb"]) * 1024,
                )
                for _, row in nodes_df.iterrows()
            ]
            wq_algo = WarmQueue(all_nodes, cost_lookup, service_sizes, alpha)

        res = results[algo_name]

        for t in range(T):
            yield env.timeout(1)   # advance one time slot

            # Both algorithms read from the same pre-generated request table
            requests = all_requests[t]

            if algo_name == "ordc":
                slot_result = ordc_step(
                    zone_states   = zone_states,
                    requests      = requests,
                    dist_results  = dist_results,
                    costs         = cost_lookup,
                    service_sizes = service_sizes,
                    latency       = latency_lookup,
                    alpha         = alpha,
                )
            else:
                flat_requests = {}
                for zone_reqs in requests.values():
                    for svc, cnt in zone_reqs.items():
                        flat_requests[svc] = flat_requests.get(svc, 0) + cnt
                if algo_name == "fc":
                    slot_result = fc.step(flat_requests)
                elif algo_name == "hist":
                    slot_result = hist_algo.step(flat_requests)
                else:
                    slot_result = wq_algo.step(flat_requests)

            res.warm_starts += slot_result.warm_starts
            res.cold_starts += slot_result.cold_starts

            res.total_cost    += slot_result.total
            res.instantiation += slot_result.instantiation_cost
            res.retention     += slot_result.retention_cost
            res.network       += slot_result.network_cost
            res.slot_costs.append(slot_result.total)

            if verbose and t % 100 == 0:
                print(f"    [{algo_name}] t={t:4d}  cost={slot_result.total:.2f}")

    # Run both algorithms sequentially in separate SimPy environments.
    # They share all_requests[] so the request sequence is identical.
    env = simpy.Environment()
    env.process(simulation_process(env, "ordc"))

    env2 = simpy.Environment()
    env2.process(simulation_process(env2, "fc"))

    env3 = simpy.Environment()
    env3.process(simulation_process(env3, "hist"))

    env4 = simpy.Environment()
    env4.process(simulation_process(env4, "wq"))

    env.run(until=T + 1)
    env2.run(until=T + 1)
    env3.run(until=T + 1)
    env4.run(until=T + 1)

    return [results["ordc"], results["fc"], results["hist"], results["wq"]]