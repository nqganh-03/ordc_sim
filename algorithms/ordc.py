"""
algorithms/ordc.py
==================
Algorithm 3: Opportunistic RDC (O-RDC)
from Pan et al., INFOCOM 2022, Section IV.

Extends RDC to the general case with:
  - Multiple geographical zones
  - Resource capacity constraints per node
  - Opportunistic cross-zone request forwarding

Key decision rule (Section IV):
  If zone z has enough cached containers → distribute locally via RDC weights
  If zone z is short → forward excess requests to neighbour zones where
    network_latency(z, z') < min(d_k^n) in zone z
  If still short after neighbours → cold-start locally (pay instantiation cost)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from .dist import dist, DISTResult
from .rdc import NodeState, SlotResult, rdc_step


@dataclass
class ZoneState:
    zone_id    : int
    node_states: List[NodeState]

    def total_cached(self, svc_type: int) -> int:
        return sum(n.count_cached(svc_type) for n in self.node_states)

    def total_capacity_mb(self) -> float:
        return sum(n.capacity for n in self.node_states)

    def min_instantiation_cost(self, svc_type: int,
                                costs: Dict[Tuple[int,int], Tuple[float,float]]) -> float:
        vals = [costs[(n.node_id, svc_type)][0] for n in self.node_states]
        return min(vals) if vals else float("inf")


def ordc_step(
    zone_states   : List[ZoneState],
    requests      : Dict[int, Dict[int, int]],  # {zone_id: {svc_type: count}}
    dist_results  : Dict[int, DISTResult],
    costs         : Dict[Tuple[int,int], Tuple[float,float]],
    service_sizes : Dict[int, float],
    latency       : Dict[Tuple[int,int], float],  # (zone_from, zone_to) -> ms
    alpha         : float,
) -> SlotResult:
    """
    Execute one time slot of O-RDC across all zones.

    Parameters
    ----------
    zone_states  : list of ZoneState (modified in-place)
    requests     : {zone_id: {service_type: count}} — requests generated this slot
    dist_results : precomputed DIST per service type
    costs        : (node_id, svc_type) -> (d_nk, r_nk)
    service_sizes: svc_type -> container size MB
    latency      : (zone_from, zone_to) -> network latency in ms (0 if same zone)
    alpha        : cost weight

    Returns
    -------
    SlotResult aggregated across all zones.
    """
    total_result = SlotResult()
    zone_map     = {z.zone_id: z for z in zone_states}
    all_svc_types = list(dist_results.keys())

    for svc_type in all_svc_types:
        dr     = dist_results[svc_type]
        sz_mb  = service_sizes[svc_type]
        nid_to_global = {int(nid): i for i, nid in enumerate(dr.node_ids)}

        # Snapshot cached counts at START of slot (before any requests served).
        # Paper eq.(3): retention is charged on a_k,t^n — containers cached at
        # the BEGINNING of slot t — so newly cold-started containers this slot
        # should not incur retention until the next slot.
        pre_slot_cached = {
            node.node_id: node.count_cached(svc_type)
            for zone in zone_states
            for node in zone.node_states
        }

        for zone in zone_states:
            zid            = zone.zone_id
            zone_requests  = requests.get(zid, {}).get(svc_type, 0)
            if zone_requests == 0:
                continue

            zone_cached = zone.total_cached(svc_type)
            min_d       = zone.min_instantiation_cost(svc_type, costs)

            # ── Case 1: enough cached containers locally (Algorithm 3 line 6) ─
            if zone_requests <= zone_cached:
                local_result = rdc_step(
                    node_states   = zone.node_states,
                    requests      = {svc_type: zone_requests},
                    dist_results  = dist_results,
                    costs         = costs,
                    service_sizes = service_sizes,
                    alpha         = alpha,
                )
                total_result.instantiation_cost += local_result.instantiation_cost
                total_result.cold_starts        += local_result.cold_starts
                total_result.warm_starts        += local_result.warm_starts

            # ── Case 2: not enough cached locally — opportunistic forwarding ──
            else:
                remaining = zone_requests

                # First: use all local cached containers (warm-only greedy)
                if zone_cached > 0:
                    warm = _serve_warm_from_cache(zone.node_states, svc_type, zone_cached)
                    total_result.warm_starts += warm
                    remaining -= warm

                # Then: forward to neighbour zones (Algorithm 3 lines 11-14)
                # Condition: network latency (ms) < min instantiation cost in current zone
                neighbour_zones = _get_sorted_neighbours(zid, zone_map, latency, min_d)

                for neighbour_zid, net_latency in neighbour_zones:
                    if remaining <= 0:
                        break

                    neighbour        = zone_map[neighbour_zid]
                    neighbour_cached = neighbour.total_cached(svc_type)
                    can_forward      = min(remaining, neighbour_cached)

                    if can_forward > 0:
                        # Serve forwarded requests warm-only from neighbour cache
                        served = _serve_warm_from_cache(
                            neighbour.node_states, svc_type, can_forward
                        )
                        total_result.warm_starts  += served
                        total_result.network_cost += served * net_latency
                        remaining -= served

                # Finally: cold-start remaining in current zone (Algorithm 3 lines 15-17)
                # Fix: _serve_warm_from_cache resets container ages to 0 but does NOT
                # decrement node.cached counts.  If we call rdc_step directly here it
                # would see cached_count > 0 and warm-serve the same containers a
                # second time within the same slot (one container, one request per slot).
                # Solution: temporarily zero out the cached counts so rdc_step treats
                # every remaining request as a cold-start, then restore the counts
                # (containers stay alive for future slots).
                if remaining > 0:
                    # Save and clear cached counts for this service type
                    saved_cached = {}
                    saved_ages   = {}
                    for node in zone.node_states:
                        saved_cached[node.node_id] = node.cached.get(svc_type, 0)
                        saved_ages[node.node_id]   = list(node.cache_age.get(svc_type, []))
                        node.cached[svc_type]    = 0
                        node.cache_age[svc_type] = []

                    cold_result = rdc_step(
                        node_states   = zone.node_states,
                        requests      = {svc_type: remaining},
                        dist_results  = dist_results,
                        costs         = costs,
                        service_sizes = service_sizes,
                        alpha         = alpha,
                    )
                    total_result.instantiation_cost += cold_result.instantiation_cost
                    total_result.cold_starts        += cold_result.cold_starts
                    total_result.warm_starts        += cold_result.warm_starts

                    # Restore the warm-served containers (still alive, age already=0)
                    # and merge with any newly cached containers added by rdc_step
                    for node in zone.node_states:
                        new_cached = node.cached.get(svc_type, 0)
                        new_ages   = list(node.cache_age.get(svc_type, []))
                        node.cached[svc_type]    = saved_cached[node.node_id] + new_cached
                        node.cache_age[svc_type] = saved_ages[node.node_id]  + new_ages

        # ── Expiry + retention + tick: for ALL nodes every slot ───────────────
        # Expiry must run for every node every slot so that containers cached
        # longer than x*_n are destroyed even on slots with no requests.
        for zone in zone_states:
            for node in zone.node_states:
                _, r_nk  = costs[(node.node_id, svc_type)]
                # Explicit lookup — every node must appear in the DIST result.
                # A KeyError here means _build_dist_results() was not called
                # with the full node set, which is a setup bug not a runtime
                # edge-case we should silently paper over.
                if node.node_id not in nid_to_global:
                    raise KeyError(
                        f"node_id {node.node_id} missing from DIST result for "
                        f"svc_type={svc_type}. Ensure _build_dist_results() "
                        f"includes all nodes in costs_df."
                    )
                g_idx    = nid_to_global[node.node_id]
                x_star_n = int(dr.x_star[g_idx])
                # Expire before retention so expired containers are not charged
                expired  = node.count_expired(svc_type, x_star_n)
                if expired > 0:
                    node.remove_containers(svc_type, sz_mb, expired)
                # Use pre-slot count for retention (paper eq. 3)
                total_result.retention_cost += pre_slot_cached[node.node_id] * alpha * r_nk
                node.tick(svc_type)

    return total_result


def _serve_warm_from_cache(
    node_states: List[NodeState],
    svc_type   : int,
    n_requests : int,
) -> int:
    """
    Serve up to n_requests from cached containers (warm only, no cold-starts).
    Serves oldest containers first (reset their age to 0).
    Returns the number of requests actually served.
    """
    served = 0
    for node in node_states:
        if served >= n_requests:
            break
        node_cached = node.count_cached(svc_type)
        if node_cached == 0:
            continue
        to_serve = min(node_cached, n_requests - served)
        ages = node.cache_age.get(svc_type, [])
        ages.sort(reverse=True)          # oldest first
        for i in range(to_serve):
            if i < len(ages):
                ages[i] = 0
        node.cache_age[svc_type] = ages
        served += to_serve
    return served


def _get_sorted_neighbours(
    zid      : int,
    zone_map : Dict[int, ZoneState],
    latency  : Dict[Tuple[int,int], float],
    min_d    : float,
) -> List[Tuple[int, float]]:
    """
    Return neighbour zones sorted by latency, filtered to those where
    latency(z, z') < min_d (paper Section IV condition).
    """
    neighbours = []
    for other_zid in zone_map:
        if other_zid == zid:
            continue
        net_lat = latency.get((zid, other_zid), float("inf"))
        if net_lat < min_d:
            neighbours.append((other_zid, net_lat))
    neighbours.sort(key=lambda x: x[1])   # closest first
    return neighbours


# ── Convenience: build zone states from processed data ───────────────────────

def build_zone_states(nodes_df, memory_scale: float = 1.0) -> List[ZoneState]:
    """
    Build ZoneState list from the nodes DataFrame produced by data_loader.

    Parameters
    ----------
    nodes_df     : DataFrame with node_id, zone_id, memory_gb columns
    memory_scale : multiply memory by this factor (e.g. 0.1 for stress test)
    """
    import pandas as pd
    zone_states = []
    for zid, group in nodes_df.groupby("zone_id"):
        node_states = []
        for _, row in group.iterrows():
            ns = NodeState(
                node_id  = int(row["node_id"]),
                capacity = float(row["memory_gb"]) * 1024 * memory_scale,  # GB -> MB
            )
            node_states.append(ns)
        zone_states.append(ZoneState(zone_id=int(zid), node_states=node_states))
    return zone_states


def build_cost_lookup(costs_df) -> Dict[Tuple[int,int], Tuple[float,float]]:
    """Build fast (node_id, service_type) -> (d_nk, r_nk) dict."""
    return {
        (int(row["node_id"]), int(row["service_type"])): (float(row["d_nk"]), float(row["r_nk"]))
        for _, row in costs_df.iterrows()
    }


LATENCY_MS_PER_KM = 10.0  # convert haversine km to ms (edge LTE proxy)

def build_latency_lookup(latency_df) -> Dict[Tuple[int,int], float]:
    """Build fast (zone_from, zone_to) -> latency_ms dict."""
    return {
        (int(row["zone_from"]), int(row["zone_to"])): float(row["latency_km"]) * LATENCY_MS_PER_KM
        for _, row in latency_df.iterrows()
    }