"""
algorithms/rdc.py
=================
Algorithm 2: Random Distribution & Caching (RDC)
from Pan et al., INFOCOM 2022, Section III-C.

RDC handles a SINGLE zone with multiple nodes and concurrent requests.
For each time slot it:
  1. Distributes λ_k requests to nodes proportionally to DIST weights
  2. Decides which containers to destroy based on x*_n caching duration

This is the building block that O-RDC calls per-zone.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple
from .dist import dist, DISTResult


@dataclass
class NodeState:
    """
    Runtime state for one node across all service types.

    cached[k]        : number of cached containers of type k
    cache_age[k][i]  : how many slots container i of type k has been cached
                       since it last served a request
    """
    node_id   : int
    capacity  : float            # memory capacity in MB
    used_mb   : float = 0.0
    cached    : Dict[int, int]   = field(default_factory=dict)
    cache_age : Dict[int, list]  = field(default_factory=dict)

    def available_capacity(self, container_size_mb: float) -> int:
        """How many more containers of this size can fit."""
        return max(0, int((self.capacity - self.used_mb) / container_size_mb))

    def add_container(self, service_type: int, container_size_mb: float, count: int = 1):
        self.cached[service_type]    = self.cached.get(service_type, 0) + count
        self.cache_age[service_type] = self.cache_age.get(service_type, []) + [0] * count
        self.used_mb += container_size_mb * count

    def remove_containers(self, service_type: int, container_size_mb: float, count: int):
        """Remove `count` containers of service_type (oldest first)."""
        current = self.cached.get(service_type, 0)
        count   = min(count, current)
        if count <= 0:
            return
        self.cached[service_type]    = current - count
        ages = self.cache_age.get(service_type, [])
        ages.sort(reverse=True)                         # oldest (largest age) first
        self.cache_age[service_type] = ages[count:]
        self.used_mb -= container_size_mb * count
        self.used_mb  = max(0.0, self.used_mb)

    def tick(self, service_type: int):
        """Increment cache age for all containers of service_type by 1 slot."""
        if service_type in self.cache_age:
            self.cache_age[service_type] = [a + 1 for a in self.cache_age[service_type]]

    def count_cached(self, service_type: int) -> int:
        return self.cached.get(service_type, 0)

    def count_expired(self, service_type: int, x_star: int) -> int:
        """Containers cached longer than x*_n slots (should be destroyed)."""
        ages = self.cache_age.get(service_type, [])
        return sum(1 for a in ages if a > x_star)


@dataclass
class SlotResult:
    """Cost breakdown for one time slot."""
    instantiation_cost : float = 0.0
    retention_cost     : float = 0.0
    network_cost       : float = 0.0
    cold_starts        : int   = 0
    warm_starts        : int   = 0

    @property
    def total(self) -> float:
        return self.instantiation_cost + self.retention_cost + self.network_cost


def rdc_step(
    node_states   : list,          # list[NodeState] for nodes in this zone
    requests      : Dict[int, int],# {service_type: count} arriving this slot
    dist_results  : Dict[int, DISTResult],  # precomputed DIST per service type
    costs         : Dict[Tuple[int,int], Tuple[float,float]], # (node,svc)->(d,r)
    service_sizes : Dict[int, float],  # service_type -> container size MB
    alpha         : float,
) -> SlotResult:
    """
    Execute one time slot of RDC for a single zone.

    Parameters
    ----------
    node_states   : mutable list of NodeState objects (modified in-place)
    requests      : {service_type: number_of_requests} for this slot
    dist_results  : precomputed DIST output per service type (call once, reuse)
    costs         : (node_id, service_type) -> (d_nk, r_nk)
    service_sizes : service_type -> container size in MB
    alpha         : cost weight parameter

    Returns
    -------
    SlotResult with instantiation and retention costs for this slot.
    """
    result = SlotResult()
    N      = len(node_states)

    for svc_type, total_requests in requests.items():
        if total_requests == 0:
            continue

        dr    = dist_results[svc_type]
        sz_mb = service_sizes[svc_type]

        # ── Build zone-local weights from global DIST using node_id lookup ────
        # Paper Algorithm 3 line 8: m_k^n = λ_k * ∫_{b_{n+1}}^{b_n} p*_n(x)dx
        # for n ∈ N_z (zone nodes only), then renormalise within zone so that
        # the zone's requests are fully distributed among its own nodes.
        nid_to_global = {int(nid): i for i, nid in enumerate(dr.node_ids)}
        zone_weights  = np.array([
            dr.weights[nid_to_global[n.node_id]]
            if n.node_id in nid_to_global else 0.0
            for n in node_states
        ])
        w_sum = zone_weights.sum()
        if w_sum > 1e-12:
            zone_weights = zone_weights / w_sum   # renormalise to zone
        else:
            zone_weights = np.ones(N) / N

        assigned  = np.floor(zone_weights * total_requests).astype(int)
        remainder = total_requests - assigned.sum()
        if remainder > 0:
            fractions = zone_weights * total_requests - assigned
            top_nodes = np.argsort(fractions)[::-1][:remainder]
            assigned[top_nodes] += 1

        for n_idx, m_nk in enumerate(assigned):
            if m_nk == 0:
                continue

            node  = node_states[n_idx]
            d_nk, r_nk = costs[(node.node_id, svc_type)]
            g_idx      = nid_to_global.get(node.node_id, 0)
            x_star_n   = int(dr.x_star[g_idx])

            cached_count = node.count_cached(svc_type)

            # ── Warm starts: use cached containers ────────────────────────────
            warm_served  = min(cached_count, m_nk)
            cold_needed  = m_nk - warm_served
            result.warm_starts += warm_served
            result.cold_starts += cold_needed

            # Reset cache age for served containers (they just handled a request).
            # Serve oldest first (highest priority per paper Section III-B).
            if warm_served > 0:
                ages = node.cache_age.get(svc_type, [])
                ages.sort(reverse=True)                  # oldest first
                for i in range(warm_served):
                    if i < len(ages):
                        ages[i] = 0
                node.cache_age[svc_type] = ages

            # ── Cold starts: instantiate new containers ───────────────────────
            if cold_needed > 0:
                result.instantiation_cost += cold_needed * d_nk
                # Evict the most-idle containers across all service types to
                # make room if necessary, then cache as many as capacity allows.
                can_fit = node.available_capacity(sz_mb)
                to_cache = min(cold_needed, can_fit)
                if to_cache < cold_needed:
                    # Try to free space by evicting the most-idle containers
                    # from other service types (LRU-style across types)
                    needed = cold_needed - to_cache
                    all_svcs = [s for s in node.cached if s != svc_type and node.cached[s] > 0]
                    all_svcs.sort(
                        key=lambda s: max(node.cache_age.get(s, [0])), reverse=True
                    )
                    for s in all_svcs:
                        if needed <= 0:
                            break
                        evict = min(needed, node.cached[s])
                        node.remove_containers(s, service_sizes[s], evict)
                        needed -= evict
                    to_cache = min(cold_needed, node.available_capacity(sz_mb))
                if to_cache > 0:
                    node.add_container(svc_type, sz_mb, to_cache)

            # NOTE: expiry (destroying containers cached longer than x*_n) is
            # intentionally NOT done here.  ordc_step's per-slot cleanup loop
            # handles expiry, retention charging, and tick for every node in
            # every zone after all requests have been served, ensuring each
            # container is expired at most once per slot.

    return result