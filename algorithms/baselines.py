"""
FC   — Fixed Caching.
       Paper: "denote the maximum d_k^n/alpha*r_k^n as the Fixed Caching (FC)
       for type-k request, respectively."
       → one global keep-alive duration per service type k,
         equal to max_n( d_k^n / (alpha * r_k^n) ).
"""
 
import numpy as np
from collections import deque
from typing import Dict, Tuple, List
from .rdc import NodeState, SlotResult
 
 
def _distribute_evenly(total: int, n_nodes: int) -> List[int]:
    base      = total // n_nodes
    remainder = total % n_nodes
    result    = [base] * n_nodes
    for i in range(remainder):
        result[i] += 1
    return result
 
 
def _serve_requests(
    node_states  : List[NodeState],
    svc_type     : int,
    assigned     : List[int],
    costs        : Dict[Tuple[int,int], Tuple[float,float]],
    service_sizes: Dict[int, float],
    alpha        : float,
) -> Tuple[float, float, int, int]:
    """Serve assigned[n] requests per node. Returns (instantiation_cost, retention_cost, cold_starts, warm_starts)."""
    inst_cost   = 0.0
    ret_cost    = 0.0
    cold_starts = 0
    warm_starts = 0
    sz_mb       = service_sizes[svc_type]

    # Snapshot pre-slot cached counts for retention (paper eq. 3):
    # retention is charged on containers cached at the START of the slot,
    # not including new containers added this slot via cold-start.
    pre_slot_cached = {n.node_id: n.count_cached(svc_type) for n in node_states}

    for n_idx, m_nk in enumerate(assigned):
        if m_nk == 0:
            continue
        node         = node_states[n_idx]
        d_nk, r_nk  = costs[(node.node_id, svc_type)]
        cached_count = node.count_cached(svc_type)
 
        warm_served  = min(cached_count, m_nk)
        cold_needed  = m_nk - warm_served
        warm_starts += warm_served
        cold_starts += cold_needed
 
        if warm_served > 0:
            ages = node.cache_age.get(svc_type, [])
            ages.sort(reverse=True)                      # oldest first
            for i in range(min(warm_served, len(ages))):
                ages[i] = 0
            node.cache_age[svc_type] = ages
 
        if cold_needed > 0:
            inst_cost += cold_needed * d_nk
            node.add_container(svc_type, sz_mb, cold_needed)
 
    for node in node_states:
        _, r_nk  = costs[(node.node_id, svc_type)]
        ret_cost += pre_slot_cached[node.node_id] * alpha * r_nk  # pre-slot count
 
    return inst_cost, ret_cost, cold_starts, warm_starts
 
 
# ── FC: Fixed Caching ─────────────────────────────────────────────────────────
 
class FixedCaching:
    """
    Cache every container for a fixed duration per service type.
 
    Paper Section V-B: "using the solution of classic ski-rental problem,
    we denote the maximum d_k^n/alpha*r_k^n as the Fixed Caching (FC)
    for type-k request, respectively."
 
    One global keep-alive per service type k = max_n( d_k^n / (alpha*r_k^n) ).
    All nodes use this same duration for service type k.
    """
 
    def __init__(
        self,
        node_states  : List[NodeState],
        costs        : Dict[Tuple[int,int], Tuple[float,float]],
        service_sizes: Dict[int, float],
        alpha        : float,
    ):
        self.node_states   = node_states
        self.costs         = costs
        self.service_sizes = service_sizes
        self.alpha         = alpha
        self.N             = len(node_states)
 
        # Global max d_k^n / (alpha * r_k^n) per service type k
        svc_types = set(svc for (_, svc) in costs.keys())
        self.keep_alive: Dict[int, int] = {}
        for svc in svc_types:
            max_duration = max(
                d / (alpha * r)
                for (nid, s), (d, r) in costs.items()
                if s == svc
            )
            self.keep_alive[svc] = max(1, int(max_duration))
 
    def step(self, requests: Dict[int, int]) -> SlotResult:
        result = SlotResult()
        # Iterate over ALL service types every slot — not just those with requests.
        # Services with zero requests still occupy cache space (retention cost) and
        # their containers must age (tick) and expire on schedule (keep_alive).
        for svc_type in self.keep_alive:
            total_requests = requests.get(svc_type, 0)

            if total_requests > 0:
                assigned  = _distribute_evenly(total_requests, self.N)
                inst, ret, cold, warm = _serve_requests(
                    self.node_states, svc_type, assigned,
                    self.costs, self.service_sizes, self.alpha,
                )
                result.instantiation_cost += inst
                result.retention_cost     += ret
                result.cold_starts        += cold
                result.warm_starts        += warm
            else:
                # No requests: charge retention for currently cached containers
                for node in self.node_states:
                    _, r_nk = self.costs[(node.node_id, svc_type)]
                    result.retention_cost += node.count_cached(svc_type) * self.alpha * r_nk

            ka = self.keep_alive[svc_type]
            for node in self.node_states:
                expired = node.count_expired(svc_type, ka)
                if expired > 0:
                    node.remove_containers(svc_type, self.service_sizes[svc_type], expired)
                node.tick(svc_type)
        return result

# ── HIST: Hybrid Histogram Policy ─────────────────────────────────────────────

class HistogramCaching:
    """
    HIST — Hybrid Histogram Policy
    Shahrad et al., "Serverless in the Wild", USENIX ATC 2020, Section 4.2.
    Cited as baseline [12] in Pan et al. INFOCOM 2022, Section V-B.

    Core idea: each service type maintains a range-limited histogram of its
    observed inter-arrival times (ITs).  The keep-alive window adapts per
    service based on the histogram's 99th-percentile IT, so popular services
    keep containers alive just long enough while infrequent services are not
    over-cached.

    Key parameters (following Shahrad et al.):
      hist_range_slots : maximum IT tracked (ITs beyond this are out-of-bounds).
                         Analogous to the 4-hour / 240-bin range in the paper.
                         We use slots instead of minutes; 200 slots comfortably
                         covers all ITs produced by our request generator.
      cv_threshold     : CV of histogram bin counts below this value means the
                         histogram is not representative → fall back to standard
                         keep-alive (= hist_range_slots).  Paper default: CV=2.
      min_samples      : minimum ITs observed before the histogram is used.
      head_pct         : pre-warming percentile (paper: 5th).  In our discrete
                         simulation there is no physical unload/reload so this
                         sets the minimum caching duration.
      tail_pct         : keep-alive percentile (paper: 99th).

    Unlike O-RDC, HIST is NOT retention-aware: its keep-alive is based purely
    on arrival patterns, not on alpha*r vs d tradeoffs.  Requests are
    distributed evenly across nodes (Pan et al. Section V-B).

    Retention is charged on pre-slot container counts (paper eq. 3).
    """

    def __init__(
        self,
        node_states      : List[NodeState],
        costs            : Dict[Tuple[int, int], Tuple[float, float]],
        service_sizes    : Dict[int, float],
        alpha            : float,
        hist_range_slots : int   = 200,
        cv_threshold     : float = 2.0,
        min_samples      : int   = 10,
        head_pct         : float = 5.0,
        tail_pct         : float = 99.0,
    ):
        self.node_states      = node_states
        self.costs            = costs
        self.service_sizes    = service_sizes
        self.alpha            = alpha
        self.N                = len(node_states)
        self.hist_range_slots = hist_range_slots
        self.cv_threshold     = cv_threshold
        self.min_samples      = min_samples
        self.head_pct         = head_pct
        self.tail_pct         = tail_pct

        self.svc_types = sorted(set(svc for (_, svc) in costs.keys()))

        # ── Per-service histogram state ───────────────────────────────────────
        # histograms[k][b] = number of times IT fell in bin b (1 slot per bin)
        self.histograms    : Dict[int, np.ndarray] = {
            svc: np.zeros(hist_range_slots, dtype=np.int32)
            for svc in self.svc_types
        }
        self.oob_counts    : Dict[int, int] = {svc: 0 for svc in self.svc_types}
        self.total_samples : Dict[int, int] = {svc: 0 for svc in self.svc_types}

        # Last slot a request arrived (to compute IT on next arrival)
        self.last_request_slot: Dict[int, int] = {}

        self.current_slot = 0

        # Fallback keep-alive = histogram range (Shahrad Section 4.2:
        # "standard keep-alive window = range of the histogram")
        self.fallback_keep_alive: Dict[int, int] = {
            svc: hist_range_slots for svc in self.svc_types
        }

    # ── Histogram helpers ─────────────────────────────────────────────────────

    def _record_arrival(self, svc_type: int):
        """Record a new IT when a request arrives for svc_type this slot."""
        last = self.last_request_slot.get(svc_type)
        if last is not None:
            it = self.current_slot - last
            if 0 <= it < self.hist_range_slots:
                self.histograms[svc_type][it] += 1
            else:
                self.oob_counts[svc_type] += 1
            self.total_samples[svc_type] += 1
        self.last_request_slot[svc_type] = self.current_slot

    def _percentile_from_hist(self, hist: np.ndarray, pct: float) -> int:
        """Slot index corresponding to the given percentile of the histogram."""
        total = int(hist.sum())
        if total == 0:
            return 0
        target = total * pct / 100.0
        cumsum = np.cumsum(hist)
        idx    = int(np.searchsorted(cumsum, target, side='left'))
        return max(0, min(idx, len(hist) - 1))

    def _get_keep_alive(self, svc_type: int) -> int:
        """
        Adaptive keep-alive for svc_type (Shahrad Section 4.2).

        1. If fewer than min_samples ITs observed → fallback.
        2. Compute CV of ALL histogram bins (including zeros).
           Low CV (flat distribution) → histogram not representative → fallback.
           High CV (peaked distribution) → use tail-percentile.
        3. Return 99th-percentile of IT distribution.
        """
        if self.total_samples[svc_type] < self.min_samples:
            return self.fallback_keep_alive[svc_type]

        hist     = self.histograms[svc_type]
        mean_val = hist.mean()
        if mean_val <= 0:
            return self.fallback_keep_alive[svc_type]

        # CV over ALL bins (Shahrad: peaked → high CV → use histogram)
        cv = hist.std() / mean_val
        if cv < self.cv_threshold:
            return self.fallback_keep_alive[svc_type]

        keep_alive = self._percentile_from_hist(hist, self.tail_pct)
        return max(1, keep_alive)

    # ── Main step ─────────────────────────────────────────────────────────────

    def step(self, requests: Dict[int, int]) -> SlotResult:
        result = SlotResult()

        for svc_type in self.svc_types:
            total_requests = requests.get(svc_type, 0)
            keep_alive     = self._get_keep_alive(svc_type)
            sz_mb          = self.service_sizes[svc_type]

            if total_requests > 0:
                # Update IT histogram before serving
                self._record_arrival(svc_type)

                # Even distribution — HIST does not optimise request routing
                assigned = _distribute_evenly(total_requests, self.N)
                inst, ret, cold, warm = _serve_requests(
                    self.node_states, svc_type, assigned,
                    self.costs, self.service_sizes, self.alpha,
                )
                result.instantiation_cost += inst
                result.retention_cost     += ret
                result.cold_starts        += cold
                result.warm_starts        += warm
            else:
                # No requests: charge retention on pre-slot container counts
                for node in self.node_states:
                    _, r_nk = self.costs[(node.node_id, svc_type)]
                    result.retention_cost += node.count_cached(svc_type) * self.alpha * r_nk

            # Expire containers older than keep_alive and tick ages
            for node in self.node_states:
                expired = node.count_expired(svc_type, keep_alive)
                if expired > 0:
                    node.remove_containers(svc_type, sz_mb, expired)
                node.tick(svc_type)

        self.current_slot += 1
        return result


# ── WQ: Warm Queue ────────────────────────────────────────────────────────────

class WarmQueue:
    """
    WQ — Warm Queue baseline.
    McGrath & Brenner, "Serverless Computing: Design, Implementation,
    and Performance", ICDCSW 2017.
    Cited as baseline [35] in Pan et al. INFOCOM 2022, Section V-B.

    Core idea: containers are cached in a FIFO queue per node. When a new
    container needs to be cached but memory is full, the oldest container
    across all service types is evicted (First In, First Out). There is NO
    time-based keep-alive — containers stay until evicted by newer ones.

    Pan et al.: "A warm queue, whose capacity equals the maximum number of
    requests, is designed to cache containers. When replacing cached containers,
    it uses the First In and First Out strategy. This is a retention-unaware
    caching strategy only considering how to replace containers."

    Key properties:
    - FIFO replacement when memory is full (NOT timeout-based like FC)
    - Retention-unaware: ignores alpha entirely for caching decisions
    - Capacity-limited: queue size bounded by node memory
    - Even request distribution across nodes

    Retention cost is still CHARGED (part of the objective function)
    even though WQ doesn't USE it for decisions.
    """

    def __init__(
        self,
        node_states   : List[NodeState],
        costs         : Dict[Tuple[int, int], Tuple[float, float]],
        service_sizes : Dict[int, float],
        alpha         : float,
    ):
        self.node_states   = node_states
        self.costs         = costs
        self.service_sizes = service_sizes
        self.alpha         = alpha
        self.N             = len(node_states)
        self.svc_types     = sorted(set(svc for (_, svc) in costs.keys()))

    # ── FIFO eviction ─────────────────────────────────────────────────────────

    def _fifo_evict(self, node: NodeState):
        """
        Evict the single oldest container on this node (across all service
        types). 'Oldest' = highest cache_age value = first in, first out.
        """
        max_age     = -1
        oldest_svc  = None
        for svc in self.svc_types:
            ages = node.cache_age.get(svc, [])
            if ages:
                svc_max = max(ages)
                if svc_max > max_age:
                    max_age    = svc_max
                    oldest_svc = svc
        if oldest_svc is not None:
            node.remove_containers(
                oldest_svc, self.service_sizes[oldest_svc], 1
            )

    # ── Main step ─────────────────────────────────────────────────────────────

    def step(self, requests: Dict[int, int]) -> SlotResult:
        result = SlotResult()

        for svc_type in self.svc_types:
            total_requests = requests.get(svc_type, 0)
            sz_mb          = self.service_sizes[svc_type]

            # Pre-slot snapshot for retention (paper eq. 3)
            pre_slot_cached = {
                n.node_id: n.count_cached(svc_type) for n in self.node_states
            }

            if total_requests > 0:
                assigned = _distribute_evenly(total_requests, self.N)

                for n_idx, m_nk in enumerate(assigned):
                    if m_nk == 0:
                        continue
                    node        = self.node_states[n_idx]
                    d_nk, r_nk = self.costs[(node.node_id, svc_type)]

                    cached_count = node.count_cached(svc_type)
                    warm_served  = min(cached_count, m_nk)
                    cold_needed  = m_nk - warm_served
                    result.warm_starts += warm_served
                    result.cold_starts += cold_needed

                    # Reset ages for warm-served (oldest first)
                    if warm_served > 0:
                        ages = node.cache_age.get(svc_type, [])
                        ages.sort(reverse=True)
                        for i in range(min(warm_served, len(ages))):
                            ages[i] = 0
                        node.cache_age[svc_type] = ages

                    # Cold starts: instantiate, FIFO-evict if memory full
                    if cold_needed > 0:
                        result.instantiation_cost += cold_needed * d_nk
                        for _ in range(cold_needed):
                            if node.available_capacity(sz_mb) <= 0:
                                self._fifo_evict(node)
                            if node.available_capacity(sz_mb) > 0:
                                node.add_container(svc_type, sz_mb, 1)

                # Retention on pre-slot counts
                for node in self.node_states:
                    _, r_nk = self.costs[(node.node_id, svc_type)]
                    result.retention_cost += pre_slot_cached[node.node_id] * self.alpha * r_nk
            else:
                # No requests: charge retention on current cached
                for node in self.node_states:
                    _, r_nk = self.costs[(node.node_id, svc_type)]
                    result.retention_cost += node.count_cached(svc_type) * self.alpha * r_nk

            # NO timeout expiration — containers only leave via FIFO eviction.
            # Tick ages so FIFO ordering is maintained.
            for node in self.node_states:
                node.tick(svc_type)

        return result