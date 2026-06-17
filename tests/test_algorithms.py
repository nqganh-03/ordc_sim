"""
Unit tests for DIST, RDC, O-RDC, and FC baseline.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
from algorithms.dist import dist, DISTResult
from algorithms.rdc import NodeState, rdc_step
from algorithms.ordc import (
    ZoneState, ordc_step, build_zone_states,
    build_cost_lookup, build_latency_lookup,
)
from algorithms.baselines import FixedCaching


@pytest.fixture
def two_node_params():
    d     = np.array([400.0, 300.0])
    r     = np.array([0.04,  0.06])
    alpha = 1.0
    return d, r, alpha

@pytest.fixture
def five_node_params():
    cpu   = np.array([2.4, 2.7, 3.0, 3.3, 3.6])
    d     = 1000.0 * (2.4 / cpu)
    r     = 0.1   * (cpu / 2.4)
    alpha = 1.0
    return d, r, alpha

@pytest.fixture
def simple_costs():
    return {
        (0, 0): (400.0, 0.04), (0, 1): (200.0, 0.02),
        (1, 0): (355.0, 0.045),(1, 1): (177.0, 0.022),
        (2, 0): (320.0, 0.05), (2, 1): (160.0, 0.025),
    }

@pytest.fixture
def simple_sizes():
    return {0: 100.0, 1: 50.0}


class TestDIST:

    def test_returns_dist_result(self, two_node_params):
        d, r, alpha = two_node_params
        assert isinstance(dist(d, r, alpha), DISTResult)

    def test_weights_sum_to_one(self, two_node_params):
        d, r, alpha = two_node_params
        assert abs(dist(d, r, alpha).weights.sum() - 1.0) < 1e-6

    def test_weights_sum_to_one_five_nodes(self, five_node_params):
        d, r, alpha = five_node_params
        assert abs(dist(d, r, alpha).weights.sum() - 1.0) < 1e-6

    def test_breakpoints_monotone_decreasing(self, two_node_params):
        d, r, alpha = two_node_params
        bp = dist(d, r, alpha).breakpoints
        assert bp[0] >= bp[1] >= bp[2]

    def test_breakpoints_monotone_five_nodes(self, five_node_params):
        d, r, alpha = five_node_params
        bp = dist(d, r, alpha).breakpoints
        for i in range(len(bp) - 1):
            assert bp[i] >= bp[i+1] - 1e-9

    def test_last_breakpoint_is_zero(self, two_node_params):
        d, r, alpha = two_node_params
        assert dist(d, r, alpha).breakpoints[-1] == 0.0

    def test_first_breakpoint_is_b1(self, two_node_params):
        d, r, alpha = two_node_params
        result = dist(d, r, alpha)
        assert abs(result.breakpoints[0] - d[-1] / (alpha * r[0])) < 1e-6

    def test_theta_formula(self, two_node_params):
        d, r, alpha = two_node_params
        result = dist(d, r, alpha)
        np.testing.assert_allclose(result.theta, d / (alpha * r), rtol=1e-9)

    def test_x_star_nonnegative(self, five_node_params):
        d, r, alpha = five_node_params
        assert (dist(d, r, alpha).x_star >= 0).all()

    def test_x_star_within_breakpoints(self, five_node_params):
        d, r, alpha = five_node_params
        result = dist(d, r, alpha)
        for n in range(result.N):
            b_lo = result.breakpoints[n + 1]
            b_hi = result.breakpoints[n]
            assert result.x_star[n] >= b_lo - 1
            assert result.x_star[n] <= b_hi + 1

    def test_weights_positive(self, five_node_params):
        d, r, alpha = five_node_params
        assert (dist(d, r, alpha).weights >= 0).all()

    def test_different_alpha_changes_breakpoints(self, five_node_params):
        d, r, _ = five_node_params
        assert dist(d, r, alpha=2.0).breakpoints[0] < dist(d, r, alpha=0.5).breakpoints[0]

    def test_single_node(self):
        result = dist(np.array([400.0]), np.array([0.04]), alpha=1.0)
        assert abs(result.weights.sum() - 1.0) < 1e-6
        assert result.x_star[0] >= 0


class TestRDC:

    def _make_states(self, n=3, capacity_mb=20000):
        return [NodeState(node_id=i, capacity=capacity_mb) for i in range(n)]

    def _make_dist_results(self, simple_costs, alpha=1.0):
        results = {}
        for svc in [0, 1]:
            entries = sorted(
                [(nid, d, r) for (nid, s), (d, r) in simple_costs.items() if s == svc],
                key=lambda x: x[0]
            )
            d_arr = np.array([x[1] for x in entries])
            r_arr = np.array([x[2] for x in entries])
            results[svc] = dist(d_arr, r_arr, alpha)
        return results

    def test_returns_slot_result(self, simple_costs, simple_sizes):
        states = self._make_states()
        dr = self._make_dist_results(simple_costs)
        result = rdc_step(states, {0: 5}, dr, simple_costs, simple_sizes, alpha=1.0)
        assert result.instantiation_cost >= 0
        assert result.retention_cost >= 0

    def test_cold_start_incurs_cost(self, simple_costs, simple_sizes):
        states = self._make_states()
        dr = self._make_dist_results(simple_costs)
        result = rdc_step(states, {0: 3}, dr, simple_costs, simple_sizes, alpha=1.0)
        assert result.instantiation_cost > 0

    def test_warm_start_cheaper(self, simple_costs, simple_sizes):
        states = self._make_states()
        dr = self._make_dist_results(simple_costs)
        r1 = rdc_step(states, {0: 3}, dr, simple_costs, simple_sizes, alpha=1.0)
        r2 = rdc_step(states, {0: 3}, dr, simple_costs, simple_sizes, alpha=1.0)
        assert r2.instantiation_cost <= r1.instantiation_cost

    def test_no_requests_no_instantiation_cost(self, simple_costs, simple_sizes):
        states = self._make_states()
        dr = self._make_dist_results(simple_costs)
        result = rdc_step(states, {0: 0}, dr, simple_costs, simple_sizes, alpha=1.0)
        assert result.instantiation_cost == 0.0

    def test_containers_cached_after_step(self, simple_costs, simple_sizes):
        states = self._make_states()
        dr = self._make_dist_results(simple_costs)
        rdc_step(states, {0: 6}, dr, simple_costs, simple_sizes, alpha=1.0)
        assert sum(n.count_cached(0) for n in states) > 0


class TestFC:

    def _make_system(self, n=3, capacity_mb=20000):
        states = [NodeState(node_id=i, capacity=capacity_mb) for i in range(n)]
        costs  = {
            (0, 0): (400.0, 0.04),
            (1, 0): (355.0, 0.045),
            (2, 0): (320.0, 0.05),
        }
        sizes = {0: 100.0}
        return states, costs, sizes

    def test_fc_runs(self):
        states, costs, sizes = self._make_system()
        r = FixedCaching(states, costs, sizes, alpha=1.0).step({0: 5})
        assert r.total >= 0

    def test_fc_cold_start_first_slot(self):
        states, costs, sizes = self._make_system()
        r = FixedCaching(states, costs, sizes, alpha=1.0).step({0: 3})
        assert r.instantiation_cost > 0

    def test_fc_keep_alive_is_global_max(self):
        """
        FC keep-alive = max_n( d_k^n / (alpha * r_k^n) ) per service type.
        Paper: 'the maximum d_k^n/alpha*r_k^n as the Fixed Caching (FC)'.
        keep_alive is keyed by service type, not per node.
        """
        states, costs, sizes = self._make_system()
        alpha = 1.0
        fc = FixedCaching(states, costs, sizes, alpha=alpha)
        expected = max(d / (alpha * r) for (nid, svc), (d, r) in costs.items() if svc == 0)
        assert fc.keep_alive[0] == max(1, int(expected))

    def test_fc_warm_start_second_slot(self):
        states, costs, sizes = self._make_system()
        fc = FixedCaching(states, costs, sizes, alpha=1.0)
        r1 = fc.step({0: 3})
        r2 = fc.step({0: 3})
        assert r2.instantiation_cost <= r1.instantiation_cost


class TestIntegration:

    def test_full_pipeline_runs(self):
        import pandas as pd
        proc = Path(__file__).parent.parent / "data" / "processed"
        if not (proc / "nodes.csv").exists():
            pytest.skip("Processed data not found — run data_loader.py first")

        nodes_df    = pd.read_csv(proc / "nodes.csv")
        costs_df    = pd.read_csv(proc / "costs.csv")
        latency_df  = pd.read_csv(proc / "latency.csv")
        services_df = pd.read_csv(proc / "services.csv")

        zone_ids    = nodes_df["zone_id"].unique()[:3]
        nodes_small = nodes_df[nodes_df["zone_id"].isin(zone_ids)]
        svc_types   = list(range(5))
        costs_small = costs_df[
            costs_df["node_id"].isin(nodes_small["node_id"]) &
            costs_df["service_type"].isin(svc_types)
        ]

        alpha         = 1.0
        cost_lookup   = build_cost_lookup(costs_small)
        latency_lookup= build_latency_lookup(latency_df)
        service_sizes = dict(zip(services_df["service_type"], services_df["size_mb"]))

        dist_results = {}
        for svc in svc_types:
            svc_costs = (costs_small[costs_small["service_type"] == svc]
                         .sort_values("d_nk", ascending=False).reset_index(drop=True))
            dist_results[svc] = dist(svc_costs["d_nk"].values, svc_costs["r_nk"].values, alpha)

        zone_states = build_zone_states(nodes_small)
        total_cost = 0.0
        for t in range(5):
            requests = {
                int(zid): {svc: np.random.randint(0, 5) for svc in svc_types}
                for zid in zone_ids
            }
            total_cost += ordc_step(zone_states, requests, dist_results,
                                    cost_lookup, service_sizes, latency_lookup, alpha).total
        assert total_cost >= 0

    def test_ordc_cheaper_than_fc_over_time(self):
        rng   = np.random.default_rng(42)
        alpha = 1.0
        # 4 nodes across 2 zones: nodes 0,2 are slow (high d, low r),
        # nodes 1,3 are fast (low d, high r).  DIST must cover all 4 so
        # that nid_to_global lookup succeeds for every node in both zones.
        costs = {
            (0, 0): (400.0, 0.04), (1, 0): (300.0, 0.06),
            (2, 0): (400.0, 0.04), (3, 0): (300.0, 0.06),
        }
        # Build DIST over all 4 nodes (sorted by d descending: 0,2,1,3)
        d_all  = np.array([400.0, 400.0, 300.0, 300.0])
        r_all  = np.array([0.04,  0.04,  0.06,  0.06])
        nids   = np.array([0, 2, 1, 3])
        dr = dist(d_all, r_all, alpha, node_ids=nids)

        sizes   = {0: 100.0}
        latency = {(0,0):0.0,(0,1):0.3,(1,0):0.3,(1,1):0.0}
        dist_results = {0: dr}
        zone_states = [
            ZoneState(0, [NodeState(0, 20000), NodeState(1, 20000)]),
            ZoneState(1, [NodeState(2, 20000), NodeState(3, 20000)]),
        ]
        fc = FixedCaching([NodeState(i, 20000) for i in range(4)], costs, sizes, alpha=alpha)

        ordc_total = fc_total = 0.0
        for _ in range(200):
            req_ordc = {0: {0: int(rng.poisson(3))}, 1: {0: int(rng.poisson(3))}}
            req_fc   = {0: int(sum(v[0] for v in req_ordc.values()))}
            ordc_total += ordc_step(zone_states, req_ordc, dist_results,
                                    costs, sizes, latency, alpha).total
            fc_total   += fc.step(req_fc).total

        # O-RDC should be cheaper than FC (tightened from 2.0× to 1.0×)
        assert ordc_total < fc_total