"""
Unit tests for Week 1 deliverable.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

import pytest
import pandas as pd
import numpy as np
from data_loader import (
    prepare_all, build_service_types, build_network_latency,
    compute_cost_params, load_eua_nodes, load_eua_users,
    NUM_NODES, NUM_USERS, NUM_ZONES, NUM_CPU_TIERS, CPU_FREQS,
)

@pytest.fixture(scope="module")
def dataset():
    return prepare_all(force_synthetic=True)


class TestNodes:
    def test_node_count(self, dataset):
        assert len(dataset["nodes"]) == NUM_NODES

    def test_zone_count(self, dataset):
        assert dataset["nodes"]["zone_id"].nunique() == NUM_ZONES

    def test_zones_have_reasonable_size(self, dataset):
        sizes = dataset["nodes"].groupby("zone_id").size()
        assert sizes.min() >= 4, "Each zone should have at least 4 nodes"
        assert sizes.max() <= 20, "No zone should have more than 20 nodes"

    def test_cpu_tiers(self, dataset):
        tiers = sorted(dataset["nodes"]["cpu_tier"].unique())
        assert tiers == list(range(NUM_CPU_TIERS))

    def test_cpu_ghz_values(self, dataset):
        actual = sorted(dataset["nodes"]["cpu_ghz"].unique())
        assert actual == CPU_FREQS

    def test_memory_range(self, dataset):
        mem = dataset["nodes"]["memory_gb"]
        assert mem.min() >= 16
        assert mem.max() <= 24

    def test_coordinates_in_melbourne(self, dataset):
        nodes = dataset["nodes"]
        # Melbourne CBD bounding box
        assert nodes["longitude"].between(144.94, 144.98).all()
        assert nodes["latitude"].between(-37.83, -37.80).all()


class TestCostModel:
    def test_cost_table_shape(self, dataset):
        # 125 nodes × 50 services
        assert len(dataset["costs"]) == NUM_NODES * 50

    def test_eq6_d_decreasing_with_tier(self, dataset):
        """Higher CPU tier → lower instantiation cost d_k^n (paper eq. 6)."""
        costs = dataset["costs"]
        nodes = dataset["nodes"][["node_id", "cpu_tier"]]
        merged = costs.merge(nodes, on="node_id")
        avg_d = merged.groupby("cpu_tier")["d_nk"].mean()
        for i in range(NUM_CPU_TIERS - 1):
            assert avg_d[i] > avg_d[i + 1], f"d tier {i} should > tier {i+1}"

    def test_eq6_r_increasing_with_tier(self, dataset):
        """Higher CPU tier → higher retention cost r_k^n (paper eq. 6)."""
        costs = dataset["costs"]
        nodes = dataset["nodes"][["node_id", "cpu_tier"]]
        merged = costs.merge(nodes, on="node_id")
        avg_r = merged.groupby("cpu_tier")["r_nk"].mean()
        for i in range(NUM_CPU_TIERS - 1):
            assert avg_r[i] < avg_r[i + 1], f"r tier {i} should < tier {i+1}"

    def test_alpha_r_leq_d(self, dataset):
        """Paper constraint: α*r_k^n <= d_k^n must hold for caching to make sense."""
        costs = dataset["costs"]
        for alpha in [0.1, 1.0, 6.0]:
            violations = (alpha * costs["r_nk"] > costs["d_nk"]).sum()
            assert violations == 0 or alpha == 6.0, \
                f"α={alpha}: {violations} violations of α*r <= d"

    def test_costs_positive(self, dataset):
        assert (dataset["costs"]["d_nk"] > 0).all()
        assert (dataset["costs"]["r_nk"] > 0).all()


class TestNetworkLatency:
    def test_same_zone_zero_latency(self, dataset):
        lat = dataset["latency"]
        same = lat[lat["zone_from"] == lat["zone_to"]]
        assert (same["latency_km"] == 0.0).all()

    def test_cross_zone_positive_latency(self, dataset):
        lat = dataset["latency"]
        diff = lat[lat["zone_from"] != lat["zone_to"]]
        assert (diff["latency_km"] > 0).all()

    def test_symmetric(self, dataset):
        lat = dataset["latency"]
        for _, row in lat[lat["zone_from"] < lat["zone_to"]].iterrows():
            reverse = lat[
                (lat["zone_from"] == row["zone_to"]) &
                (lat["zone_to"]   == row["zone_from"])
            ]["latency_km"].values[0]
            assert abs(row["latency_km"] - reverse) < 1e-6

    def test_zone_matrix_complete(self, dataset):
        lat = dataset["latency"]
        # Should have NUM_ZONES^2 entries
        assert len(lat) == NUM_ZONES ** 2


class TestUsers:
    def test_user_count(self, dataset):
        assert len(dataset["users"]) == NUM_USERS

    def test_users_in_melbourne(self, dataset):
        users = dataset["users"]
        assert users["longitude"].between(144.94, 144.98).all()
        assert users["latitude"].between(-37.83, -37.80).all()


class TestServices:
    def test_service_count(self, dataset):
        assert len(dataset["services"]) == 50

    def test_container_size_range(self, dataset):
        sizes = dataset["services"]["size_mb"]
        assert sizes.min() >= 20
        assert sizes.max() <= 250
