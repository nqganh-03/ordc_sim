"""
Zone Edge Service — simulates all edge nodes within a single zone.

Each zone container receives its ZONE_ID from an environment variable
and manages its nodes' container caches. On each slot:
  1. Coordinator sends request assignments (which node, which service, how many)
  2. Zone processes warm/cold starts, tracks costs
  3. Coordinator calls /tick to age containers and handle expiry
"""

import os, json, time
from collections import defaultdict
from typing import Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Zone Edge Service")

# ── Zone Configuration ────────────────────────────────────────────────────────

ZONE_ID = int(os.environ.get("ZONE_ID", "0"))

# Node state: loaded from /data/nodes.csv at startup
NODES: Dict[int, dict] = {}           # node_id → {cpu_ghz, memory_gb, capacity_mb}
COSTS: Dict[str, tuple] = {}          # "node_id:svc_type" → (d_nk, r_nk)
SERVICE_SIZES: Dict[int, float] = {}  # svc_type → size_mb

# Container cache per node
# cache[node_id][svc_type] = list of ages (each age = slots since last use)
cache: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
used_mb: Dict[int, float] = defaultdict(float)  # node_id → MB used

slot_counter = 0


# ── Models ────────────────────────────────────────────────────────────────────

class NodeRequest(BaseModel):
    node_id: int
    service_type: int
    count: int

class SlotRequest(BaseModel):
    slot: int
    assignments: List[NodeRequest]
    alpha: float = 1.0

class TickRequest(BaseModel):
    slot: int
    alpha: float = 1.0
    keep_alive: Optional[Dict[str, int]] = None  # "svc_type" → keep_alive slots (FC only)


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def load_data():
    global NODES, COSTS, SERVICE_SIZES

    import csv

    # Load nodes for this zone
    with open("/data/nodes.csv") as f:
        for row in csv.DictReader(f):
            if int(row["zone_id"]) == ZONE_ID:
                nid = int(row["node_id"])
                NODES[nid] = {
                    "cpu_ghz": float(row["cpu_ghz"]),
                    "memory_gb": float(row["memory_gb"]),
                    "capacity_mb": float(row["memory_gb"]) * 1024,
                }

    # Load costs for this zone's nodes
    with open("/data/costs.csv") as f:
        for row in csv.DictReader(f):
            nid = int(row["node_id"])
            if nid in NODES:
                svc = int(row["service_type"])
                COSTS[f"{nid}:{svc}"] = (float(row["d_nk"]), float(row["r_nk"]))

    # Load service sizes
    with open("/data/services.csv") as f:
        for row in csv.DictReader(f):
            SERVICE_SIZES[int(row["service_type"])] = float(row["size_mb"])

    print(f"[Zone {ZONE_ID}] Loaded {len(NODES)} nodes, "
          f"{len(COSTS)} cost entries, {len(SERVICE_SIZES)} services")


# ── Helpers ───────────────────────────────────────────────────────────────────

def count_cached(node_id: int, svc_type: int) -> int:
    return len(cache[node_id][svc_type])

def available_capacity(node_id: int, size_mb: float) -> int:
    cap = NODES[node_id]["capacity_mb"]
    return max(0, int((cap - used_mb[node_id]) / size_mb))


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/process_slot")
def process_slot(req: SlotRequest):
    """Process a batch of request assignments for one time slot."""
    global slot_counter
    slot_counter = req.slot
    alpha = req.alpha

    warm_starts = 0
    cold_starts = 0
    instantiation_cost = 0.0
    retention_cost = 0.0
    details = []

    # Snapshot pre-slot cached counts for retention calculation
    pre_slot = {}
    for nid in NODES:
        pre_slot[nid] = {}
        for svc in SERVICE_SIZES:
            pre_slot[nid][svc] = count_cached(nid, svc)

    for assign in req.assignments:
        nid = assign.node_id
        svc = assign.service_type
        m = assign.count
        if nid not in NODES or m <= 0:
            continue

        key = f"{nid}:{svc}"
        d_nk, r_nk = COSTS.get(key, (0, 0))
        sz = SERVICE_SIZES.get(svc, 100)

        # Warm starts from cache
        cached = count_cached(nid, svc)
        warm = min(cached, m)
        cold = m - warm
        warm_starts += warm
        cold_starts += cold

        # Reset ages for warm-served containers (oldest first)
        if warm > 0:
            ages = cache[nid][svc]
            ages.sort(reverse=True)
            for i in range(min(warm, len(ages))):
                ages[i] = 0

        # Cold starts: instantiate new containers
        if cold > 0:
            instantiation_cost += cold * d_nk
            for _ in range(cold):
                if available_capacity(nid, sz) > 0:
                    cache[nid][svc].append(0)
                    used_mb[nid] += sz

        details.append({
            "node_id": nid, "service_type": svc,
            "warm": warm, "cold": cold,
            "inst_cost": cold * d_nk,
        })

    # Retention cost on pre-slot cached containers
    for nid in NODES:
        for svc in SERVICE_SIZES:
            count = pre_slot[nid][svc]
            if count > 0:
                key = f"{nid}:{svc}"
                _, r_nk = COSTS.get(key, (0, 0))
                retention_cost += count * alpha * r_nk

    return {
        "zone_id": ZONE_ID,
        "slot": req.slot,
        "warm_starts": warm_starts,
        "cold_starts": cold_starts,
        "instantiation_cost": instantiation_cost,
        "retention_cost": retention_cost,
        "details": details,
    }


@app.post("/tick")
def tick(req: TickRequest):
    """Advance one time slot: age all containers, optionally expire by keep-alive."""
    expired = 0
    for nid in NODES:
        for svc in list(cache[nid].keys()):
            # Age all containers
            cache[nid][svc] = [a + 1 for a in cache[nid][svc]]

            # If FC keep-alive is provided, expire containers exceeding it
            if req.keep_alive:
                ka = req.keep_alive.get(str(svc), 9999)
                sz = SERVICE_SIZES.get(svc, 100)
                before = len(cache[nid][svc])
                cache[nid][svc] = [a for a in cache[nid][svc] if a <= ka]
                removed = before - len(cache[nid][svc])
                expired += removed
                used_mb[nid] -= removed * sz

            # Clean up empty entries
            if not cache[nid][svc]:
                del cache[nid][svc]

    return {"zone_id": ZONE_ID, "expired": expired}


@app.get("/state")
def get_state():
    """Return current cache state for monitoring."""
    state = {}
    for nid in NODES:
        cached_svcs = {str(svc): len(ages) for svc, ages in cache[nid].items() if ages}
        if cached_svcs:
            state[str(nid)] = {
                "cached": cached_svcs,
                "used_mb": round(used_mb[nid], 1),
                "capacity_mb": NODES[nid]["capacity_mb"],
            }
    return {"zone_id": ZONE_ID, "slot": slot_counter, "nodes": state}


@app.post("/reset")
def reset():
    """Clear all caches (between algorithm runs)."""
    cache.clear()
    used_mb.clear()
    return {"zone_id": ZONE_ID, "status": "reset"}


@app.get("/health")
def health():
    return {"zone_id": ZONE_ID, "nodes": len(NODES), "status": "ok"}
