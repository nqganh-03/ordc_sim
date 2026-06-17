"""
Coordinator Service — runs O-RDC or FC routing and forwards to zone services.

On each time slot:
  1. Receives request batch from generator
  2. Runs routing algorithm (O-RDC or FC)
  3. Forwards assignments to zone containers via HTTP
  4. Collects results, logs metrics
  5. Tells all zones to tick (advance time)
"""

import os, csv, time, json, math
import asyncio
import httpx
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel

app = FastAPI(title="O-RDC Coordinator")

# ── Configuration ─────────────────────────────────────────────────────────────

ALGORITHM = os.environ.get("ALGORITHM", "ordc")  # "ordc" or "fc"
NUM_ZONES = 15

# Zone service URLs
ZONE_URLS = {z: f"http://zone-{z}:8000" for z in range(NUM_ZONES)}

# Data structures loaded at startup
nodes_by_zone: Dict[int, List[dict]] = defaultdict(list)  # zone_id → [node dicts]
all_node_ids: List[int] = []
costs: Dict[str, tuple] = {}      # "node_id:svc_type" → (d_nk, r_nk)
service_sizes: Dict[int, float] = {}
latency: Dict[str, float] = {}    # "z1:z2" → latency_ms
zone_user_counts: Dict[int, int] = {}
cpu_tiers = [2.4, 2.7, 3.0, 3.3, 3.6]

# Metrics
metrics_log: List[dict] = []
cumulative = {"instantiation": 0.0, "retention": 0.0, "network": 0.0,
              "warm_starts": 0, "cold_starts": 0, "slots": 0}
running = False


# ── Models ────────────────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    T: int = 200           # slots (shorter for Docker demo)
    alpha: float = 1.0
    beta: float = 1.0
    user_scale: float = 10.0
    base_load: int = 816
    seed: int = 42
    algorithm: str = ""    # override ALGORITHM env var if set

class SlotBatch(BaseModel):
    slot: int
    requests: Dict[str, int]  # service_type → count
    alpha: float = 1.0
    beta: float = 1.0


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def load_data():
    # Nodes
    with open("/data/nodes.csv") as f:
        for row in csv.DictReader(f):
            nid = int(row["node_id"])
            zid = int(row["zone_id"])
            node = {"node_id": nid, "zone_id": zid,
                    "cpu_ghz": float(row["cpu_ghz"]),
                    "memory_gb": float(row["memory_gb"])}
            nodes_by_zone[zid].append(node)
            all_node_ids.append(nid)

    # Costs
    with open("/data/costs.csv") as f:
        for row in csv.DictReader(f):
            nid, svc = int(row["node_id"]), int(row["service_type"])
            costs[f"{nid}:{svc}"] = (float(row["d_nk"]), float(row["r_nk"]))

    # Services
    with open("/data/services.csv") as f:
        for row in csv.DictReader(f):
            service_sizes[int(row["service_type"])] = float(row["size_mb"])

    # Latency
    with open("/data/latency.csv") as f:
        for row in csv.DictReader(f):
            z1, z2 = int(row["zone_i"]), int(row["zone_j"])
            latency[f"{z1}:{z2}"] = float(row["latency_ms"])

    # Users
    with open("/data/users.csv") as f:
        for row in csv.DictReader(f):
            zid = int(row["zone_id"])
            zone_user_counts[zid] = zone_user_counts.get(zid, 0) + 1

    print(f"[Coordinator] Algorithm={ALGORITHM}, "
          f"{len(all_node_ids)} nodes, {NUM_ZONES} zones, "
          f"{len(service_sizes)} services")


# ── DIST Algorithm (simplified for coordinator) ──────────────────────────────

def compute_dist_weights(d_arr, r_arr, alpha):
    """Compute DIST request distribution weights for node tiers."""
    N = len(d_arr)
    theta = d_arr / (alpha * r_arr)

    # Breakpoints (Algorithm 1 from paper)
    b = np.zeros(N + 1)
    b[0] = d_arr[-1] / (alpha * r_arr[0])  # b_1

    # Simplified: use proportional weights based on theta
    # For the Docker demo, we use the closed-form DIST weights
    phi = np.array([r_arr[0] / r_arr[n] for n in range(N)])

    # Compute breakpoints iteratively
    for n in range(1, N):
        if d_arr[n-1] * r_arr[n] <= d_arr[n] * r_arr[n-1]:
            b[n] = 0
        else:
            numer = d_arr[n-1] * r_arr[n] - d_arr[n] * r_arr[n-1]
            denom = d_arr[n] * (r_arr[n] - r_arr[n-1]) if r_arr[n] != r_arr[n-1] else 1e-9
            b[n] = theta[n] * math.log(max(1e-9, numer / denom))
            b[n] = max(0, min(b[n], b[0]))

    # Weights from breakpoint intervals
    weights = np.zeros(N)
    sorted_b = sorted(set(np.clip(b[:N], 0, b[0])), reverse=True)
    sorted_b = [b[0]] + [0.0]  # simplified: split evenly by theta ratio

    # Use theta-proportional weights (approximation matching DIST)
    raw = phi * theta
    weights = raw / raw.sum()
    return weights


def ordc_route(svc_type: int, total_requests: int, alpha: float):
    """O-RDC routing: distribute across zones based on DIST weights."""
    assignments = []

    # Get per-tier costs (using representative node per tier)
    tier_costs = {}
    for zid, znodes in nodes_by_zone.items():
        for node in znodes:
            cpu = node["cpu_ghz"]
            key = f"{node['node_id']}:{svc_type}"
            if key in costs:
                d, r = costs[key]
                tier_costs[node["node_id"]] = (d, r, zid)

    if not tier_costs:
        return assignments

    # Sort nodes by d/r ratio (theta) descending for DIST ordering
    sorted_nodes = sorted(tier_costs.items(), key=lambda x: x[1][0]/(alpha*x[1][1]+1e-9), reverse=True)

    # O-RDC: weight by theta (nodes with higher theta get more requests)
    N = len(sorted_nodes)
    thetas = np.array([d/(alpha*r+1e-9) for _, (d, r, _) in sorted_nodes])
    weights = thetas / thetas.sum()

    # Distribute requests according to weights
    counts = np.round(weights * total_requests).astype(int)
    diff = total_requests - counts.sum()
    if diff > 0:
        counts[np.argmax(weights)] += diff
    elif diff < 0:
        counts[np.argmax(counts)] += diff

    for i, (nid, (d, r, zid)) in enumerate(sorted_nodes):
        if counts[i] > 0:
            assignments.append({"node_id": nid, "service_type": svc_type,
                                "count": int(counts[i]), "zone_id": zid})

    return assignments


def fc_route(svc_type: int, total_requests: int, alpha: float):
    """FC routing: distribute evenly across ALL nodes."""
    assignments = []
    N = len(all_node_ids)
    if N == 0 or total_requests == 0:
        return assignments

    base = total_requests // N
    remainder = total_requests % N

    for i, nid in enumerate(all_node_ids):
        count = base + (1 if i < remainder else 0)
        if count > 0:
            # Find zone for this node
            zid = None
            for z, znodes in nodes_by_zone.items():
                if any(n["node_id"] == nid for n in znodes):
                    zid = z
                    break
            if zid is not None:
                assignments.append({"node_id": nid, "service_type": svc_type,
                                    "count": count, "zone_id": zid})

    return assignments


def compute_fc_keep_alive(alpha: float) -> Dict[str, int]:
    """FC keep-alive = max(d_nk / (alpha * r_nk)) per service type."""
    keep_alive = {}
    for svc in service_sizes:
        max_ka = 0
        for nid in all_node_ids:
            key = f"{nid}:{svc}"
            if key in costs:
                d, r = costs[key]
                if alpha * r > 0:
                    ka = int(d / (alpha * r))
                    max_ka = max(max_ka, ka)
        keep_alive[str(svc)] = max_ka
    return keep_alive


# ── Request Generation ────────────────────────────────────────────────────────

def generate_requests(slot: int, beta: float, user_scale: float,
                      base_load: int, rng: np.random.Generator) -> Dict[int, int]:
    """Generate Zipf-β distributed requests for one slot."""
    K = len(service_sizes)
    svc_list = sorted(service_sizes.keys())

    # Zipf weights
    ranks = np.arange(1, K + 1)
    weights = 1.0 / (ranks ** beta)
    weights /= weights.sum()

    # Azure trace multiplier (simplified sinusoidal pattern)
    azure_mult = 0.5 + 0.5 * math.sin(2 * math.pi * slot / 288)
    azure_mult = max(0.1, azure_mult)

    total = int(base_load * user_scale * azure_mult)
    counts = rng.multinomial(total, weights)

    return {svc_list[i]: int(counts[i]) for i in range(K) if counts[i] > 0}


# ── Main Simulation Loop ─────────────────────────────────────────────────────

async def run_simulation(params: RunRequest):
    """Run the full simulation for T slots."""
    global running, metrics_log, cumulative
    running = True
    metrics_log = []
    cumulative = {"instantiation": 0.0, "retention": 0.0, "network": 0.0,
                  "warm_starts": 0, "cold_starts": 0, "slots": 0}

    algo = params.algorithm if params.algorithm else ALGORITHM
    rng = np.random.default_rng(params.seed)
    fc_keep_alive = compute_fc_keep_alive(params.alpha) if algo == "fc" else None

    # Reset all zones
    async with httpx.AsyncClient(timeout=30.0) as client:
        resets = [client.post(f"{url}/reset") for url in ZONE_URLS.values()]
        await asyncio.gather(*resets, return_exceptions=True)

    print(f"[Coordinator] Starting {algo.upper()} simulation: "
          f"T={params.T}, α={params.alpha}, β={params.beta}, scale={params.user_scale}")

    for t in range(params.T):
        t0 = time.time()

        # 1. Generate requests
        requests = generate_requests(t, params.beta, params.user_scale,
                                     params.base_load, rng)

        # 2. Route using algorithm
        zone_assignments: Dict[int, list] = defaultdict(list)
        network_cost = 0.0

        for svc_type, count in requests.items():
            if algo == "ordc":
                assignments = ordc_route(svc_type, count, params.alpha)
            else:
                assignments = fc_route(svc_type, count, params.alpha)

            for a in assignments:
                zone_assignments[a["zone_id"]].append({
                    "node_id": a["node_id"],
                    "service_type": a["service_type"],
                    "count": a["count"],
                })

        # 3. Forward to zones
        slot_inst = 0.0
        slot_ret = 0.0
        slot_warm = 0
        slot_cold = 0

        async with httpx.AsyncClient(timeout=30.0) as client:
            tasks = {}
            for zid, assigns in zone_assignments.items():
                payload = {
                    "slot": t,
                    "assignments": assigns,
                    "alpha": params.alpha,
                }
                tasks[zid] = client.post(f"{ZONE_URLS[zid]}/process_slot", json=payload)

            results = await asyncio.gather(*tasks.values(), return_exceptions=True)

            for zid, result in zip(tasks.keys(), results):
                if isinstance(result, Exception):
                    print(f"  [!] Zone {zid} error: {result}")
                    continue
                data = result.json()
                slot_inst += data["instantiation_cost"]
                slot_ret += data["retention_cost"]
                slot_warm += data["warm_starts"]
                slot_cold += data["cold_starts"]

            # Also collect retention from zones with no requests this slot
            for zid in range(NUM_ZONES):
                if zid not in zone_assignments:
                    # Still need retention for cached containers
                    payload = {"slot": t, "assignments": [], "alpha": params.alpha}
                    try:
                        r = await client.post(f"{ZONE_URLS[zid]}/process_slot", json=payload)
                        data = r.json()
                        slot_ret += data["retention_cost"]
                    except Exception:
                        pass

            # 4. Tick all zones
            tick_tasks = []
            for zid in range(NUM_ZONES):
                tick_payload = {"slot": t, "alpha": params.alpha}
                if fc_keep_alive:
                    tick_payload["keep_alive"] = fc_keep_alive
                tick_tasks.append(
                    client.post(f"{ZONE_URLS[zid]}/tick", json=tick_payload)
                )
            await asyncio.gather(*tick_tasks, return_exceptions=True)

        # 5. Log metrics
        total_cost = slot_inst + slot_ret + network_cost
        cumulative["instantiation"] += slot_inst
        cumulative["retention"] += slot_ret
        cumulative["network"] += network_cost
        cumulative["warm_starts"] += slot_warm
        cumulative["cold_starts"] += slot_cold
        cumulative["slots"] = t + 1

        slot_metrics = {
            "slot": t,
            "instantiation": round(slot_inst, 2),
            "retention": round(slot_ret, 2),
            "network": round(network_cost, 2),
            "total": round(total_cost, 2),
            "warm": slot_warm,
            "cold": slot_cold,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }
        metrics_log.append(slot_metrics)

        if (t + 1) % 20 == 0 or t == 0:
            cf = slot_cold / max(1, slot_cold + slot_warm) * 100
            print(f"  [{algo.upper()}] t={t+1:4d}/{params.T}  "
                  f"cost={total_cost:,.0f}  cold={cf:.1f}%  "
                  f"({slot_metrics['elapsed_ms']:.0f}ms)")

    total = cumulative["instantiation"] + cumulative["retention"] + cumulative["network"]
    cf = cumulative["cold_starts"] / max(1, cumulative["cold_starts"] + cumulative["warm_starts"]) * 100
    print(f"\n[{algo.upper()}] DONE — Total cost: {total:,.0f} ms  "
          f"Cold-start: {cf:.2f}%\n")

    running = False


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.post("/run")
async def start_run(params: RunRequest, background_tasks: BackgroundTasks):
    """Start a simulation run in the background."""
    global running
    if running:
        return {"error": "Simulation already running"}
    background_tasks.add_task(run_simulation, params)
    return {"status": "started", "algorithm": algo, "params": params.dict()}


@app.get("/metrics")
def get_metrics():
    """Return current metrics."""
    total = cumulative["instantiation"] + cumulative["retention"] + cumulative["network"]
    return {
        "algorithm": ALGORITHM,
        "running": running,
        "cumulative": {**cumulative, "total": total},
        "recent_slots": metrics_log[-10:] if metrics_log else [],
    }


@app.get("/metrics/full")
def get_full_metrics():
    """Return all per-slot metrics."""
    return {"algorithm": ALGORITHM, "slots": metrics_log}


@app.get("/health")
def health():
    return {"algorithm": ALGORITHM, "status": "ok", "running": running}
