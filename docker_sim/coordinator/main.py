"""O-RDC Coordinator — routes requests using O-RDC, FC, HIST, or WQ algorithms.
Maintains shadow cache state for cross-zone forwarding decisions."""

import os, csv, time, json, math, asyncio, traceback
import httpx, numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel

app = FastAPI(title="O-RDC Coordinator")
ALGORITHM = os.environ.get("ALGORITHM", "ordc")
NUM_ZONES = 15
ZONE_URLS = {z: f"http://zone-{z}:8000" for z in range(NUM_ZONES)}
LATENCY_MS_PER_KM = 10.0

# --- Data structures (populated at startup) ---
nodes_by_zone: Dict[int, List[dict]] = defaultdict(list)
node_to_zone: Dict[int, int] = {}
all_node_ids: List[int] = []
costs: Dict[Tuple[int,int], Tuple[float,float]] = {}
service_sizes: Dict[int, float] = {}
zone_latency: Dict[Tuple[int,int], float] = {}
node_capacity: Dict[int, float] = {}

# --- Shadow cache (mirrors zone container states) ---
shadow_cache: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
shadow_used_mb: Dict[int, float] = defaultdict(float)

# --- HIST inter-arrival tracking ---
hist_last_arrival: Dict[Tuple[int,int], int] = {}
hist_intervals: Dict[int, List[int]] = defaultdict(list)

# --- Metrics ---
metrics_log: List[dict] = []
cumulative = {"instantiation":0.0,"retention":0.0,"network":0.0,
              "warm_starts":0,"cold_starts":0,"slots":0}
running = False

class RunRequest(BaseModel):
    T: int = 200
    alpha: float = 1.0
    beta: float = 1.0
    user_scale: float = 10.0
    base_load: int = 816
    seed: int = 42
    algorithm: str = ""

# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def load_data():
    with open("/data/nodes.csv") as f:
        for row in csv.DictReader(f):
            nid, zid = int(float(row["node_id"])), int(float(row["zone_id"]))
            cap = float(row["memory_gb"]) * 1024
            nodes_by_zone[zid].append({"node_id":nid, "zone_id":zid,
                "cpu_ghz":float(row["cpu_ghz"]), "capacity_mb":cap})
            node_to_zone[nid] = zid
            all_node_ids.append(nid)
            node_capacity[nid] = cap
    with open("/data/costs.csv") as f:
        for row in csv.DictReader(f):
            nid, svc = int(float(row["node_id"])), int(float(row["service_type"]))
            costs[(nid,svc)] = (float(row["d_nk"]), float(row["r_nk"]))
    with open("/data/services.csv") as f:
        for row in csv.DictReader(f):
            service_sizes[int(float(row["service_type"]))] = float(row["size_mb"])
    with open("/data/latency.csv") as f:
        for row in csv.DictReader(f):
            z1, z2 = int(float(row["zone_from"])), int(float(row["zone_to"]))
            zone_latency[(z1,z2)] = float(row["latency_km"])
    load_azure_mults()
    print(f"[Coordinator] {len(all_node_ids)} nodes, {NUM_ZONES} zones, "
          f"{len(service_sizes)} services")

# ── Shadow Cache Operations ───────────────────────────────────────────────────

def s_count(n, s):
    return len(shadow_cache[n][s])

def s_avail(n, sz):
    return max(0, int((node_capacity[n] - shadow_used_mb[n]) / sz))

def s_add(n, s, c=1):
    sz = service_sizes[s]
    for _ in range(c):
        if s_avail(n, sz) > 0:
            shadow_cache[n][s].append(0)
            shadow_used_mb[n] += sz

def s_warm(n, s, c):
    """Serve from cache, reset ages for served containers. Returns count served."""
    cached = s_count(n, s)
    served = min(cached, c)
    if served > 0:
        ages = shadow_cache[n][s]
        ages.sort(reverse=True)
        for i in range(min(served, len(ages))):
            ages[i] = 0
    return served

def s_tick(ka=None):
    """Age all containers. If keep-alive dict provided, expire those exceeding it."""
    for n in list(shadow_cache.keys()):
        for s in list(shadow_cache[n].keys()):
            shadow_cache[n][s] = [a+1 for a in shadow_cache[n][s]]
            if ka and s in ka:
                sz = service_sizes[s]
                before = len(shadow_cache[n][s])
                shadow_cache[n][s] = [a for a in shadow_cache[n][s] if a <= ka[s]]
                shadow_used_mb[n] -= (before - len(shadow_cache[n][s])) * sz
            if not shadow_cache[n][s]:
                del shadow_cache[n][s]

def s_fifo_evict(n):
    """Evict oldest container across all service types (WQ strategy)."""
    mx_age, mx_svc = -1, None
    for s in list(shadow_cache[n].keys()):
        if shadow_cache[n][s]:
            ma = max(shadow_cache[n][s])
            if ma > mx_age:
                mx_age, mx_svc = ma, s
    if mx_svc is not None:
        shadow_cache[n][mx_svc].remove(max(shadow_cache[n][mx_svc]))
        shadow_used_mb[n] -= service_sizes[mx_svc]
        if not shadow_cache[n][mx_svc]:
            del shadow_cache[n][mx_svc]

def s_reset():
    shadow_cache.clear()
    shadow_used_mb.clear()

# ── Keep-Alive Computation ────────────────────────────────────────────────────

def compute_fc_ka(alpha):
    """FC: keep-alive = max(d_nk / (α * r_nk)) per service."""
    ka = {}
    for s in service_sizes:
        mx = 0
        for n in all_node_ids:
            if (n,s) in costs:
                d, r = costs[(n,s)]
                if alpha * r > 0:
                    mx = max(mx, int(d / (alpha * r)))
        ka[s] = mx
    return ka

def compute_ordc_ka(alpha):
    """O-RDC: shorter keep-alive based on median θ = d/(αr)."""
    ka = {}
    for s in service_sizes:
        thetas = []
        for n in all_node_ids:
            if (n,s) in costs:
                d, r = costs[(n,s)]
                if alpha * r > 0:
                    thetas.append(d / (alpha * r))
        ka[s] = max(1, int(sorted(thetas)[len(thetas)//2])) if thetas else 1
    return ka

def compute_hist_ka():
    """HIST: keep-alive = 99th percentile of inter-arrival times (α-independent)."""
    ka = {}
    for s in service_sizes:
        ivals = hist_intervals.get(s, [])
        if len(ivals) >= 10:
            ivals_s = sorted(ivals)
            ka[s] = max(1, ivals_s[min(len(ivals_s)-1, int(0.99*len(ivals_s)))])
        else:
            ka[s] = 200  # fallback until enough samples
    return ka

# ── Request Generation ────────────────────────────────────────────────────────

azure_mults = None

def load_azure_mults():
    global azure_mults
    try:
        with open("/data/azure_multipliers.json") as f:
            azure_mults = json.loads(f.read())
        print(f"  Loaded {len(azure_mults)} Azure trace multipliers")
    except Exception:
        azure_mults = None
        print("  Azure trace not found, using sine fallback")

def gen_requests(slot, beta, user_scale, base_load, rng):
    """Generate Zipf-β distributed requests modulated by Azure trace pattern."""
    K = len(service_sizes)
    svc_list = sorted(service_sizes.keys())
    w = 1.0 / (np.arange(1, K+1) ** beta)
    w /= w.sum()
    if azure_mults:
        az = azure_mults[slot % len(azure_mults)]
    else:
        az = max(0.1, 0.5 + 0.5 * math.sin(2 * math.pi * slot / 288))
    total = max(1, int(base_load * user_scale * az))
    counts = rng.multinomial(total, w)
    return {svc_list[i]: int(counts[i]) for i in range(K) if counts[i] > 0}

def dist_even(total, N):
    if N == 0: return []
    b, r = total // N, total % N
    return [b + (1 if i < r else 0) for i in range(N)]

# ── Algorithm Slot Functions ──────────────────────────────────────────────────

def ordc_slot(requests, alpha, ka):
    """O-RDC: zone-local distribution → cross-zone forwarding → cold-start."""
    inst = ret = net = 0.0
    warm_t = cold_t = 0
    za = defaultdict(list)
    N_total = len(all_node_ids)

    for svc, total_req in requests.items():
        pre = {n: s_count(n, svc) for n in all_node_ids}

        # Distribute to zones proportionally to zone size
        zone_reqs = {}
        remainder = total_req
        for z in range(NUM_ZONES):
            share = int(total_req * len(nodes_by_zone[z]) / N_total)
            zone_reqs[z] = share
            remainder -= share
        for z in range(remainder):
            zone_reqs[z] = zone_reqs.get(z, 0) + 1

        # Serve warm locally, collect cold requests
        cold_reqs = []
        for z in range(NUM_ZONES):
            if zone_reqs.get(z, 0) <= 0: continue
            znodes = [nd["node_id"] for nd in nodes_by_zone[z]]
            assigned = dist_even(zone_reqs[z], len(znodes))
            for i, n in enumerate(znodes):
                if assigned[i] <= 0: continue
                w = s_warm(n, svc, assigned[i])
                warm_t += w
                cold = assigned[i] - w
                if cold > 0:
                    cold_reqs.append((n, z, cold))
                if w > 0:
                    za[z].append({"node_id":n, "service_type":svc, "count":w})

        # Cross-zone forwarding: nearest 5 neighbors
        for orig_n, orig_z, cc in cold_reqs:
            fwd = 0
            neighbors = sorted(
                [(zone_latency.get((orig_z,nz), zone_latency.get((nz,orig_z), 999)), nz)
                 for nz in range(NUM_ZONES) if nz != orig_z]
            )
            for lat_km, nz in neighbors[:5]:
                if fwd >= cc: break
                for nn in nodes_by_zone[nz]:
                    nnid = nn["node_id"]
                    avail = s_count(nnid, svc)
                    if avail > 0:
                        can = min(cc - fwd, avail)
                        served = s_warm(nnid, svc, can)
                        warm_t += served
                        fwd += served
                        net += served * lat_km * LATENCY_MS_PER_KM
                        za[nz].append({"node_id":nnid, "service_type":svc, "count":served})
                    if fwd >= cc: break

            # Cold-start remaining on original node
            rem = cc - fwd
            if rem > 0:
                cold_t += rem
                inst += rem * costs.get((orig_n, svc), (1000, 10))[0]
                s_add(orig_n, svc, rem)
                za[orig_z].append({"node_id":orig_n, "service_type":svc, "count":rem})

        # Retention on pre-slot cached containers
        for n in all_node_ids:
            if pre[n] > 0 and (n, svc) in costs:
                ret += pre[n] * alpha * costs[(n, svc)][1]

    s_tick(ka)
    return inst, ret, net, warm_t, cold_t, za


def fc_slot(requests, alpha, ka):
    """FC: even distribution, timeout-based keep-alive, no forwarding."""
    inst = ret = 0.0
    warm_t = cold_t = 0
    za = defaultdict(list)

    for svc, total_req in requests.items():
        pre = {n: s_count(n, svc) for n in all_node_ids}
        assigned = dist_even(total_req, len(all_node_ids))
        for i, n in enumerate(all_node_ids):
            if assigned[i] <= 0: continue
            w = s_warm(n, svc, assigned[i])
            warm_t += w
            cold = assigned[i] - w
            if cold > 0:
                cold_t += cold
                inst += cold * costs.get((n, svc), (1000, 10))[0]
                s_add(n, svc, cold)
            za[node_to_zone[n]].append(
                {"node_id":n, "service_type":svc, "count":assigned[i]})
        for n in all_node_ids:
            if pre[n] > 0 and (n, svc) in costs:
                ret += pre[n] * alpha * costs[(n, svc)][1]

    s_tick(ka)
    return inst, ret, 0.0, warm_t, cold_t, za


def hist_slot(requests, alpha, slot):
    """HIST: histogram-based keep-alive, α-independent, no forwarding."""
    inst = ret = 0.0
    warm_t = cold_t = 0
    za = defaultdict(list)
    ka = compute_hist_ka()

    for svc, total_req in requests.items():
        pre = {n: s_count(n, svc) for n in all_node_ids}
        assigned = dist_even(total_req, len(all_node_ids))
        for i, n in enumerate(all_node_ids):
            if assigned[i] <= 0: continue
            # Track inter-arrival times for histogram
            key = (n, svc)
            if key in hist_last_arrival:
                hist_intervals[svc].append(slot - hist_last_arrival[key])
                if len(hist_intervals[svc]) > 1000:
                    hist_intervals[svc] = hist_intervals[svc][-500:]
            hist_last_arrival[key] = slot

            w = s_warm(n, svc, assigned[i])
            warm_t += w
            cold = assigned[i] - w
            if cold > 0:
                cold_t += cold
                inst += cold * costs.get((n, svc), (1000, 10))[0]
                s_add(n, svc, cold)
            za[node_to_zone[n]].append(
                {"node_id":n, "service_type":svc, "count":assigned[i]})
        for n in all_node_ids:
            if pre[n] > 0 and (n, svc) in costs:
                ret += pre[n] * alpha * costs[(n, svc)][1]

    s_tick(ka)
    return inst, ret, 0.0, warm_t, cold_t, za


def wq_slot(requests, alpha):
    """WQ: FIFO eviction when memory full, no timeout expiry."""
    inst = ret = 0.0
    warm_t = cold_t = 0
    za = defaultdict(list)

    for svc, total_req in requests.items():
        sz = service_sizes[svc]
        pre = {n: s_count(n, svc) for n in all_node_ids}
        assigned = dist_even(total_req, len(all_node_ids))
        for i, n in enumerate(all_node_ids):
            if assigned[i] <= 0: continue
            w = s_warm(n, svc, assigned[i])
            warm_t += w
            cold = assigned[i] - w
            if cold > 0:
                cold_t += cold
                inst += cold * costs.get((n, svc), (1000, 10))[0]
                for _ in range(cold):
                    if s_avail(n, sz) <= 0:
                        s_fifo_evict(n)
                    if s_avail(n, sz) > 0:
                        shadow_cache[n][svc].append(0)
                        shadow_used_mb[n] += sz
            za[node_to_zone[n]].append(
                {"node_id":n, "service_type":svc, "count":assigned[i]})
        for n in all_node_ids:
            if pre[n] > 0 and (n, svc) in costs:
                ret += pre[n] * alpha * costs[(n, svc)][1]

    s_tick(None)
    return inst, ret, 0.0, warm_t, cold_t, za

# ── Simulation Loop ───────────────────────────────────────────────────────────

async def run_simulation(params: RunRequest):
    global running, metrics_log, cumulative
    running = True
    metrics_log = []
    cumulative = {"instantiation":0.0, "retention":0.0, "network":0.0,
                  "warm_starts":0, "cold_starts":0, "slots":0}

    algo = params.algorithm or ALGORITHM
    rng = np.random.default_rng(params.seed)
    fc_ka = compute_fc_ka(params.alpha)
    ordc_ka = compute_ordc_ka(params.alpha)
    ka = ordc_ka if algo == "ordc" else fc_ka if algo == "fc" else None

    s_reset()
    hist_last_arrival.clear()
    hist_intervals.clear()

    async with httpx.AsyncClient(timeout=30.0) as client:
        await asyncio.gather(
            *[client.post(f"{u}/reset") for u in ZONE_URLS.values()],
            return_exceptions=True)

    print(f"[{algo.upper()}] T={params.T} α={params.alpha} β={params.beta} "
          f"scale={params.user_scale} base_load={params.base_load}")

    try:
        for t in range(params.T):
            t0 = time.time()
            reqs = gen_requests(t, params.beta, params.user_scale,
                                params.base_load, rng)

            if algo == "ordc":
                inst, ret, net, warm, cold, za = ordc_slot(reqs, params.alpha, ordc_ka)
            elif algo == "hist":
                inst, ret, net, warm, cold, za = hist_slot(reqs, params.alpha, t)
            elif algo == "wq":
                inst, ret, net, warm, cold, za = wq_slot(reqs, params.alpha)
            else:
                inst, ret, net, warm, cold, za = fc_slot(reqs, params.alpha, fc_ka)

            # Forward assignments to zone containers
            async with httpx.AsyncClient(timeout=30.0) as client:
                tasks = [client.post(f"{ZONE_URLS[z]}/process_slot",
                         json={"slot":t, "assignments":a, "alpha":params.alpha})
                         for z, a in za.items()]
                if algo == "hist":
                    tick_ka = {str(k):v for k,v in compute_hist_ka().items()}
                elif algo == "wq":
                    tick_ka = None
                elif ka:
                    tick_ka = {str(k):v for k,v in ka.items()}
                else:
                    tick_ka = None
                tp = {"slot":t, "alpha":params.alpha}
                if tick_ka:
                    tp["keep_alive"] = tick_ka
                tasks += [client.post(f"{ZONE_URLS[z]}/tick", json=tp)
                          for z in range(NUM_ZONES)]
                await asyncio.gather(*tasks, return_exceptions=True)

            total = inst + ret + net
            cumulative["instantiation"] += inst
            cumulative["retention"] += ret
            cumulative["network"] += net
            cumulative["warm_starts"] += warm
            cumulative["cold_starts"] += cold
            cumulative["slots"] = t + 1
            metrics_log.append({"slot":t, "total":round(total,2),
                "warm":warm, "cold":cold,
                "ms":round((time.time()-t0)*1000, 1)})

            if (t+1) % 20 == 0 or t == 0:
                ct = cumulative["instantiation"] + cumulative["retention"] + cumulative["network"]
                cf = cold / max(1, cold+warm) * 100
                print(f"  [{algo.upper()}] t={t+1:4d}/{params.T} "
                      f"cost={total:,.0f} cum={ct:,.0f} cold={cf:.1f}%")

        ct = cumulative["instantiation"] + cumulative["retention"] + cumulative["network"]
        cf = cumulative["cold_starts"] / max(1, cumulative["cold_starts"]+cumulative["warm_starts"]) * 100
        print(f"\n[{algo.upper()}] DONE — Total={ct:,.0f} "
              f"Inst={cumulative['instantiation']:,.0f} "
              f"Ret={cumulative['retention']:,.0f} "
              f"Net={cumulative['network']:,.0f} Cold={cf:.2f}%\n")
    except Exception as e:
        print(f"[{algo.upper()}] ERROR: {e}")
        traceback.print_exc()
    finally:
        running = False

# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.post("/run")
async def start_run(params: RunRequest, background_tasks: BackgroundTasks):
    if running:
        return {"error": "Simulation already running"}
    algo = params.algorithm or ALGORITHM
    background_tasks.add_task(run_simulation, params)
    return {"status": "started", "algorithm": algo, "params": params.dict()}

@app.get("/metrics")
def get_metrics():
    total = cumulative["instantiation"] + cumulative["retention"] + cumulative["network"]
    return {"algorithm": ALGORITHM, "running": running,
            "cumulative": {**cumulative, "total": total},
            "recent_slots": metrics_log[-10:] if metrics_log else []}

@app.get("/metrics/full")
def get_full_metrics():
    return {"algorithm": ALGORITHM, "slots": metrics_log}

@app.get("/health")
def health():
    return {"algorithm": ALGORITHM, "status": "ok", "running": running}