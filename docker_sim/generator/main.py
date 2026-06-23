"""Request Generator — triggers simulation runs and compares algorithm results."""

import argparse, time, json, sys
import requests

COORDINATOR_URL = "http://coordinator:8000"


def wait_for_service(name, url, timeout=120):
    print(f"Waiting for {name}...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{url}/health", timeout=5)
            if r.status_code == 200:
                print(f"  {name} ready")
                return True
        except Exception:
            pass
        time.sleep(2)
    print(f"ERROR: {name} not ready")
    return False


def wait_for_zones(timeout=120):
    print("Waiting for zones...")
    start = time.time()
    for z in range(15):
        while time.time() - start < timeout:
            try:
                r = requests.get(f"http://zone-{z}:8000/health", timeout=5)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            print(f"ERROR: Zone {z} not ready")
            return False
    print("  All 15 zones ready")
    return True


def run_algorithm(algo, params):
    print(f"\n{'='*60}")
    print(f"  Running {algo.upper()}  (T={params['T']}, α={params['alpha']}, "
          f"β={params['beta']}, scale={params['user_scale']})")
    print(f"{'='*60}\n")

    payload = {**params, "seed": 42, "algorithm": algo}
    r = requests.post(f"{COORDINATOR_URL}/run", json=payload)
    if r.status_code != 200:
        print(f"  Error: {r.text}")
        return None

    while True:
        time.sleep(2)
        r = requests.get(f"{COORDINATOR_URL}/metrics")
        data = r.json()
        if not data["running"]:
            break
        slots = data["cumulative"]["slots"]
        total = data["cumulative"]["total"]
        print(f"  Progress: {slots}/{params['T']} slots, cost={total:,.0f}")

    return data


def compare_all(results):
    print(f"\n{'='*70}")
    print(f"  COMPARISON: O-RDC vs All Baselines")
    print(f"{'='*70}\n")

    algos = [a for a in ["ordc", "fc", "hist", "wq"] if a in results]
    o_total = results["ordc"]["cumulative"]["total"]

    header = f"  {'Metric':<22}"
    for a in algos:
        header += f" {a.upper():>12}"
    print(header)
    print(f"  {'-'*(22 + 13*len(algos))}")

    for field in ["total", "instantiation", "retention", "network"]:
        label = "Total Cost (ms)" if field == "total" else f"{field.title()} (ms)"
        row = f"  {label:<22}"
        for a in algos:
            val = results[a]["cumulative"].get(field, 0)
            if field == "total":
                val = results[a]["cumulative"]["total"]
            row += f" {val:>12,.0f}"
        print(row)

    row = f"  {'Cold-Start Freq':<22}"
    for a in algos:
        d = results[a]["cumulative"]
        cf = d["cold_starts"] / max(1, d["cold_starts"] + d["warm_starts"]) * 100
        row += f" {cf:>11.2f}%"
    print(row)

    print()
    for a in ["fc", "hist", "wq"]:
        if a in results:
            b_total = results[a]["cumulative"]["total"]
            imp = (1 - o_total / b_total) * 100 if b_total > 0 else 0
            sym = "✓" if imp > 0 else "✗"
            print(f"  {sym} O-RDC vs {a.upper()}: {imp:+.1f}%")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--user-scale", type=float, default=10.0)
    parser.add_argument("--base-load", type=int, default=816)
    args = parser.parse_args()

    if not wait_for_service("coordinator", COORDINATOR_URL):
        sys.exit(1)
    if not wait_for_zones():
        sys.exit(1)

    params = {"T": args.T, "alpha": args.alpha, "beta": args.beta,
              "user_scale": args.user_scale, "base_load": args.base_load}

    results = {}
    for algo in ["ordc", "fc", "hist", "wq"]:
        data = run_algorithm(algo, params)
        if data:
            results[algo] = data

    if "ordc" in results and len(results) > 1:
        compare_all(results)

    with open("/results/comparison.json", "w") as f:
        json.dump({"params": params,
                    **{a: d["cumulative"] for a, d in results.items()}}, f, indent=2)
    print("Results saved to /results/comparison.json")
    print("\nDone. Ctrl+C to exit.")
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()