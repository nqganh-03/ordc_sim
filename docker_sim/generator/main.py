"""
Request Generator — triggers simulation runs on the coordinator
and compares O-RDC vs FC results.

Usage: runs automatically when container starts, or manually:
  python main.py --alpha 1.0 --beta 1.0 --T 200
"""

import argparse, time, json, sys
import requests

COORDINATOR_URL = "http://coordinator:8000"


def wait_for_coordinator(timeout=120):
    """Wait for coordinator to be ready."""
    print("Waiting for coordinator...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{COORDINATOR_URL}/health", timeout=5)
            if r.status_code == 200:
                print(f"  Coordinator ready: {r.json()}")
                return True
        except Exception:
            pass
        time.sleep(2)
    print("ERROR: Coordinator not ready")
    return False


def wait_for_zones(timeout=120):
    """Wait for all zone services to be ready."""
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


def run_algorithm(algo: str, params: dict):
    """Trigger a simulation run and wait for completion."""
    print(f"\n{'='*60}")
    print(f"  Running {algo.upper()}  (T={params['T']}, α={params['alpha']}, "
          f"β={params['beta']}, scale={params['user_scale']})")
    print(f"{'='*60}\n")

    # Set algorithm
    payload = {**params, "seed": 42, "algorithm": algo}

    # Start run
    r = requests.post(f"{COORDINATOR_URL}/run", json=payload)
    if r.status_code != 200:
        print(f"  Error: {r.text}")
        return None

    # Poll for completion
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


def compare_results(ordc_data, fc_data):
    """Print comparison of O-RDC vs FC results."""
    print(f"\n{'='*60}")
    print(f"  COMPARISON: O-RDC vs FC")
    print(f"{'='*60}\n")

    o = ordc_data["cumulative"]
    f = fc_data["cumulative"]

    o_total = o["total"]
    f_total = f["total"]
    improvement = (1 - o_total / f_total) * 100 if f_total > 0 else 0

    o_cf = o["cold_starts"] / max(1, o["cold_starts"] + o["warm_starts"]) * 100
    f_cf = f["cold_starts"] / max(1, f["cold_starts"] + f["warm_starts"]) * 100

    print(f"  {'Metric':<25} {'O-RDC':>15} {'FC':>15} {'Improvement':>12}")
    print(f"  {'-'*67}")
    print(f"  {'Total Cost (ms)':<25} {o_total:>15,.0f} {f_total:>15,.0f} {improvement:>11.1f}%")
    print(f"  {'Instantiation (ms)':<25} {o['instantiation']:>15,.0f} {f['instantiation']:>15,.0f}")
    print(f"  {'Retention (ms)':<25} {o['retention']:>15,.0f} {f['retention']:>15,.0f}")
    print(f"  {'Network (ms)':<25} {o['network']:>15,.0f} {f['network']:>15,.0f}")
    print(f"  {'Cold-Start Freq':<25} {o_cf:>14.2f}% {f_cf:>14.2f}%")
    print(f"  {'Warm Starts':<25} {o['warm_starts']:>15,d} {f['warm_starts']:>15,d}")
    print(f"  {'Cold Starts':<25} {o['cold_starts']:>15,d} {f['cold_starts']:>15,d}")
    print()

    if improvement > 0:
        print(f"  ✓ O-RDC saves {improvement:.1f}% total cost over FC")
    else:
        print(f"  ✗ FC is {-improvement:.1f}% cheaper (unexpected)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=200, help="Time slots")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--user-scale", type=float, default=10.0)
    parser.add_argument("--base-load", type=int, default=816)
    args = parser.parse_args()

    if not wait_for_coordinator():
        sys.exit(1)
    if not wait_for_zones():
        sys.exit(1)

    params = {
        "T": args.T,
        "alpha": args.alpha,
        "beta": args.beta,
        "user_scale": args.user_scale,
        "base_load": args.base_load,
    }

    # Run O-RDC
    ordc_data = run_algorithm("ordc", params)

    # Run FC
    fc_data = run_algorithm("fc", params)

    # Compare
    if ordc_data and fc_data:
        compare_results(ordc_data, fc_data)

    # Save results
    results = {
        "params": params,
        "ordc": ordc_data["cumulative"] if ordc_data else None,
        "fc": fc_data["cumulative"] if fc_data else None,
    }
    with open("/results/comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to /results/comparison.json")

    # Keep container alive for inspection
    print("\nDone. Container staying alive for inspection (Ctrl+C to stop).")
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
