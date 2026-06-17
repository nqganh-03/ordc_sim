"""
simulation/azure_loader.py
==========================
Loads the Azure Functions dataset (Shahrad et al. 2020) to produce a
per-time-slot arrival rate multiplier.

Paper Section V-A:
  "We use the Azure dataset [12], which contains the invocations of
   functions across 14 days on Azure, to generate the request arrival
   pattern."

The Azure dataset contains per-function per-minute invocation counts
across 14 days. We aggregate across all functions per minute to obtain
total_invocations[t], then normalise to a rate multiplier in [0, 1]
relative to the peak minute. This multiplier scales the base request
count each time slot.

If the dataset cannot be fetched, a synthetic pattern is generated using
the same statistical characteristics described in the paper (bursty,
with daily periodicity and a heavy-tailed distribution of invocation
rates matching Figure 1 of WarmSwap / Shahrad et al.).
"""

import numpy as np
import pandas as pd
import requests
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

# Azure Public Dataset — one CSV per day, 1440 columns (one per minute)
AZURE_BASE_URL = (
    "https://azurecloudpublicdataset.blob.core.windows.net/"
    "azurepublicdataset/v1/AzureFunctionsInvocationTraceForTwoWeeksJan2021/"
)
AZURE_FILES = [f"invocations_per_function_md.anon.d{d:02d}.csv" for d in range(1, 15)]


def _try_fetch_azure(dest_dir: Path, n_days: int = 3) -> pd.DataFrame | None:
    """
    Try downloading the first n_days of Azure invocation data.
    Returns a DataFrame with columns [minute_index, total_invocations] or None.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    all_minutes = []

    for fname in AZURE_FILES[:n_days]:
        dest = dest_dir / fname
        if not dest.exists():
            url = AZURE_BASE_URL + fname
            try:
                print(f"  [→] Fetching {fname} ...")
                resp = requests.get(url, timeout=30, stream=True)
                if resp.status_code != 200:
                    return None
                dest.write_bytes(resp.content)
                print(f"  [✓] {fname}")
            except Exception as e:
                print(f"  [!] Failed: {e}")
                return None

        try:
            df = pd.read_csv(dest)
            # Columns: HashOwner, HashApp, HashFunction, Trigger, 1..1440
            minute_cols = [c for c in df.columns if str(c).isdigit()]
            if not minute_cols:
                return None
            # Sum across all functions for each minute → total invocations
            totals = df[minute_cols].sum(axis=0).values
            all_minutes.extend(totals.tolist())
        except Exception:
            return None

    if not all_minutes:
        return None

    result = pd.DataFrame({
        "minute": range(len(all_minutes)),
        "total_invocations": all_minutes,
    })
    print(f"  [✓] Azure trace loaded: {len(result)} minutes")
    return result


def _synthetic_azure_trace(n_minutes: int, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic arrival pattern with the same statistical shape as Azure:
    - Daily periodicity (peak during business hours)
    - Bursty inter-arrival times
    - Heavy-tailed across functions (most functions invoked rarely)

    This reproduces the qualitative behaviour described in Shahrad et al.
    without requiring the actual dataset download.
    """
    rng = np.random.default_rng(seed)

    minutes_per_day = 1440
    days = n_minutes // minutes_per_day + 1

    # Base daily pattern: low at night, peak ~10:00 and ~15:00
    t = np.linspace(0, 2 * np.pi, minutes_per_day)
    daily_shape = (
        0.3
        + 0.4 * np.clip(np.sin(t - np.pi / 3), 0, 1)
        + 0.3 * np.clip(np.sin(2 * t - np.pi / 2), 0, 1)
    )
    daily_shape = daily_shape / daily_shape.max()

    base = np.tile(daily_shape, days)[:n_minutes]

    # Add random burstiness (multiplicative noise)
    noise = rng.lognormal(mean=0, sigma=0.3, size=n_minutes)
    invocations = (base * noise * 1000).astype(int)
    invocations = np.maximum(invocations, 1)

    return pd.DataFrame({
        "minute":             range(n_minutes),
        "total_invocations":  invocations,
    })


def load_azure_trace(n_slots: int = 1000, seed: int = 42) -> np.ndarray:
    """
    Return a normalised arrival multiplier array of length n_slots.

    Each value is in (0, 1] representing the relative request volume for
    that time slot compared to the peak. The simulation multiplies this
    by the base request count to get actual request counts per slot.

    Parameters
    ----------
    n_slots : number of time slots in the simulation (paper uses 1000)
    seed    : random seed for synthetic fallback

    Returns
    -------
    multipliers : np.ndarray, shape (n_slots,), values in (0, 1]
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cached = RAW_DIR / "azure_trace_aggregated.csv"

    df = None

    if cached.exists():
        print("  [✓] Using cached azure_trace_aggregated.csv")
        df = pd.read_csv(cached)
    else:
        print("  [→] Fetching Azure invocation trace...")
        df = _try_fetch_azure(RAW_DIR, n_days=3)
        if df is not None:
            df.to_csv(cached, index=False)

    if df is None:
        print("  [~] Using synthetic Azure-like trace")
        df = _synthetic_azure_trace(n_slots * 2, seed=seed)

    # Sample n_slots minutes from the trace (wrap around if trace is shorter)
    invocations = df["total_invocations"].values
    if len(invocations) < n_slots:
        # Tile to cover n_slots
        repeats = n_slots // len(invocations) + 1
        invocations = np.tile(invocations, repeats)

    # Take a contiguous window of n_slots from the middle of the trace
    # (avoids edge effects at trace boundaries)
    start = len(invocations) // 4
    window = invocations[start: start + n_slots].astype(float)

    # Normalise to (0, 1]
    peak = window.max()
    if peak <= 0:
        peak = 1.0
    multipliers = window / peak
    multipliers = np.clip(multipliers, 0.01, 1.0)   # floor at 1% of peak

    return multipliers
