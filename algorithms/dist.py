"""
Algorithm 1: Optimal Probability Distributions (DIST)
Pan et al., INFOCOM 2022, Section III-C, equations (13)-(17).

Node indexing: 0-based.
  Code node 0   = paper node 1  (slowest: highest d, lowest r)
  Code node N-1 = paper node N  (fastest: lowest  d, highest r)

Algorithm 1 order:
  Line 1   : D_N = 0
  Lines 2-4: for n = N down to 2:
               compute D_n  eq.(15)  [uses D_{n+1} and b_{n+1}]
               compute b_n  eq.(17)  [uses D_n]
  Lines 5-8: phi_1=1, propagate phi upward eq.(16), compute omega_n
  Lines 9-11: normalise phi and weights by omega
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class DISTResult:
    N          : int
    alpha      : float
    d          : np.ndarray
    r          : np.ndarray
    theta      : np.ndarray        # theta_k^n = d_n / (alpha * r_n)   eq.(14)
    breakpoints: np.ndarray        # length N+1: [b_1, b_2, ..., b_N, 0]
    phi        : np.ndarray        # normalised phi_n
    x_star     : np.ndarray        # floor((b_{n+1} + b_n) / 2)
    weights    : np.ndarray        # integral of p*_n over (b_{n+1}, b_n), sums to 1
    node_ids   : np.ndarray = None # node_id for each sorted position (parallel to weights)


def dist(d: np.ndarray, r: np.ndarray, alpha: float,
         node_ids: np.ndarray = None) -> DISTResult:
    d = np.asarray(d, dtype=float)
    r = np.asarray(r, dtype=float)
    N = len(d)

    assert len(r) == N,               "d and r must have the same length"
    assert alpha > 0,                 "alpha must be positive"
    assert np.all(alpha * r <= d + 1e-9), "Constraint alpha*r_n <= d_n violated"
    if N > 1:
        assert np.all(np.diff(d) <= 1e-9), "d must be non-increasing (node 0 = slowest)"
        assert np.all(np.diff(r) >= -1e-9), "r must be non-decreasing"

    # eq.(14): theta_k^n = d_n / (alpha * r_n)
    theta = d / (alpha * r)

    # breakpoints[i] = b_{i+1} in paper 1-based notation
    #   breakpoints[0]   = b_1 = d[N-1] / (alpha * r[0])   (from paper text)
    #   breakpoints[N]   = b_{N+1} = 0                       (base case)
    #   breakpoints[1..N-1] computed by the loop below
    breakpoints = np.zeros(N + 1)
    breakpoints[0]  = d[N - 1] / (alpha * r[0])
    breakpoints[-1] = 0.0

    # D_n array.  D[n_idx] = paper's D_{n_idx+1}  (0-based shift)
    D = np.zeros(N)
    D[N - 1] = 0.0     # D_N = 0  (Algorithm 1 line 1)

    # Loop: paper n = N down to 2   ↔   code n_idx = N-1 down to 1
    # paper n = code n_idx + 1
    for n_idx in range(N - 1, 0, -1):

        # b_{n+1} in paper = breakpoints[n_idx + 1]
        # This is the value computed in the PREVIOUS iteration of the loop
        # (or 0 when n_idx = N-1, since b_{N+1} = breakpoints[N] = 0).
        b_next  = breakpoints[n_idx + 1]   # b_{n+1}
        theta_n = theta[n_idx]

        if n_idx < N - 1:
            # eq.(16): phi_{n+1}/phi_n = (d_n/d_{n+1}) * exp(b_{n+1}*(1/theta_n - 1/theta_{n+1}))
            # code: paper n = n_idx+1, paper n+1 = n_idx+2, code index n+1 = n_idx+1
            theta_next = theta[n_idx + 1]
            phi_ratio  = (d[n_idx] / d[n_idx + 1]) * np.exp(
                b_next * (1.0 / theta_n - 1.0 / theta_next)
            )

            # eq.(15): D_n = (phi_{n+1}/phi_n)*D_{n+1}
            #              - theta_n*(exp(b_{n+1}/theta_n) - 1)
            #              + (phi_{n+1}/phi_n)*theta_{n+1}*(exp(b_{n+1}/theta_{n+1}) - 1)
            D[n_idx] = (
                phi_ratio * D[n_idx + 1]
                - theta_n * (np.exp(b_next / theta_n) - 1.0)
                + phi_ratio * theta_next * (np.exp(b_next / theta_next) - 1.0)
            )
        # else: n_idx = N-1 (paper n=N), D[N-1] = 0 already set above

        # eq.(17): b_n = theta_n * ln(
        #     (d_{n-1}*r_n - d_n*r_{n-1}) * (1 - D_n*alpha*r_n/d_n)
        #     / (d_n * (r_n - r_{n-1}))
        # )
        # paper n ↔ code n_idx+1, paper n-1 ↔ code n_idx, code arrays: d[n_idx], d[n_idx-1]
        d_n   = d[n_idx];      r_n   = r[n_idx]
        d_nm1 = d[n_idx - 1];  r_nm1 = r[n_idx - 1]

        numerator   = (d_nm1 * r_n - d_n * r_nm1) * (1.0 - D[n_idx] * alpha * r_n / d_n)
        denominator = d_n * (r_n - r_nm1)

        if denominator <= 0 or numerator <= 0:
            breakpoints[n_idx] = 0.0
        else:
            b_val = theta_n * np.log(numerator / denominator)
            # Clip to [0, b_1]. Full monotonicity b[i-1] >= b[i] is enforced
            # in the post-processing pass below because b[n_idx-1] is not yet
            # computed at this point in the loop.
            b_val = np.clip(b_val, 0.0, breakpoints[0])
            breakpoints[n_idx] = b_val

    # Post-processing: enforce b_1 >= b_2 >= ... >= b_N >= 0
    for i in range(1, N):
        if breakpoints[i] > breakpoints[i - 1]:
            breakpoints[i] = breakpoints[i - 1]

    # ── phi_n computation (Algorithm 1 lines 5-11) ───────────────────────────
    # Lines 5-7: phi_1 = 1, compute phi_n via eq.(16) for n = 1..N
    # phi_{n+1} = phi_n * (d_n/d_{n+1}) * exp(b_{n+1}*(1/theta_n - 1/theta_{n+1}))
    phi = np.ones(N)
    for n_idx in range(1, N):
        b_curr     = breakpoints[n_idx]
        theta_prev = theta[n_idx - 1]
        theta_curr = theta[n_idx]
        phi[n_idx] = phi[n_idx - 1] * (d[n_idx - 1] / d[n_idx]) * np.exp(
            b_curr * (1.0 / theta_prev - 1.0 / theta_curr)
        )

    # Line 8: omega_n = integral of p*_n over (b_{n+1}, b_n) / phi_1
    #        = phi_n * theta_n * (exp(b_n/theta_n) - exp(b_{n+1}/theta_n))
    omega = np.zeros(N)
    for n_idx in range(N):
        b_lo    = breakpoints[n_idx + 1]
        b_hi    = breakpoints[n_idx]
        theta_n = theta[n_idx]
        if b_hi > b_lo + 1e-12:
            omega[n_idx] = phi[n_idx] * theta_n * (
                np.exp(b_hi / theta_n) - np.exp(b_lo / theta_n)
            )

    # Lines 9-11: omega = sum(omega_n); phi_n <- phi_n / omega
    total_omega = omega.sum()
    if total_omega <= 1e-12:
        weights = np.ones(N) / N
        phi     = np.ones(N) / N
    else:
        weights = omega / total_omega
        phi     = phi   / total_omega

    # x*_n = floor((b_{n+1} + b_n) / 2)
    x_star = np.floor((breakpoints[1:] + breakpoints[:-1]) / 2.0).astype(int)
    x_star = np.maximum(x_star, 0)

    if node_ids is None:
        node_ids = np.arange(N)

    return DISTResult(
        N=N, alpha=alpha, d=d, r=r,
        theta=theta, breakpoints=breakpoints,
        phi=phi, x_star=x_star, weights=weights,
        node_ids=np.asarray(node_ids, dtype=int),
    )


def get_node_weight(result: DISTResult, node_idx: int) -> float:
    return float(result.weights[node_idx])


def get_caching_duration(result: DISTResult, node_idx: int) -> int:
    return int(result.x_star[node_idx])