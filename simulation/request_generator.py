"""
simulation/request_generator.py
================================
Generates per-slot request counts for each (zone, service_type) pair.

Paper Section V-A:
  "The users within each zone will randomly generate the requests and
   the generated requests conform to the Zipf-β popularity law."

  "We use the Azure dataset [12] to generate the request arrival pattern."

  "the total number of users in our simulation is 10× or 20× the users
   in the chosen dataset."

How the two sources combine
---------------------------
  Azure trace  → controls WHEN requests arrive (temporal multiplier per slot)
  Zipf-β law   → controls WHICH services are popular (popularity distribution)

For each time slot t:
  1. total_requests_t = base_load × azure_multiplier[t]
  2. service_probs    = Zipf-β distribution over K=50 services
  3. zone_weights     = user_count_per_zone / total_users
  4. requests[zone][service] ~ Multinomial(total_requests_t × zone_weight,
                                            service_probs)
"""

import numpy as np
from typing import Dict, List


class RequestGenerator:
    """
    Generates request counts per (zone_id, service_type) for each time slot.

    Parameters
    ----------
    zone_user_counts : {zone_id: user_count} — from processed nodes/users data
    n_services       : K = 50 service types
    beta             : Zipf skewness parameter (paper: 0.5, 1.0, 1.5)
    azure_multipliers: normalised arrival rate per slot from azure_loader
    user_scale       : 10 or 20 — multiply EUA user counts (paper Section V-A)
    base_load        : average total requests per slot at peak (before scaling)
    seed             : random seed
    """

    def __init__(
        self,
        zone_user_counts  : Dict[int, int],
        n_services        : int,
        beta              : float,
        azure_multipliers : np.ndarray,
        user_scale        : float = 10.0,
        base_load         : int   = 200,
        seed              : int   = 42,
    ):
        self.zone_ids          = sorted(zone_user_counts.keys())
        self._zone_user_counts = zone_user_counts   # kept for zone_user_count()
        self.n_zones           = len(self.zone_ids)
        self.n_services        = n_services
        self.beta              = beta
        self.azure_multipliers = azure_multipliers
        self.user_scale        = user_scale
        self.base_load         = base_load
        self.rng               = np.random.default_rng(seed)

        # Zone weights proportional to user counts (paper: users per zone)
        counts = np.array([zone_user_counts[z] for z in self.zone_ids], dtype=float)
        self.zone_weights = counts / counts.sum()

        # Zipf-β: P(service k) ∝ (k+1)^(-β), k = 0..K-1
        # Services are ranked 1..K; rank 1 is most popular
        ranks = np.arange(1, n_services + 1, dtype=float)
        zipf_probs = ranks ** (-beta)
        self.service_probs = zipf_probs / zipf_probs.sum()

    def generate(self, slot: int) -> Dict[int, Dict[int, int]]:
        """
        Generate requests for time slot `slot`.

        Returns
        -------
        requests : {zone_id: {service_type: count}}
        """
        # Total requests this slot: base_load × user_scale × azure multiplier
        azure_mult     = float(self.azure_multipliers[slot % len(self.azure_multipliers)])
        total_this_slot = max(1, int(self.base_load * self.user_scale * azure_mult))

        requests: Dict[int, Dict[int, int]] = {}

        for z_idx, zone_id in enumerate(self.zone_ids):
            # Requests arriving in this zone this slot
            zone_total = max(0, int(round(total_this_slot * self.zone_weights[z_idx])))
            if zone_total == 0:
                requests[zone_id] = {k: 0 for k in range(self.n_services)}
                continue

            # Sample service types from Zipf-β distribution
            service_counts = self.rng.multinomial(zone_total, self.service_probs)
            requests[zone_id] = {
                k: int(service_counts[k]) for k in range(self.n_services)
            }

        return requests

    def zone_user_count(self, zone_id: int) -> int:
        # Use the actual total user count instead of hardcoded 816
        idx        = self.zone_ids.index(zone_id)
        total_base = sum(self._zone_user_counts.values())
        return int(round(self.zone_weights[idx] * total_base * self.user_scale))