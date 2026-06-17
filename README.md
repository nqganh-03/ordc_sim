# O-RDC Simulation 

Simulation and evaluation of the O-RDC algorithm from:
> Pan et al., "Retention-Aware Container Caching for Serverless Edge Computing", INFOCOM 2022

## Project structure

```
ordc_sim/
├── data/
│   ├── data_loader.py          ← EUA dataset loader + cost computation
│   ├── raw/                    ← site-optus-melbCBD.csv (125 Optus stations)
│   └── processed/              ← nodes, users, costs, latency, services CSVs
├── algorithms/
│   ├── dist.py                 ← DIST — request distribution (Algorithm 1)
│   ├── rdc.py                  ← RDC — retention-aware caching (Algorithm 2)
│   ├── ordc.py                 ← O-RDC — online RDC with cross-zone forwarding (Algorithm 3)
│   └── baselines.py            ← FC, HIST, WQ baselines
├── simulation/
│   ├── engine.py               ← SimPy simulation engine (4 algorithms)
│   ├── run_experiments.py      ← Full experiment grid + plotting
│   ├── request_generator.py    ← Zipf-β + Azure trace request generation
│   └── azure_loader.py         ← Azure Functions trace loader
├── analysis/
│   ├── zone_map.py             ← Melbourne CBD zone visualisation
│   └── plot_extras.py          ← Beta lines, cold-start, breakdown, heatmap figures
├── docker_sim/                 ← Docker Compose demo (Phase 3)
│   ├── docker-compose.yml      ← 18 containers (15 zones + coordinator + generator)
│   ├── coordinator/            ← O-RDC/FC routing service (FastAPI)
│   ├── zone/                   ← Edge node simulation per zone (FastAPI)
│   ├── generator/              ← Triggers runs, compares O-RDC vs FC
│   └── data/                   ← Processed CSVs (mounted read-only)
├── tests/
│   └── test_algorithms.py      ← Unit + integration tests
└── results/
    ├── raw_results.csv
    └── figures/
```

## Quick start

```bash
# Install dependencies
pip install numpy pandas matplotlib simpy scipy scikit-learn

# Generate processed data from EUA dataset
python data/data_loader.py

# Run full experiment grid (4 algorithms × 36 configs)
python simulation/run_experiments.py

# Run tests
pytest tests/ -v
```

## Docker demo

```bash
cd docker_sim
docker compose up --build
# Runs O-RDC then FC (200 slots each), prints comparison table
# Results saved to docker_sim/results/comparison.json
```

## Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| BASE_D | 1255 ms | Baseline instantiation cost (cold-start latency) |
| BASE_R | 10 ms/slot | Baseline retention cost per time slot |
| BASE_LOAD | 816 | Base requests per slot (1 per user) |
| Nodes | 125 | Optus base stations in Melbourne CBD |
| Zones | 15 | KMeans-clustered groups |
| Users | 816 | From EUA dataset |
| Services | 50 | Container sizes [20, 250] MB |
| CPU tiers | 5 | {2.4, 2.7, 3.0, 3.3, 3.6} GHz |

BASE_D/BASE_R ratio (125.5) is derived from the paper's Table II request distribution weights.

## Results

O-RDC outperforms all baselines across 48 configurations (6α × 3β × 2 user scales):

| Baseline | Improvement | Paper claims |
|----------|-------------|--------------|
| FC | up to 58.9% | up to 53.6% |
| HIST | up to 95.0% | up to 71.7% |
| WQ | up to 74.1% | up to 94.5% |

## Dataset

- **Edge nodes:** [EUA dataset](https://github.com/PhuLai/eua-dataset) — `site-optus-melbCBD.csv` (125 Optus stations, Melbourne CBD, 2.62 km²)
- **Users:** `users-melbcbd-generated.csv` (816 users)
- **Request pattern:** [Azure Functions trace](https://github.com/Azure/AzurePublicDataset) (14-day invocation data)

If the EUA dataset cannot be fetched, the loader generates synthetic data using the real Melbourne CBD polygon.

## References

1. Pan et al., "Retention-Aware Container Caching for Serverless Edge Computing", IEEE INFOCOM, 2022
2. Shahrad et al., "Serverless in the Wild", USENIX ATC, 2020 (HIST baseline)
3. McGrath & Brenner, "Serverless Computing: Design, Implementation, and Performance", IEEE ICDCSW, 2017 (WQ baseline)