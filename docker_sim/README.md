# O-RDC Docker Simulation

Docker-based simulation of the O-RDC serverless edge computing algorithm.
18 containers: 15 zone edge services + 1 coordinator + 1 generator + results volume.

## Quick Start

```bash
# Build and run (first time takes ~1 min to build images)
docker compose up --build

# The generator will automatically:
# 1. Run O-RDC simulation (200 slots)
# 2. Run FC simulation (200 slots)
# 3. Print comparison table
# 4. Save results to results/comparison.json

# Stop
docker compose down
```

## Architecture

```
Generator ──→ Coordinator (O-RDC/FC) ──→ Zone 0  (9 nodes)
                                    ──→ Zone 1  (12 nodes)
                                    ──→ ...
                                    ──→ Zone 14 (6 nodes)
```

- **Zone services** simulate edge nodes: track container caches, process warm/cold starts
- **Coordinator** runs routing algorithm: O-RDC distributes by DIST weights, FC distributes evenly
- **Generator** triggers both algorithms sequentially, compares results

## Custom Parameters

```bash
# Edit generator command in docker-compose.yml, or exec into the container:
docker compose exec generator python main.py --alpha 2.0 --beta 0.5 --T 500
```

## API Endpoints

| Endpoint | Service | Description |
|---|---|---|
| `GET :8000/health` | Coordinator | Health check |
| `POST :8000/run` | Coordinator | Start simulation |
| `GET :8000/metrics` | Coordinator | Current metrics |
| `GET :8000/metrics/full` | Coordinator | All per-slot data |

## Data

The `data/` directory contains preprocessed Melbourne CBD edge computing data:
- 125 Optus base stations (from EUA dataset)
- 15 KMeans zones, 50 service types
- BASE_D=1255 ms, BASE_R=10 ms/slot
