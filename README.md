# TripGCN

**Trip-Aware Spatial-Temporal Graph Convolutional Network for Traffic Flow Forecasting**

TripGCN uses 12 five-minute observations at every station to forecast the next
12 traffic flow values in one forward pass. This repository contains the PyTorch
model, a single-model training and evaluation script, and four PeMS datasets.
It does not require pretrained weights or an external experiment framework.

## Quick start

Run these commands from the repository root. The CPU checks use Python 3.10,
PyTorch 2.7.0 and NumPy 1.26.4.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --dataset PEMS08 --device cpu --smoke
```

The smoke test makes one optimizer update with the default batch size, runs
validation and test inference, and writes no files. Normal training selects CUDA
when available. Use `--device cpu` to override it.

```bash
# TripGCN on any of the four datasets
python run.py --dataset PEMS08 --speed-source flow --seed 42

# Re-evaluate the checkpoint selected by validation MAE
python run.py --dataset PEMS08 --speed-source flow --evaluate checkpoints/PEMS08-flow-seed42.pt

# TripGCN-Occ requires observed occupancy in PEMS04 or PEMS08
python run.py --dataset PEMS04 --speed-source occupancy --seed 42
python run.py --help
```

Use `--output DIR` to keep separate training runs. Reusing a dataset, speed
source and seed in the same output directory replaces its checkpoint.
For evaluation, match the dataset, speed source and microbatch size used in
training. The checkpoint restores the CPU sampling state used by attention.

## Datasets and parameter counts

| Dataset | Steps | Stations | Undirected edges¹ | Raw channels | TripGCN | TripGCN-Occ |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| PEMS03 | 26,208 | 358 | 546 | Flow | 941,683 | — |
| PEMS04 | 16,992 | 307 | 340 | Flow, occupancy, speed | 805,666 | 805,653 |
| PEMS07 | 28,224 | 883 | 866 | Flow | 3,551,458 | — |
| PEMS08 | 17,856 | 170 | 274 | Flow, occupancy, speed | 543,311 | 543,298 |

¹ Stored station pairs before normalization, excluding self-loops. The last two
columns count trainable parameters. A dash means the data lack measured
occupancy. Neither model uses observed vehicle speed as an input.
See [data preparation and attribution](data/README.md) for source files,
channel units, graph construction and checksums.

## Architecture

[`model.py`](model.py) defines `TripGCN(nodes)` and `TripGCNOcc(nodes)`.
Pass `model(x, adjacency, distance)`, with both matrices shaped `[N,N]`.
The batch input has shape `[B,N,12,C]`. The output is standardized flow
`[B,N,12]`. Here `B` is the microbatch size and `N` is the station count.

| Component | Operation |
| --- | --- |
| Input | Standardized flow, five-minute slot, cyclic day index, and optionally raw occupancy |
| Identity embedding | Flow plus station, slot and day embeddings give 1 + 3 + 32 + 32 = 68 channels |
| Long-term paths | Depthwise preprocessing, width-3 convolution, two encoders with 4 attention heads, width 12 and dropout 0.1 |
| Short-term paths | Two gated paths per interaction block, temporal kernel width 5 |
| Graph propagation | Two layers, each combining 1 long-term and 64 short-term channels into 32 output channels |
| Readout | Gated fusion followed by a linear projection from 12 × 64 features to 12 forecasts |

The long-term encoders apply [ProbSparse attention](https://arxiv.org/abs/2012.07436)
over station tokens. Sampling also runs during evaluation.

### Speed and propagation weights

* **TripGCN** (`--speed-source flow`, default) projects each station's standardized
  history to a nonnegative score with a linear layer and ReLU. It averages scores
  across the microbatch, averages the two endpoint scores for each edge, and
  applies a sigmoid to obtain `C`. The proxy speed is `120 × (1 − ln(1 + C))` km/h.
  Predictions can depend on other windows in the same microbatch.
* **TripGCN-Occ** (`--speed-source occupancy`) uses the historical occupancy
  fraction of source station `j` at each step `t`. Its speed rule is
  `120 × (1 − P_j(t))` km/h. Occupancy enters only this rule.

For a message from source `j` to target `i`, the current-step weight is
`α = clip(1 − S[i,j] / ((v / 3.6) × 300), 0, 1)`. The preceding-step weight
is `β = 1 − α`. At zero speed the current weight is zero for positive
distances and one for self-loops. Each graph layer adds two learned residual
matrices before multiplying by the normalized adjacency. The first historical
step supplies its own predecessor. The edge costs are distance proxies and do
not establish measured route lengths or travel times.

## Training and evaluation

[`dataset.py`](dataset.py) splits time chronologically at 60% and 80%.
All 24 observations of each input–target pair stay within one split. Only
training flow determines the global mean and standard deviation. The day
index starts at zero and repeats every seven days.

| Setting | Default |
| --- | --- |
| Optimizer | Adam, learning rate 0.001, no weight decay |
| Objective | L1 on standardized flow, all 12 horizons |
| Effective batch | 16 windows, gradient norm clipped at 5 |
| Microbatch | 4 for PEMS07, 16 otherwise |
| Training limit | 50 epochs, early stop after 10 epochs without validation MAE improvement |
| Seed | 42, configurable with `--seed` (e.g. 7, 21, 42, 2024, 2025) |

[`run.py`](run.py) selects the checkpoint with the lowest validation MAE
before testing. MAE and RMSE use all test windows, stations and horizons in
vehicles per five minutes. MAPE uses only observations above five vehicles
per five minutes. The reported metrics aggregate individual observations
across batches, including the final partial batch.
