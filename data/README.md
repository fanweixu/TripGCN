# PeMS input data

**Source and credit.** Caltrans Performance Measurement System (PeMS).
Shiqi Zhang (2023), [TrafficDataSets, V1.0](https://doi.org/10.5281/zenodo.7816008),
Zenodo. The archive identifies the data license as
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
This data license covers the datasets and derived edge lists only.

Each directory contains an unmodified observation archive named after the
dataset, e.g. `PEMS04/PEMS04.npz`, and a converted `edges.csv`. All four NPZ
files match the checksums of the [Zenodo record](https://zenodo.org/records/7816008).
The PEMS04 and PEMS07 files also match the
[ASTGNN distribution](https://github.com/guoshnBJTU/ASTGNN/tree/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data).

If the arrays are missing, obtain the four NPZ files from the Zenodo record and
put each file in its matching folder under `data/`. To check all eight files,
run `sha256sum -c data/SHA256SUMS` from the repository root.

## Observations

The NPZ key `data` stores `[time, station, channel]` at five-minute intervals.
The first channel is traffic flow in vehicles per five minutes. Three-channel
arrays additionally store raw occupancy as a fraction in [0, 1] and speed in
mph, in that order. The loader derives calendar features from row positions.

| Dataset | Shape | Training windows | Validation windows | Test windows |
| --- | --- | ---: | ---: | ---: |
| PEMS03 | 26208 × 358 × 1 | 15,701 | 5,219 | 5,219 |
| PEMS04 | 16992 × 307 × 3 | 10,172 | 3,375 | 3,376 |
| PEMS07 | 28224 × 883 × 1 | 16,911 | 5,622 | 5,622 |
| PEMS08 | 17856 × 170 × 3 | 10,690 | 3,548 | 3,549 |

## Graph conversion

The CSV columns are `source,target,cost`. Each row gives one undirected pair in
zero-based NPZ station order. PEMS03 sensor IDs were mapped using the row order
in the archive's `PEMS03.txt`. The three other archives already use positional
indices. For each graph, both directions were filled in file order at float32
precision. Only the positive upper triangle was exported. Loading the CSV
reconstructs the original symmetric cost matrix exactly.

Two matrices are derived from the same costs.

1. **Adjacency** uses min–max scaling on positive costs. One pair per dataset
   becomes zero. The original model adds the identity twice and applies
   symmetric degree normalization. The resulting non-self edge counts are
   545, 339, 865 and 273 for PEMS03, PEMS04, PEMS07 and PEMS08, respectively.
2. **Distance proxy** uses the stored costs multiplied by 1,000 on PEMS03 and
   PEMS07 and by 1 on PEMS04 and PEMS08. The travel-weight calculation treats
   these values on a metre scale. No geographic distance correction is applied.
