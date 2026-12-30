"""Load the original PeMS arrays and build split-local forecast windows."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from model import SLOTS_PER_DAY, STEPS

DATA = Path(__file__).resolve().parent / "data"
# (time points, stations, raw channels)
SHAPES = {
    "PEMS03": (26208, 358, 1),
    "PEMS04": (16992, 307, 3),
    "PEMS07": (28224, 883, 1),
    "PEMS08": (17856, 170, 3),
}


def load_graph(name):
    nodes = SHAPES[name][1]
    edges = np.loadtxt(DATA / name / "edges.csv", delimiter=",", skiprows=1)
    i, j = edges[:, :2].astype(np.int64).T
    cost = edges[:, 2].astype(np.float32)
    if not (np.isfinite(edges).all() and (cost > 0).all()
            and (0 <= i).all() and (i < j).all() and (j < nodes).all()):
        raise ValueError(f"Invalid edges in {name}")
    distance = np.zeros((nodes, nodes), dtype=np.float32)
    distance[i, j] = distance[j, i] = cost

    # Match the original two self-loop additions and float64 degree scaling.
    scaled = (cost - cost.min()) / (cost.max() - cost.min())
    adjacency = 2 * np.eye(nodes, dtype=np.float64)
    adjacency[i, j] = adjacency[j, i] = scaled
    scale = np.reciprocal(np.sqrt(adjacency.sum(axis=1)))
    adjacency = scale[:, None] * adjacency * scale[None, :]
    if name in ("PEMS03", "PEMS07"):
        distance *= 1000
    return torch.from_numpy(adjacency.astype(np.float32)), torch.from_numpy(distance)


class Windows(Dataset):
    """Return [12,N,C] inputs and [12,N] future flow in vehicles per 5 min."""

    def __init__(self, features, flow):
        self.features = features
        self.flow = flow

    def __len__(self):
        return len(self.flow) - 2 * STEPS + 1

    def __getitem__(self, start):
        end = start + STEPS
        return self.features[start:end], self.flow[end:end + STEPS]


def load_windows(name, speed_source):
    with np.load(DATA / name / f"{name}.npz", allow_pickle=False) as archive:
        raw = archive["data"]
    if raw.shape != SHAPES[name] or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite {name} observations of shape {SHAPES[name]}")
    flow = raw[..., 0].astype(np.float32)
    total, nodes = flow.shape
    train_end, val_end = int(total * 0.6), int(total * 0.8)
    mean, std = float(flow[:train_end].mean()), float(flow[:train_end].std())
    if std <= 0:
        raise ValueError("Training flow has zero variance")

    use_occ = speed_source == "occupancy"
    x = np.empty((total, nodes, 4 if use_occ else 3), dtype=np.float32)
    x[..., 0] = (flow - mean) / std
    time = np.arange(total)
    # The benchmark stores the slot as a float32 day fraction before rescaling.
    x[..., 1] = ((time % SLOTS_PER_DAY) / SLOTS_PER_DAY)[:, None]
    x[..., 1] *= SLOTS_PER_DAY
    x[..., 2] = ((time // SLOTS_PER_DAY) % 7)[:, None]
    if use_occ:
        if raw.shape[2] < 2 or raw[..., 1].min() < 0 or raw[..., 1].max() > 1:
            raise ValueError("TripGCN-Occ requires raw occupancy fractions in [0,1].")
        x[..., 3] = raw[..., 1]

    features, labels = torch.from_numpy(x), torch.from_numpy(flow)
    bounds = {"train": (0, train_end), "valid": (train_end, val_end), "test": (val_end, total)}
    splits = {key: Windows(features[a:b], labels[a:b]) for key, (a, b) in bounds.items()}
    return splits, mean, std
