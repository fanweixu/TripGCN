"""Train and evaluate TripGCN or TripGCN-Occ on a PeMS dataset."""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from dataset import SHAPES, load_graph, load_windows
from model import TripGCN, TripGCNOcc


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SHAPES, default="PEMS08")
    parser.add_argument("--speed-source", choices=("flow", "occupancy"), default="flow")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=16, help="Effective batch size")
    parser.add_argument("--micro-batch", type=int, help="4 for PEMS07, 16 for other datasets")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path, metavar="FILE", help="Test a saved checkpoint")
    mode.add_argument("--smoke", action="store_true", help="Check a few windows without saving")
    args = parser.parse_args()
    if args.speed_source == "occupancy" and SHAPES[args.dataset][2] == 1:
        parser.error("TripGCN-Occ needs PEMS04 or PEMS08. Use --speed-source flow instead.")
    if args.micro_batch is None:
        args.micro_batch = min(args.batch_size, 4 if args.dataset == "PEMS07" else 16)
    if min(args.epochs, args.patience, args.batch_size, args.micro_batch) < 1:
        parser.error("Epochs, patience and batch sizes must be positive.")
    if args.batch_size % args.micro_batch:
        parser.error("--micro-batch must divide --batch-size")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    return args


def train_epoch(model, loader, graph, mean, std, optimizer, effective_batch):
    model.train()
    device = graph[0].device
    seen, total = 0, 0.0
    optimizer.zero_grad(set_to_none=True)
    for x, y in loader:
        # Weight a partial final update by its actual number of windows.
        if seen % effective_batch == 0:
            group_size = min(effective_batch, len(loader.dataset) - seen)
        prediction = model(x.to(device).transpose(1, 2), *graph).transpose(1, 2)
        loss = F.l1_loss(prediction, (y.to(device) - mean) / std)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        (loss * len(x) / group_size).backward()
        seen += len(x)
        total += loss.item() * len(x)
        if seen % effective_batch == 0 or seen == len(loader.dataset):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return total / seen


@torch.no_grad()
def evaluate(model, loader, graph, mean, std):
    model.eval()
    absolute = squared = percentage = 0.0
    count = valid = 0
    for x, y in loader:
        pred = model(x.to(graph[0].device).transpose(1, 2), *graph).transpose(1, 2)
        forecast = pred.cpu() * std + mean
        if forecast.shape != y.shape or not torch.isfinite(forecast).all():
            raise ValueError("Invalid forecast shape or values")
        error = (forecast.double() - y.double()).abs()
        absolute += error.sum().item()
        squared += error.square().sum().item()
        count += y.numel()
        mask = y > 5
        percentage += (error[mask] / y[mask]).sum().item()
        valid += mask.sum().item()
    mape = 100 * percentage / valid if valid else float("nan")
    return absolute / count, math.sqrt(squared / count), mape


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    graph = tuple(t.to(args.device) for t in load_graph(args.dataset))
    splits, mean, std = load_windows(args.dataset, args.speed_source)
    network = TripGCN if args.speed_source == "flow" else TripGCNOcc
    model = network(SHAPES[args.dataset][1]).to(args.device)
    print(f"{network.__name__} {args.dataset} | {args.device} | "
          f"parameters={sum(p.numel() for p in model.parameters()):,} | "
          f"microbatch={args.micro_batch}", flush=True)

    if args.smoke:
        print("Smoke test only. Small subsets, no checkpoint or benchmark scores.")
        splits = {key: Subset(ds, range(3 if key == "train" else 2)) for key, ds in splits.items()}
    generator = torch.Generator()
    loaders = {
        key: DataLoader(ds, batch_size=args.micro_batch, shuffle=key == "train",
                        generator=generator if key == "train" else None,
                        pin_memory=graph[0].is_cuda)
        for key, ds in splits.items()
    }
    settings = dict(dataset=args.dataset, speed_source=args.speed_source, micro_batch=args.micro_batch)
    if args.evaluate:
        saved = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"Use checkpoint settings {saved['settings']}")
        model.load_state_dict(saved["model"])
        torch.set_rng_state(saved["test_rng"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_mae, best_epoch = math.inf, 0
        path = args.output / f"{args.dataset}-{args.speed_source}-seed{args.seed}.pt"
        epochs = 1 if args.smoke else args.epochs
        for epoch in range(1, epochs + 1):
            generator.manual_seed(args.seed * 1000003 + epoch)
            loss = train_epoch(model, loaders["train"], graph, mean, std, optimizer, args.batch_size)
            mae, _, _ = evaluate(model, loaders["valid"], graph, mean, std)
            if args.smoke:
                break
            print(f"Epoch {epoch:02d} | train L1={loss:.6f} | validation MAE={mae:.4f}", flush=True)
            if mae < best_mae:
                best_mae, best_epoch = mae, epoch
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=model.state_dict(), epoch=epoch, settings=settings,
                                test_rng=torch.get_rng_state()), path)
            if epoch - best_epoch >= args.patience:
                break
        if not args.smoke:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            # Replay the same ProbSparse sampling stream for separate evaluation.
            if best_epoch != epoch:
                saved["test_rng"] = torch.get_rng_state()
                torch.save(saved, path)
            print(f"Best epoch {best_epoch} | {path}")
    mae, rmse, mape = evaluate(model, loaders["test"], graph, mean, std)
    if args.smoke:
        print("OK: train update, validation and test inference.")
    else:
        print(f"Test MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.4f}%")


if __name__ == "__main__":
    main()
