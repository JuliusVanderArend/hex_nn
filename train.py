from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from hex_nn.config import defaults
from hex_nn.dataset import HexDataset
from hex_nn.model import HexPolicyValueNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Hex policy/value network")
    parser.add_argument("--data", nargs="+", help="JSONL files with self-play samples (default: all .jsonl files in data/)")
    parser.add_argument("--data-dir", default="data", help="Directory to scan for .jsonl files (default: data)")
    parser.add_argument("--run-name", default="run_001")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--num-blocks", type=int, default=5)
    parser.add_argument("--channels", type=int, default=6)
    parser.add_argument("--output-dir", default="checkpoints")
    return parser.parse_args()


def save_checkpoint(path: Path, model: nn.Module, optimizer: optim.Optimizer, epoch: int, best_loss: float) -> None:
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_loss": best_loss,
    }
    torch.save(payload, path)

def get_best_device() -> torch.device:
    # Prefer Apple Silicon (MPS) if available, then CUDA, otherwise CPU.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()

    # Determine data files to use
    if args.data:
        data_files = [Path(p) for p in args.data]
    else:
        data_dir = Path(args.data_dir)
        data_files = sorted(data_dir.glob("*.jsonl"))
        if not data_files:
            print(f"No .jsonl files found in {data_dir}")
            return

    print(f"Loading data from {len(data_files)} file(s):")
    for f in data_files:
        print(f"  - {f}")

    dataset = HexDataset(data_files)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    device = get_best_device()
    print("using device: " + device.type)
    print(
        f"training on {len(dataset)} samples, {len(loader)} batches of size {args.batch_size} on {device}"
    )
    model = HexPolicyValueNet(input_channels=args.channels, num_blocks=args.num_blocks).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion_policy = nn.CrossEntropyLoss()
    criterion_value = nn.MSELoss()

    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = state["epoch"] + 1
        best_loss = state.get("best_loss", best_loss)

    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        for states, policies, values in loader:
            states = states.to(device)
            policies = policies.to(device)
            values = values.to(device)

            optimizer.zero_grad()
            policy_logits, value_pred = model(states)
            policy_loss = criterion_policy(policy_logits, policies.argmax(dim=1))
            value_loss = criterion_value(value_pred, values)
            loss = policy_loss + value_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * states.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch+1}/{args.epochs} loss={avg_loss:.4f}")

        checkpoint_path = output_dir / f"epoch_{epoch+1}.pt"
        save_checkpoint(checkpoint_path, model, optimizer, epoch, best_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, best_loss)


if __name__ == "__main__":
    main()
