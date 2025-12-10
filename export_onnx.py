from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hex_nn.model import HexPolicyValueNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channels", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    model = HexPolicyValueNet(input_channels=args.channels, num_blocks=args.blocks)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    dummy = torch.zeros(1, args.channels, 11, 11, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["state"],
        output_names=["policy", "value"],
        dynamic_axes=None,
        opset_version=17,
    )
    print(f"Exported ONNX to {args.output}")


if __name__ == "__main__":
    main()
