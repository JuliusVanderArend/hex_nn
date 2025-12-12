import argparse
import torch
import numpy as np
from hex_nn.model import HexPolicyValueNet

BOARD_SIZE = 11


def print_hex_grid(plane, label="Bitboard"):
    """
    Replicates the C++ Position::printBitboard visualization.
    plane: 11x11 numpy array or tensor
    """
    print(f"--- {label} ---")

    # Header: A B C ...
    header = " ".join([chr(ord('A') + i) for i in range(BOARD_SIZE)])
    print(f"    {header}")

    for r in range(BOARD_SIZE):
        # 1. Indent (Skew)
        print(" " * r, end="")

        # 2. Row Number (1-based, width 2)
        print(f"{r + 1:2d} ", end="")

        # 3. Content
        for c in range(BOARD_SIZE):
            # Check if stone exists (float 1.0)
            if plane[r][c] > 0.5:
                print("1 ", end="")
            else:
                print(". ", end="")
        print()  # Newline
    print()


def build_ladder_tensor():
    """
    Replicates the 'F-Column Ladder' scenario from the C++ Strategy Test.
    Red moves: F1, F2... F10
    Blue moves: A1, A2... A10
    """
    tensor = torch.zeros(1, 6, BOARD_SIZE, BOARD_SIZE, dtype=torch.float32)

    for row in range(10):
        # Red: Column F (Index 5)
        tensor[0, 0, row, 5] = 1.0

        # Blue: Column A (Index 0)
        tensor[0, 1, row, 0] = 1.0

    # Turn: Red's turn (Channel 2 = 1.0)
    tensor[0, 2, :, :] = 1.0

    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str, help="Path to .pt checkpoint file")
    args = parser.parse_args()

    # 1. Load Model
    device = torch.device("cpu")
    # Default config: 6 channels, 5 blocks
    model = HexPolicyValueNet(input_channels=6, num_blocks=5)

    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # 2. Build Input
    x = build_ladder_tensor()

    # --- VISUALIZE INPUT ---
    # Convert to numpy for printing
    red_plane = x[0, 0].numpy()
    blue_plane = x[0, 1].numpy()

    print("\nVISUAL VERIFICATION:")
    print_hex_grid(red_plane, "Red Stones (Channel 0)")
    print_hex_grid(blue_plane, "Blue Stones (Channel 1)")

    # 3. Run Inference
    with torch.no_grad():
        policy_logits, value = model(x)
        # Apply Softmax to see probabilities
        policy_probs = torch.softmax(policy_logits, dim=1)

    # 4. Analyze Results
    value_scalar = value.item()
    policy_arr = policy_probs.squeeze().numpy()

    winning_move_idx = 10 * BOARD_SIZE + 5  # 115 (F11)

    print("=" * 40)
    print("PYTHON REFERENCE OUTPUT")
    print("=" * 40)
    print(f"Predicted Value: {value_scalar:.6f}")
    print(f"Policy for F11 ({winning_move_idx}): {policy_arr[winning_move_idx]:.6f}")

    # Get Rank
    sorted_indices = np.argsort(policy_arr)[::-1]
    rank = np.where(sorted_indices == winning_move_idx)[0][0] + 1

    print(f"Rank of winning move: #{rank}")
    print("-" * 20)
    print("Top 5 Suggestions:")
    for i in range(5):
        idx = sorted_indices[i]
        prob = policy_arr[idx]

        # Format coordinate (e.g., F11)
        r, c = divmod(idx, BOARD_SIZE)
        coord = f"{chr(ord('A') + c)}{r + 1}"

        print(f"{i + 1}. {coord} (Index {idx}) -> {prob:.6f}")
    print("=" * 40)


if __name__ == "__main__":
    main()