# hex_nn

Convolutional Neural Network for the Hex game.

## Data pipeline

1. Generate training samples from the C++ agent:
   ```bash
   cd ../hex
   ./agents/Group49/build/Group49SelfPlay 50 20000 /tmp/selfplay.jsonl
   ```
2. Install dependencies (inside this repo):
   ```bash
   pip install -e .
   ```
3. Load the dataset in Python:
   ```python
   from pathlib import Path
   from hex_nn import HexDataset

   dataset = HexDataset([Path("/tmp/selfplay.jsonl")])
   state, policy, value = dataset[0]
   ```

The dataset exposes 3 feature channels (red stones, blue stones, player-to-move plane),
the target policy vector (length 121), and the outcome label.
