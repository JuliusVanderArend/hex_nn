# hex_nn

Convolutional Neural Network for the Hex game.

## Data pipeline

1. Generate training samples from the C++ agent:
   ```bash
   cd ../hex
   ./agents/Group49/build/Group49SelfPlay 50 20000 data/selfplay_20251210.jsonl
   ```
2. Install dependencies and this package:
   ```bash
   cd ../hex_nn
   pip install -e .
   ```
3. Train the model:
   ```bash
   python train.py --data data/selfplay_20251210.jsonl --run-name run_001
   ```
4. Export the best checkpoint to ONNX:
   ```bash
   python export_onnx.py checkpoints/run_001/best.pt models/hex_run_001.onnx
   ```

The dataset exposes 6 feature channels (red stones, blue stones, player-to-move plane,
last move, virtual top, virtual bottom), the target policy vector (length 121), and the outcome label.
