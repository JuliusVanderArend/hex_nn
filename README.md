# hex_nn
This repository is a compact, end-to-end pipeline for training a policy/value neural network for the game of Hex from self-play data with pretraining using master/teacher game samples, validating it, checkpointing runs, and exporting the trained model to ONNX for lightweight inference with my runtime hex engine/search: https://github.com/JuliusVanderArend/hex. 

## Data pipeline

1. Generate training samples from the C++ agent:
   ```bash
   cd ../hex
   ./agents/Group49/build/Group49SelfPlay 50 20000 data/selfplay_20251210.jsonl
   ```
   Or use the MoHex teacher described below.
2. Install dependencies and this package:
   ```bash
   cd ../hex_nn
   pip install -e .
   ```
3. Train the model:
   ```bash
   # Automatically loads all .jsonl files from data/ folder
   python train.py --run-name run_001

   # Or specify files explicitly
   python train.py --data data/file1.jsonl data/file2.jsonl --run-name run_001
   ```
   Training output shows per-epoch stats: loss breakdown, policy accuracy, timing, and ETA:
   ```
   Epoch   1/50 | loss=1.23 (policy=0.91, value=0.32) | acc=45.2% | 12.3s | ETA: 10.1m [new best]
   ```
4. Export the best checkpoint to ONNX:
   ```bash
   python export_onnx.py checkpoints/run_001/best.pt models/hex_run_001.onnx
   ```

The dataset exposes 6 feature channels (red stones, blue stones, player-to-move plane,
last move, virtual top, virtual bottom), the target policy vector (length 121), and the outcome label.

## Using MoHex as a teacher

MoHex is built in `../benzene-vanilla-cmake` and exposes a GTP interface that the
`generate_data.py` script can drive to create high-quality self-play. Example one-off setup:

```bash
# Build the engine once
cd ../benzene-vanilla-cmake
cmake -S . -B build
cmake --build build -j8

# Generate 100 MoHex vs MoHex games with a fast 0.5s time limit per move
cd ../hex_nn
python generate_data.py \
  --engine ../benzene-vanilla-cmake/build/src/mohex/mohex \
  --engine-arg=--quiet \
  --gtp-command "param_mohex max_time 0.5" \
  --gtp-command "param_mohex max_games 1" \
  --games 100 \
  --output data/mohex_selfplay.jsonl
```

MoHex outputs the literal column letter `i`, so leave `--gtp-skip-i` unset when using it.
If you point `generate_data.py` at an engine that skips `i`, add the `--gtp-skip-i` flag so the coordinate parsing matches that convention.

Each `--gtp-command` is sent once after `boardsize`/`clear_board`, so you can tune search
limits, threads, or any other MoHex parameter that is available through the GTP shell.
Once the JSONL file lands in `data/`, it will be automatically picked up by `train.py`.
