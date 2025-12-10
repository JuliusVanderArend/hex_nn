from __future__ import annotations

from dataclasses import dataclass


def defaults() -> "TrainConfig":
    return TrainConfig()


@dataclass
class TrainConfig:
    run_name: str = "run_001"
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    num_blocks: int = 5
    num_channels: int = 6
    data_glob: str | None = None
    resume_checkpoint: str | None = None
    output_dir: str = "checkpoints"
