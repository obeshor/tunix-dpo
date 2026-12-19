"""Unit tests for tunix_dpo.training config, dataset, logger, and optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pytest

from tunix_dpo.training.config import TrainingConfig
from tunix_dpo.training.dataset import DataLoader, HHRLHFDataset
from tunix_dpo.training.logger import TrajectoryLogger
from tunix_dpo.training.train import load_config


class _StubTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(len(w) + 3, 99) for w in text.split()]


class TestConfigLoading:
    def test_load_config_and_cli_overrides(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(
            "model:\n  max_seq_len: 512\ntraining:\n  beta: 0.1\n",
            encoding="utf-8",
        )
        cfg = load_config(
            cfg_file,
            [
                "training.beta=0.25",
                "training.num_epochs=3",
                "training.log_sft_loss=false",
                "model.dtype=float32",
            ],
        )
        assert cfg.model.max_seq_len == 512
        assert cfg.model.dtype == "float32"
        assert cfg.training.beta == pytest.approx(0.25)
        assert cfg.training.num_epochs == 3
        assert cfg.training.log_sft_loss is False

    def test_invalid_override_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text("{}\n", encoding="utf-8")
        with pytest.raises(click.BadParameter):
            load_config(cfg_file, ["unknown.field=1"])
        with pytest.raises(click.BadParameter):
            load_config(cfg_file, ["missing_equals"])


class TestDatasetAndLoader:
    def test_dataset_dtypes_and_response_mask(self, dpo_jsonl_file: Path) -> None:
        ds = HHRLHFDataset(dpo_jsonl_file, _StubTokenizer(), max_seq_len=32)
        assert len(ds) == 5
        item = ds[0]
        assert item["chosen_ids"].shape == (32,)
        assert item["chosen_ids"].dtype == np.int64
        assert item["chosen_mask"].dtype == np.int32
        # Prompt tokens must be masked out (0); response tokens must be masked in (1).
        assert item["chosen_mask"][0] == 0
        assert int(item["chosen_mask"].sum()) > 0

    def test_dataloader_drop_last(self, dpo_jsonl_file: Path) -> None:
        ds = HHRLHFDataset(dpo_jsonl_file, _StubTokenizer(), max_seq_len=16)
        loader_drop = DataLoader(ds, batch_size=2, drop_last=True)
        assert len(loader_drop) == 2
        batches = list(loader_drop)
        assert len(batches) == 2
        assert batches[0]["chosen_ids"].shape == (2, 16)

        loader_keep = DataLoader(ds, batch_size=2, drop_last=False)
        assert len(loader_keep) == 3
        assert len(list(loader_keep)) == 3


class TestTrajectoryLogger:
    def test_jsonl_sidecar_written(self, tmp_path: Path) -> None:
        with TrajectoryLogger(tmp_path / "logs") as tlog:
            tlog.log(0, {"event": "start", "total_steps": 10})
            tlog.log(1, {"loss": 0.6931, "reward_acc": 0.55})

        lines = (tmp_path / "logs" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        second = json.loads(lines[1])
        assert first["event"] == "start"
        assert second["step"] == 1
        assert second["loss"] == pytest.approx(0.6931)


class TestOptaxSchedule:
    def test_zero_warmup_starts_at_peak_lr(self) -> None:
        pytest.importorskip("optax")
        from tunix_dpo.training.optimizer import make_lr_schedule

        cfg = TrainingConfig(learning_rate=1e-4, warmup_steps=0, lr_schedule="cosine")
        sched = make_lr_schedule(cfg, total_steps=100)
        assert float(sched(0)) == pytest.approx(1e-4)

    def test_constant_schedule(self) -> None:
        pytest.importorskip("optax")
        from tunix_dpo.training.optimizer import make_lr_schedule

        cfg = TrainingConfig(learning_rate=5e-5, lr_schedule="constant")
        sched = make_lr_schedule(cfg, total_steps=50)
        assert float(sched(0)) == pytest.approx(5e-5)
        assert float(sched(49)) == pytest.approx(5e-5)
