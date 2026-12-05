# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os
import pprint
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import pytorch_lightning as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from emg2qwerty import transforms, utils
from emg2qwerty.transforms import Transform


log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../config", config_name="base")
def main(config: DictConfig):
    log.info(f"\nConfig:\n{OmegaConf.to_yaml(config)}")
    start_time = time.time()

    # Add working dir to PYTHONPATH
    working_dir = get_original_cwd()
    python_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if working_dir not in python_paths:
        python_paths.append(working_dir)
        os.environ["PYTHONPATH"] = os.pathsep.join(python_paths)

    # Seed for determinism. This seeds torch, numpy and python random modules
    # taking global rank into account (for multi-process distributed setting).
    # Additionally, this auto-adds a worker_init_fn to train_dataloader that
    # initializes the seed taking worker_id into account per dataloading worker
    # (see `pl_worker_init_fn()`).
    pl.seed_everything(config.seed, workers=True)

    # Helper to instantiate full paths for dataset sessions
    def _full_session_paths(dataset: ListConfig) -> list[Path]:
        sessions = [session["session"] for session in dataset]
        return [
            Path(config.dataset.root).joinpath(f"{session}.hdf5")
            for session in sessions
        ]

    # Optional subset of training sessions (indices into dataset.train), for the
    # training-data efficiency experiments. Val/test sessions are never touched.
    train_sessions = _full_session_paths(config.dataset.train)
    subset = config.get("train_session_subset")
    if subset is not None:
        train_sessions = [train_sessions[i] for i in subset]
        log.info(f"Training on {len(train_sessions)} sessions: {list(subset)}")

    # Helper to instantiate transforms
    def _build_transform(configs: Sequence[DictConfig]) -> Transform[Any, Any]:
        return transforms.Compose([instantiate(cfg) for cfg in configs])

    # Instantiate LightningModule
    log.info(f"Instantiating LightningModule {config.module}")
    module = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    if config.checkpoint is not None:
        log.info(f"Loading module from checkpoint {config.checkpoint}")
        module = module.load_from_checkpoint(
            config.checkpoint,
            optimizer=config.optimizer,
            lr_scheduler=config.lr_scheduler,
            decoder=config.decoder,
        )

    # Instantiate LightningDataModule
    log.info(f"Instantiating LightningDataModule {config.datamodule}")
    datamodule = instantiate(
        config.datamodule,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_sessions=train_sessions,
        val_sessions=_full_session_paths(config.dataset.val),
        test_sessions=_full_session_paths(config.dataset.test),
        train_transform=_build_transform(config.transforms.train),
        val_transform=_build_transform(config.transforms.val),
        test_transform=_build_transform(config.transforms.test),
        _convert_="object",
    )

    # Instantiate callbacks
    callback_configs = config.get("callbacks", [])
    callbacks = [instantiate(cfg) for cfg in callback_configs]

    # Initialize trainer
    trainer = pl.Trainer(
        **config.trainer,
        callbacks=callbacks,
    )

    if config.train:
        # Check if a past checkpoint exists to resume training from
        # (in the run dir: Hydra does not chdir into it, so not Path.cwd())
        checkpoint_dir = Path(HydraConfig.get().runtime.output_dir) / "checkpoints"
        resume_from_checkpoint = utils.get_last_checkpoint(checkpoint_dir)
        if resume_from_checkpoint is not None:
            log.info(f"Resuming training from checkpoint {resume_from_checkpoint}")

        # Train
        trainer.fit(module, datamodule, ckpt_path=resume_from_checkpoint)

        # Load best checkpoint
        module = module.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path
        )

    # Test-time chunking can be changed when re-evaluating a checkpoint.
    if "test_chunk_frames" in module.hparams:
        module.hparams.test_chunk_frames = config.module.get("test_chunk_frames")
        module.hparams.test_chunk_context = config.module.get("test_chunk_context")

    # Validate and test on the best checkpoint (if training), or on the
    # loaded `config.checkpoint` (otherwise)
    val_metrics = trainer.validate(module, datamodule)

    # Also decode the val sessions exactly like the test sessions (whole session,
    # or chunks for chunked models), so val and test use the same protocol.
    test_sessions = datamodule.test_sessions
    datamodule.test_sessions = datamodule.val_sessions
    module.test_output_name = "valfull_outputs"
    valfull_metrics = [
        {k.replace("test/", "valfull/"): v for k, v in m.items()}
        for m in trainer.test(module, datamodule)
    ]
    datamodule.test_sessions = test_sessions
    module.test_output_name = "test_outputs"

    test_metrics = trainer.test(module, datamodule)

    results = {
        "val_metrics": val_metrics,
        "valfull_metrics": valfull_metrics,
        "test_metrics": test_metrics,
        "best_checkpoint": (
            trainer.checkpoint_callback.best_model_path if config.train else config.checkpoint
        ),
        "num_params": sum(p.numel() for p in module.parameters()),
        "train_seconds": time.time() - start_time,
        "epochs_trained": trainer.current_epoch if config.train else None,
        # Actual optimizer steps and amount of training data, so runs on session
        # subsets can be compared at equal steps / plotted against minutes of data.
        "optimizer_steps": trainer.global_step if config.train else None,
        "train_windows": len(datamodule.train_dataset) if config.train else None,
        "train_minutes": (
            sum(d.session_length for d in datamodule.train_dataset.datasets) / 2000 / 60
            if config.train else None
        ),
        "overrides": list(HydraConfig.get().overrides.task),
    }
    pprint.pprint(results, sort_dicts=False)
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    OmegaConf.register_new_resolver("cpus_per_task", utils.cpus_per_task)
    main()
