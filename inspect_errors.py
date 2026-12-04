import argparse
import json
from pathlib import Path

import torch
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import OmegaConf

from emg2qwerty import transforms, utils
from emg2qwerty.data import LabelData


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=15)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(Path.home() / "emg2qwerty" / "data"),
    )
    args = parser.parse_args()

    checkpoint = Path(args.ckpt).resolve()
    run_dir = checkpoint.parent.parent
    config_path = run_dir / "hydra_configs" / "config.yaml"

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    if not OmegaConf.has_resolver("cpus_per_task"):
        OmegaConf.register_new_resolver(
            "cpus_per_task", utils.cpus_per_task
        )

    cfg = OmegaConf.load(config_path)

    cfg.dataset.root = str(Path(args.data_root).resolve())
    cfg.num_workers = 1

    pl.seed_everything(cfg.seed, workers=True)

    print(f"Checkpoint: {checkpoint}")
    print(f"Configuration: {config_path}")
    print(f"Model: {cfg.module._target_}")
    print(f"Dataset root: {cfg.dataset.root}")

    def full_session_paths(dataset):
        return [
            Path(cfg.dataset.root) / f"{session['session']}.hdf5"
            for session in dataset
        ]

    def build_transform(configs):
        return transforms.Compose(
            [instantiate(config) for config in configs]
        )

    test_sessions = full_session_paths(cfg.dataset.test)

    for path in test_sessions:
        if not path.is_file():
            raise FileNotFoundError(path)

    datamodule = instantiate(
        cfg.datamodule,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        train_sessions=full_session_paths(cfg.dataset.train),
        val_sessions=full_session_paths(cfg.dataset.val),
        test_sessions=test_sessions,
        train_transform=build_transform(cfg.transforms.train),
        val_transform=build_transform(cfg.transforms.val),
        test_transform=build_transform(cfg.transforms.test),
        _convert_="object",
    )

    datamodule.setup("test")
    test_loader = datamodule.test_dataloader()

    module = instantiate(
        cfg.module,
        optimizer=cfg.optimizer,
        lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder,
        _recursive_=False,
    )

    model = module.load_from_checkpoint(
        str(checkpoint),
        map_location="cpu",
        optimizer=cfg.optimizer,
        lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder,
    )

    model.eval()
    results = []

    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["inputs"]
            targets = batch["targets"]
            input_lengths = batch["input_lengths"]
            target_lengths = batch["target_lengths"]

            emissions = model(inputs)

            T_diff = inputs.shape[0] - emissions.shape[0]
            emission_lengths = input_lengths - T_diff

            predictions = model.decoder.decode_batch(
                emissions=emissions.cpu().numpy(),
                emission_lengths=emission_lengths.cpu().numpy(),
            )

            targets = targets.cpu().numpy()
            target_lengths = target_lengths.cpu().numpy()

            for i, prediction in enumerate(predictions):
                reference = LabelData.from_labels(
                    targets[:target_lengths[i], i]
                )

                ref_text = reference.text
                pred_text = prediction.text

                sample = {
                    "sample": len(results) + 1,
                    "reference": ref_text,
                    "prediction": pred_text,
                }

                results.append(sample)

                if (
                    args.num_samples == 0
                    or len(results) <= args.num_samples
                ):
                    print(f"\nSAMPLE {sample['sample']}")
                    print(f"REF : {ref_text!r}")
                    print(f"PRED: {pred_text!r}")
                    print("-" * 60)

    output = {
        "checkpoint": str(checkpoint),
        "model": str(cfg.module._target_),
        "test_sessions": [
            str(session) for session in test_sessions
        ],
        "samples": results,
    }

    output_path = Path(args.output)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nTotal samples evaluated: {len(results)}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
