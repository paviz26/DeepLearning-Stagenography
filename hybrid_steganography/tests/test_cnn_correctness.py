import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from attacks.distortions import DistortionPipeline
from datasets.cnn_dataset import PairedImageDataset, ShapeBatchSampler
from evaluation.cnn_evaluate import decoder_to_rgb
from losses.steganography_loss import SteganographyLoss
from main_cnn import configure_run_outputs
from training.trainer import Trainer


class TinySteganographyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, cover, secret, attacked_stego=None):
        stego = cover * self.scale
        recovered_secret = (secret * self.scale).clamp(-1, 1)
        return {
            "stego": stego if attacked_stego is None else attacked_stego,
            "recovered_secret": recovered_secret,
        }


class CNNCorrectnessTests(unittest.TestCase):
    def test_secret_loss_uses_decoder_tanh_range(self):
        secret = torch.tensor([0.0, 0.25, 0.75, 1.0]).reshape(1, 1, 2, 2)
        decoded = 2.0 * secret - 1.0

        losses = SteganographyLoss(
            cover_weight=0.0,
            secret_weight=1.0,
            robustness_weight=1.0,
        )(
            cover=torch.zeros_like(secret),
            stego=torch.zeros_like(secret),
            secret=secret,
            recovered_secret=decoded,
            robust_recovered_secret=decoded,
        )

        self.assertAlmostEqual(losses["secret"].item(), 0.0)
        self.assertAlmostEqual(losses["robustness"].item(), 0.0)
        self.assertGreater(F.mse_loss(decoded, secret).item(), 0.0)

    def test_decoder_output_maps_back_to_rgb_range(self):
        decoded = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
        rgb = decoder_to_rgb(decoded)
        self.assertTrue(
            torch.equal(rgb, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
        )
        self.assertGreaterEqual(rgb.min().item(), 0.0)
        self.assertLessEqual(rgb.max().item(), 1.0)

    def test_dataset_pairs_same_relative_names_without_resizing(self):
        with tempfile.TemporaryDirectory() as temp:
            split_root = Path(temp) / "train"
            split_root.mkdir()
            cover = np.full((13, 17, 3), 64, dtype=np.uint8)
            secret = np.full((13, 17, 3), 192, dtype=np.uint8)
            Image.fromarray(cover).save(split_root / "0001.png")
            Image.fromarray(secret).save(split_root / "0002.png")
            Image.fromarray(cover).save(split_root / "aug0001.png")

            dataset = PairedImageDataset(split_root, image_size=8)
            sample = dataset[0]

            self.assertEqual(tuple(sample["cover"].shape), (3, 8, 8))
            self.assertEqual(tuple(sample["secret"].shape), (3, 8, 8))
            self.assertEqual(len(dataset), 3)
            self.assertEqual(dataset.secret_files, [split_root / "0001.png", split_root / "0002.png"])
            self.assertEqual(dataset.pairs[0][1], split_root / "0002.png")
            self.assertNotEqual(dataset.pairs[0][0].stem, dataset.pairs[0][1].stem)

    def test_dataset_resizes_pair_images_to_configured_size(self):
        with tempfile.TemporaryDirectory() as temp:
            split_root = Path(temp) / "train"
            split_root.mkdir()
            for index in range(3):
                pixels = np.full((128 + index, 96, 3), index * 50, dtype=np.uint8)
                Image.fromarray(pixels).save(split_root / f"{index:04d}.png")
            dataset = PairedImageDataset(split_root, image_size=128)
            for sample in dataset:
                self.assertEqual(tuple(sample["cover"].shape), (3, 128, 128))
                self.assertEqual(tuple(sample["secret"].shape), (3, 128, 128))
                self.assertGreaterEqual(sample["cover"].min().item(), 0.0)
                self.assertLessEqual(sample["cover"].max().item(), 1.0)

    def test_enabled_distortions_change_stego_before_robustness_decode(self):
        torch.manual_seed(42)
        image = torch.rand(2, 3, 128, 128)
        pipeline = DistortionPipeline({
            "attacks": {
                "gaussian_noise": True,
                "blur": True,
                "resize": True,
            }
        })

        distorted = pipeline.apply(image)

        self.assertEqual(tuple(distorted.shape), tuple(image.shape))
        self.assertTrue(torch.isfinite(distorted).all())
        self.assertGreaterEqual(distorted.min().item(), 0.0)
        self.assertLessEqual(distorted.max().item(), 1.0)
        self.assertFalse(torch.equal(distorted, image))

    def test_shape_sampler_keeps_variable_images_in_compatible_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            split_root = Path(temp) / "train"
            split_root.mkdir()
            for index, size in enumerate(((8, 8), (8, 8), (9, 9), (9, 9), (9, 9))):
                pixels = np.zeros((size[0], size[1], 3), dtype=np.uint8)
                Image.fromarray(pixels).save(split_root / f"{index:04d}.png")
            dataset = PairedImageDataset(split_root, image_size=8)

            batches = list(ShapeBatchSampler(dataset, 2, shuffle=False))

            self.assertEqual([len(batch) for batch in batches], [2, 2, 1])
            for batch in batches:
                self.assertEqual(
                    len({dataset.image_sizes[index] for index in batch}), 1
                )

    def test_trainer_resumes_inside_interrupted_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            batch = {
                "cover": torch.full((1, 3, 4, 4), 0.5),
                "secret": torch.full((1, 3, 4, 4), 0.25),
            }
            second_batch = {
                "cover": torch.full((1, 3, 4, 4), 0.75),
                "secret": torch.full((1, 3, 4, 4), 0.8),
            }
            batches = [batch, second_batch]
            config = {
                "project_root": temp,
                "training": {
                    "epochs": 2,
                    "resume": False,
                    "checkpoint_every_batches": 1,
                    "optimizer": {"name": "AdamW", "learning_rate": 0.01},
                    "gradient_clip": {"enabled": True, "max_norm": 1.0},
                    "early_stopping": {"patience": 5},
                },
                "attacks": {
                    "gaussian_noise": False,
                    "blur": False,
                    "resize": False,
                },
                "output": {
                    "checkpoint_dir": str(Path(temp) / "checkpoints"),
                    "metrics_dir": str(Path(temp) / "metrics"),
                },
            }
            trainer = Trainer(
                TinySteganographyModel(),
                batches,
                batches,
                config,
                torch.device("cpu"),
            )

            first = batches[0]
            trainer.optimizer.zero_grad()
            output = trainer.model(first["cover"], first["secret"])
            loss = trainer.criterion(
                cover=first["cover"],
                stego=output["stego"],
                secret=first["secret"],
                recovered_secret=output["recovered_secret"],
            )["total"]
            loss.backward()
            trainer.optimizer.step()
            trainer._save_training_state(
                epoch=1,
                next_batch_index=1,
                batch_loss_totals={
                    "total": float(loss.item()),
                    "cover": 0.1,
                    "secret": 0.2,
                    "robustness": 0.0,
                },
            )
            checkpoint_model_scale = trainer.model.scale.detach().clone()

            resume_config = dict(config)
            resume_config["training"] = dict(config["training"], resume=True)
            resumed_trainer = Trainer(
                TinySteganographyModel(),
                batches,
                batches,
                resume_config,
                torch.device("cpu"),
            )

            self.assertEqual(resumed_trainer.start_epoch, 1)
            self.assertEqual(
                resumed_trainer.resume_train_state["next_batch_index"], 1
            )
            resumed_trainer.train_epoch(1)
            self.assertNotEqual(
                resumed_trainer.model.scale.detach().item(),
                checkpoint_model_scale.item(),
            )

    def test_training_prints_epoch_completion_and_saves_restart_state(self):
        with tempfile.TemporaryDirectory() as temp:
            batches = [{
                "cover": torch.full((1, 3, 4, 4), 0.5),
                "secret": torch.full((1, 3, 4, 4), 0.25),
            }]
            config = {
                "project_root": temp,
                "training": {
                    "epochs": 1,
                    "resume": False,
                    "optimizer": {"name": "AdamW", "learning_rate": 0.01},
                    "gradient_clip": {"enabled": True, "max_norm": 1.0},
                    "early_stopping": {"patience": 5},
                },
                "attacks": {
                    "gaussian_noise": False,
                    "blur": False,
                    "resize": False,
                },
                "output": {
                    "checkpoint_dir": str(Path(temp) / "checkpoints"),
                    "metrics_dir": str(Path(temp) / "metrics"),
                },
            }
            trainer = Trainer(
                TinySteganographyModel(),
                batches,
                batches,
                config,
                torch.device("cpu"),
            )

            output = io.StringIO()
            with redirect_stdout(output):
                trainer.train()

            self.assertIn("Epoch 1/1 complete", output.getvalue())
            self.assertTrue(
                (Path(temp) / "checkpoints" / "latest_model.pth").is_file()
            )
            self.assertTrue(
                (Path(temp) / "checkpoints" / "best_model.pth").is_file()
            )
            self.assertTrue(
                (Path(temp) / "metrics" / "training_history.json").is_file()
            )

    def test_run_configuration_reuses_the_active_incomplete_run(self):
        with tempfile.TemporaryDirectory() as temp:
            results_root = Path(temp) / "results_cnn"
            run_dir = results_root / "run_interrupted"
            run_dir.mkdir(parents=True)
            manifest = results_root / "active_run.json"
            manifest.write_text(
                json.dumps(
                    {"run_dir": str(run_dir), "training_complete": False}
                ),
                encoding="utf-8",
            )
            config = {}

            with patch("main_cnn.PROJECT_ROOT", Path(temp)):
                configured_run = configure_run_outputs(config)

            self.assertEqual(configured_run, run_dir)
            self.assertEqual(
                config["output"]["checkpoint_dir"],
                str(run_dir / "checkpoints"),
            )
