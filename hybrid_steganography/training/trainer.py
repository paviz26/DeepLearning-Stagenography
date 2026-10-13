from pathlib import Path
import json
import os
import random
import time

import torch

from attacks.distortions import DistortionPipeline
from losses.steganography_loss import SteganographyLoss


# ------------------------------------------------------------
# Early stopping logic.
# Stops training when validation performance does not improve for too long.
# ------------------------------------------------------------
class EarlyStopping:

    def __init__(
        self,
        patience=10,
        min_delta=0.0
    ):

        self.patience = patience
        self.min_delta = min_delta

        # Best validation value seen so far.
        self.best_loss = float("inf")
        # Number of epochs without improvement.
        self.counter = 0

        self.should_stop = False

    def step(
        self,
        validation_loss
    ):

        # If the loss improves beyond the minimum threshold, reset the counter.
        if validation_loss < (
            self.best_loss - self.min_delta
        ):

            self.best_loss = validation_loss
            self.counter = 0
            return True

        # Otherwise, increase the patience counter.
        self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return False


# ------------------------------------------------------------
# Trainer class handles the entire training loop.
# It sets up optimizer, loss function, distortion attacks, and checkpointing.
# ------------------------------------------------------------
class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
        device
    ):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        training_config = config.get(
            "training",
            {}
        )
        self.training_config = training_config

        # Max epoch count is capped at 50 in this project.
        self.epochs = min(int(training_config.get("epochs", 50)), 50)

        optimizer_config = training_config.get("optimizer", {})

        self.learning_rate = optimizer_config.get("learning_rate", 1e-4)
        self.weight_decay = optimizer_config.get("weight_decay", 1e-5)

        early_stopping_config = training_config.get("early_stopping", {})
        self.patience = int(early_stopping_config.get(
            "patience", training_config.get("patience", 10)))

        self.min_delta = float(early_stopping_config.get(
            "min_delta", training_config.get("min_delta", 1e-4)))

        # Use Adam or AdamW depending on config.
        optimizer_class = torch.optim.Adam if optimizer_config.get("name", "AdamW").lower() == "adam" else torch.optim.AdamW
        trainable_parameters = [
            parameter for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise ValueError("The model has no trainable parameters.")
        self.trainable_parameters = trainable_parameters
        self.optimizer = optimizer_class(
            trainable_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # Build the composite steganography loss.
        loss_config = config.get("loss", {})
        self.criterion = SteganographyLoss(
            cover_weight=loss_config.get("lambda_cover", 1.0),
            secret_weight=loss_config.get("lambda_secret", 1.0),
            robustness_weight=loss_config.get("lambda_robust", 1.0))

        # Create the image-distortion pipeline used for robustness training.
        self.attacks = DistortionPipeline(
            config
        )

        self.early_stopping = EarlyStopping(
            patience=self.patience,
            min_delta=self.min_delta
        )

        # Directories for saving checkpoints and metrics.
        self.output_dir = (
            Path(__file__).resolve().parents[1]
            / config.get("output", {}).get("checkpoint_dir", "checkpoints")
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )
        self.metrics_dir = (
            Path(__file__).resolve().parents[1]
            / config.get("output", {}).get("metrics_dir", "results/metrics")
        )
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        # Resume from previous training state if checkpoint exists.
        self.start_epoch = 1
        self.history = self._empty_history()
        self.resume_train_state = None
        self._resume_if_available()

    @staticmethod
    def _empty_history():
        return {
            "train_loss": [], "val_loss": [],
            "train_cover_loss": [], "val_cover_loss": [],
            "train_secret_loss": [], "val_secret_loss": [],
            "train_robustness_loss": [], "val_robustness_loss": [],
            "epoch_time": [],
        }

    # --------------------------------------------------------
    # Resume training if a latest checkpoint exists.
    # --------------------------------------------------------
    def _resume_if_available(self):
        if not self.training_config.get("resume", True):
            return
        checkpoint_path = self.output_dir / "latest_model.pth"
        if not checkpoint_path.exists():
            return
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint.get("history", self.history)
        self.early_stopping.best_loss = checkpoint.get(
            "best_validation_loss", self.early_stopping.best_loss)
        self.early_stopping.counter = checkpoint.get(
            "early_stopping_counter", 0)
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        saved_sampler_epoch = int(checkpoint.get("sampler_epoch", 0))
        if checkpoint.get("status") == "in_epoch":
            self.start_epoch = int(checkpoint["epoch"])
            self.resume_train_state = checkpoint
            if batch_sampler is not None and hasattr(batch_sampler, "epoch"):
                batch_sampler.epoch = max(
                    saved_sampler_epoch - 1, 0
                )
            print(
                f"Resuming epoch {self.start_epoch} from training batch "
                f"{int(checkpoint['next_batch_index']) + 1} using {checkpoint_path}",
                flush=True,
            )
        else:
            self.start_epoch = int(checkpoint["epoch"]) + 1
            if batch_sampler is not None and hasattr(batch_sampler, "epoch"):
                batch_sampler.epoch = saved_sampler_epoch
            print(
                f"Resuming at epoch {self.start_epoch} using {checkpoint_path}",
                flush=True,
            )
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state"]]
            )

    # ========================================================
    # TRAIN ONE EPOCH
    # ========================================================

    # --------------------------------------------------------
    # Convert a batch into cover and secret tensors on the correct device.
    # --------------------------------------------------------
    def _unpack_batch(self, batch):
        if isinstance(batch, dict):
            if "cover" in batch and "secret" in batch:
                return batch["cover"].to(self.device), batch["secret"].to(self.device)
            raise KeyError("Batch dictionary must contain 'cover' and 'secret' keys.")

        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            cover, secret = batch[:2]
            return cover.to(self.device), secret.to(self.device)

        raise TypeError(f"Unsupported batch type: {type(batch).__name__}")

    # --------------------------------------------------------
    # One training epoch:
    #   1. forward pass
    #   2. attack stego image
    #   3. decode attacked stego image
    #   4. compute losses
    #   5. backprop + optimizer step
    # --------------------------------------------------------
    def _save_training_state(
        self,
        epoch,
        next_batch_index,
        batch_loss_totals,
    ):
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        checkpoint = {
            "status": "in_epoch",
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "batch_loss_totals": batch_loss_totals,
            "sampler_epoch": getattr(batch_sampler, "epoch", 1),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_validation_loss": self.early_stopping.best_loss,
            "early_stopping_counter": self.early_stopping.counter,
            "history": self.history,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "config": self.config,
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        self._atomic_save(checkpoint, self.output_dir / "latest_model.pth")

    @staticmethod
    def _atomic_save(checkpoint, path):
        temporary_path = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)

    def train_epoch(self, epoch):

        self.model.train()

        loss_names = ("total", "cover", "secret", "robustness")
        if self.resume_train_state is not None:
            totals = dict(self.resume_train_state["batch_loss_totals"])
            skip_batches = int(self.resume_train_state["next_batch_index"])
            self.resume_train_state = None
        else:
            totals = {name: 0.0 for name in loss_names}
            skip_batches = 0

        checkpoint_interval = max(
            int(self.training_config.get("checkpoint_every_batches", 10)), 1
        )
        num_batches = len(self.train_loader)
        if num_batches == 0:
            raise ValueError("Cannot train with an empty training DataLoader.")
        print(
            f"Epoch {epoch}/{self.epochs} started "
            f"({num_batches} batches; resuming after batch {skip_batches}).",
            flush=True,
        )

        for batch_index, batch in enumerate(self.train_loader):
            if batch_index < skip_batches:
                continue
            cover, secret = self._unpack_batch(batch)
            self.optimizer.zero_grad()

            # ------------------------------------------------
            # 1. Normal forward pass on clean stego image
            # ------------------------------------------------
            output = self.model(
                cover,
                secret
            )

            stego = output["stego"]
            recovered_secret = output["recovered_secret"]

            # ------------------------------------------------
            # 2. Apply robustness attack to stego image
            # ------------------------------------------------
            attacked_stego = self.attacks.apply(
                stego
            )

            # ------------------------------------------------
            # 3. Decode the attacked image to evaluate robustness
            # ------------------------------------------------
            robust_output = self.model(
                cover,
                secret,
                attacked_stego=attacked_stego
            )

            robust_recovered_secret = robust_output["recovered_secret"]

            # ------------------------------------------------
            # 4. Compute total composite loss
            # ------------------------------------------------
            losses = self.criterion(
                cover=cover,
                stego=stego,
                secret=secret,
                recovered_secret=recovered_secret,
                robust_recovered_secret=robust_recovered_secret
            )

            loss = losses["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss encountered: {loss.item()}."
                )

            # Backpropagate gradients.
            loss.backward()

            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(
                        f"Non-finite gradient encountered for parameter {name}."
                    )

            # Optional gradient clipping for stability.
            clip_config = self.training_config.get("gradient_clip", {})
            if clip_config.get("enabled", True):
                torch.nn.utils.clip_grad_norm_(
                    self.trainable_parameters,
                    max_norm=clip_config.get("max_norm", 1.0),
                    error_if_nonfinite=True,
                )

            # Update parameters.
            self.optimizer.step()

            for name in loss_names:
                totals[name] += float(losses[name].item())

            completed_batches = batch_index + 1
            if completed_batches % checkpoint_interval == 0:
                self._save_training_state(
                    epoch,
                    completed_batches,
                    totals,
                )

        return {
            name: value / num_batches
            for name, value in totals.items()
        }

    # ========================================================
    # VALIDATION
    # ========================================================

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        total_loss = 0.0

        cover_loss_total = 0.0
        secret_loss_total = 0.0
        robustness_loss_total = 0.0

        for batch in self.val_loader:

            cover, secret = self._unpack_batch(batch)

            output = self.model(
                cover,
                secret
            )

            stego = output["stego"]

            recovered_secret = output[
                "recovered_secret"
            ]

            attacked_stego = self.attacks.apply(
                stego
            )

            robust_output = self.model(
                cover,
                secret,
                attacked_stego=attacked_stego
            )

            robust_recovered_secret = (
                robust_output[
                    "recovered_secret"
                ]
            )

            losses = self.criterion(
                cover=cover,
                stego=stego,
                secret=secret,
                recovered_secret=recovered_secret,
                robust_recovered_secret=(
                    robust_recovered_secret
                )
            )

            if not torch.isfinite(losses["total"]):
                raise FloatingPointError(
                    f"Non-finite validation loss encountered: "
                    f"{losses['total'].item()}."
                )

            total_loss += (
                losses["total"].item()
            )

            cover_loss_total += (
                losses["cover"].item()
            )

            secret_loss_total += (
                losses["secret"].item()
            )

            robustness_loss_total += (
                losses["robustness"].item()
            )

        num_batches = len(
            self.val_loader
        )
        if num_batches == 0:
            raise ValueError("Cannot validate with an empty validation DataLoader.")

        return {
            "total": total_loss / num_batches,
            "cover": cover_loss_total / num_batches,
            "secret": secret_loss_total / num_batches,
            "robustness": (
                robustness_loss_total
                / num_batches
            )
        }

    # ========================================================
    # CHECKPOINT
    # ========================================================

    def save_checkpoint(
        self,
        epoch,
        validation_loss
    ):

        checkpoint_path = (
            self.output_dir
            / "best_model.pth"
        )

        checkpoint = {
                "epoch": epoch,
                "model_state_dict": (
                    self.model.state_dict()
                ),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
                "validation_loss": (
                    validation_loss
                ),
                "best_validation_loss": self.early_stopping.best_loss,
                "early_stopping_counter": self.early_stopping.counter,
                "history": self.history,
                "config": self.config,
            }
        self._atomic_save(checkpoint, checkpoint_path)

        return checkpoint_path

    def save_latest_checkpoint(self, epoch, validation_loss):
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        checkpoint = {
            "status": "epoch_complete",
            "epoch": epoch,
            "sampler_epoch": getattr(batch_sampler, "epoch", 0),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": self.early_stopping.best_loss,
            "early_stopping_counter": self.early_stopping.counter,
            "history": self.history,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "config": self.config,
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        self._atomic_save(checkpoint, self.output_dir / "latest_model.pth")

    def save_epoch_result(self, epoch, train_losses, val_losses, epoch_time):
        result = {
            "epoch": epoch,
            "train": train_losses,
            "validation": val_losses,
            "epoch_time": epoch_time,
            "best_validation_loss": self.early_stopping.best_loss,
            "early_stopping_counter": self.early_stopping.counter,
        }
        with open(
            self.metrics_dir / f"epoch_{epoch:03d}.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(result, file, indent=2)

    # ========================================================
    # TRAIN
    # ========================================================

    def train(self):

        history = self.history

        print()
        print("=" * 70)
        print("TRAINING")
        print("=" * 70)

        print(
            f"Epochs   : {self.epochs}"
        )

        print(
            f"Patience : {self.patience}"
        )

        print(
            f"LR       : {self.learning_rate}"
        )

        for epoch in range(
            self.start_epoch,
            self.epochs + 1
        ):

            start_time = time.time()

            train_losses = self.train_epoch(epoch)

            val_losses = self.validate()

            epoch_time = (
                time.time() - start_time
            )

            history["train_loss"].append(
                train_losses["total"]
            )

            history["val_loss"].append(
                val_losses["total"]
            )

            history["train_cover_loss"].append(
                train_losses["cover"]
            )

            history["val_cover_loss"].append(
                val_losses["cover"]
            )

            history["train_secret_loss"].append(
                train_losses["secret"]
            )

            history["val_secret_loss"].append(
                val_losses["secret"]
            )

            history[
                "train_robustness_loss"
            ].append(
                train_losses["robustness"]
            )

            history[
                "val_robustness_loss"
            ].append(
                val_losses["robustness"]
            )

            history["epoch_time"].append(
                epoch_time
            )

            self.history = history

            improved = (
                self.early_stopping.step(
                    val_losses["total"]
                )
            )

            if improved:

                history["best_epoch"] = epoch

                checkpoint = (
                    self.save_checkpoint(
                        epoch,
                        val_losses["total"]
                    )
                )

                checkpoint_message = (
                    f" | Best model saved"
                )

            else:

                checkpoint_message = ""

            self.save_latest_checkpoint(epoch, val_losses["total"])

            self.save_epoch_result(
                epoch,
                train_losses,
                val_losses,
                epoch_time,
            )

            print(
                f"Epoch {epoch}/{self.epochs} complete | "
                f"Train: "
                f"{train_losses['total']:.6f} | "
                f"Val: "
                f"{val_losses['total']:.6f} | "
                f"Time: "
                f"{epoch_time:.2f}s | "
                f"Patience: "
                f"{self.early_stopping.counter}/"
                f"{self.patience}"
                f"{checkpoint_message}",
                flush=True,
            )

            if self.early_stopping.should_stop:

                history["stopped_epoch"] = epoch

                print()
                print(
                    "Early stopping triggered."
                )

                print(
                    f"Best validation loss: "
                    f"{self.early_stopping.best_loss:.6f}"
                )

                break

        checkpoint_path = self.output_dir / "best_model.pth"
        history["completed_epochs"] = len(history["train_loss"])
        with open(
            self.metrics_dir / "training_history.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=2)
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Restored best checkpoint: {checkpoint_path}")

        return history
