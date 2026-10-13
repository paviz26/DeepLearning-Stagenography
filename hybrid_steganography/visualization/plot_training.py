from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_history(history, config):
    train_losses = history.get("train_loss", [])
    validation_losses = history.get("val_loss", [])
    if not train_losses or not validation_losses:
        raise ValueError("Training and validation loss histories must not be empty.")

    epochs = range(1, min(len(train_losses), len(validation_losses)) + 1)
    project_root = Path(config.get("project_root", Path(__file__).resolve().parents[1]))
    plots_dir = project_root / config.get("output", {}).get(
        "plots_dir", "results/plots"
    )
    plots_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(epochs, train_losses[:len(epochs)], label="Training loss")
    axis.plot(epochs, validation_losses[:len(epochs)], label="Validation loss")
    best_epoch = history.get("best_epoch")
    if isinstance(best_epoch, int) and 1 <= best_epoch <= len(validation_losses):
        axis.scatter(
            [best_epoch],
            [validation_losses[best_epoch - 1]],
            marker="*",
            s=150,
            label=f"Best epoch ({best_epoch})",
            zorder=3,
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training and validation loss")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    output_path = plots_dir / "loss_history.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path
