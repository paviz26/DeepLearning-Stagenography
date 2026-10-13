import torch


# ------------------------------------------------------------
# Utility to select CPU or CUDA.
# This is needed so the same code can run on laptops, desktops, and
# GPU-enabled machines without changing the training pipeline.
# ------------------------------------------------------------
def get_device(device_type="auto"):
    if device_type == "cpu":
        return torch.device("cpu")

    if device_type == "cuda":
        if not torch.cuda.is_available():
            print("CUDA requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")
