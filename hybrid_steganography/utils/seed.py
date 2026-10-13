import random

import torch


# ------------------------------------------------------------
# Deterministic seeding utility.
# It keeps random behavior repeatable across runs so experiments can be
# compared fairly. This matters a lot in steganography training because
# random initialization and data order can otherwise change the outcome.
# ------------------------------------------------------------
def set_seed(seed_value=42):
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
