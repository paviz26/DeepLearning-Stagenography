import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_decoder_range(image):
    """Map RGB image values from [0, 1] to a tanh decoder's [-1, 1] range."""
    return image.mul(2.0).sub(1.0)


# ------------------------------------------------------------
# Main loss used to train the steganography model.
# It combines three objectives:
# 1. keep the stego image close to the cover image
# 2. reconstruct the secret accurately
# 3. recover the secret even after image distortions
# ------------------------------------------------------------
class SteganographyLoss(nn.Module):

    def __init__(
        self,
        cover_weight=1.0,
        secret_weight=1.0,
        robustness_weight=1.0
    ):

        super().__init__()

        # Weighting factors for each loss term.
        self.cover_weight = cover_weight
        self.secret_weight = secret_weight
        self.robustness_weight = robustness_weight

    def forward(
        self,
        cover,
        stego,
        secret,
        recovered_secret,
        robust_recovered_secret=None
    ):

        # ----------------------------------------------------
        # 1. Cover fidelity loss
        # ----------------------------------------------------
        # This keeps the stego image visually close to the original cover image.
        cover_loss = F.mse_loss(
            stego,
            cover
        )

        # ----------------------------------------------------
        # 2. Secret reconstruction loss
        # ----------------------------------------------------
        # This measures how accurately the model can recover the secret image.
        secret_target = rgb_to_decoder_range(secret)
        secret_loss = F.mse_loss(recovered_secret, secret_target)

        # ----------------------------------------------------
        # 3. Robustness loss
        # ----------------------------------------------------
        # This measures whether the model can still recover the secret after the
        # stego image is attacked with noise, blur, or resizing.
        if robust_recovered_secret is not None:

            robustness_loss = F.mse_loss(
                robust_recovered_secret,
                secret_target
            )

        else:

            # If no attacked output is available, set robustness loss to zero.
            robustness_loss = torch.tensor(
                0.0,
                device=cover.device
            )

        # ----------------------------------------------------
        # Total objective
        # ----------------------------------------------------
        total_loss = (
            self.cover_weight
            * cover_loss
            + self.secret_weight
            * secret_loss
            + self.robustness_weight
            * robustness_loss
        )

        return {
            "total": total_loss,
            "cover": cover_loss,
            "secret": secret_loss,
            "robustness": robustness_loss,
        }
