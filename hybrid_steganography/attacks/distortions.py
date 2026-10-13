import torch
import torch.nn.functional as F


# This class defines the real attack pipeline used during training.
# It simulates common image distortions so the model learns to recover the
# secret even when the stego image is degraded.
class DistortionPipeline:

    def __init__(
        self,
        config=None
    ):

        attack_config = {}
        if config is not None:
            attack_config = config.get("attacks", {})

        self.jpeg_enabled = attack_config.get("jpeg", True)
        self.noise_enabled = attack_config.get("gaussian_noise", True)
        self.blur_enabled = attack_config.get("blur", True)
        self.resize_enabled = attack_config.get("resize", True)

    def gaussian_noise(self, image, std=0.03): 
        noise = torch.randn_like(image) * std
        return torch.clamp(image + noise, 0.0, 1.0)

    def blur(self, image):
        return F.avg_pool2d(image, kernel_size=3, stride=1, padding=1)

    def resize_attack(self, image):
        _, _, h, w = image.shape
        downsampled = F.interpolate(
            image,
            size=(h // 2, w // 2),
            mode="bilinear",
            align_corners=False,
        )
        return F.interpolate(
            downsampled,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

    def apply(self, image):
        output = image

        if self.noise_enabled:
            output = self.gaussian_noise(output)

        if self.blur_enabled:
            output = self.blur(output)

        if self.resize_enabled:
            output = self.resize_attack(output)

        return torch.clamp(output, 0.0, 1.0)
