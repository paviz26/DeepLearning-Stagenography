import torch
import torch.nn.functional as F


# Differentiable channel simulation for normalized [0,1] RGB image tensors.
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
        self.noise_std = float(attack_config.get("noise_std", 0.01))
        self.blur_strength = float(attack_config.get("blur_strength", 0.1))
        self.resize_scale = float(attack_config.get("resize_scale", 0.9))

    @staticmethod
    def _normalized(image):
        if not torch.is_floating_point(image):
            raise TypeError("distortion input must be a floating-point image")
        if not torch.isfinite(image).all():
            raise ValueError("distortion input contains NaN or infinite values")
        return image.clamp(0.0, 1.0)

    def gaussian_noise(self, image):
        noise = torch.randn_like(image) * self.noise_std
        return (image + noise).clamp(0.0, 1.0)

    def blur(self, image):
        blurred = F.avg_pool2d(
            image, kernel_size=3, stride=1, padding=1,
            count_include_pad=False,
        )
        return torch.lerp(image, blurred, self.blur_strength)

    def resize_attack(self, image):
        _, _, h, w = image.shape
        scale = min(max(self.resize_scale, 0.5), 1.0)
        small_size = (max(1, round(h * scale)), max(1, round(w * scale)))
        downsampled = F.interpolate(
            image,
            size=small_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return F.interpolate(
            downsampled,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

    def apply(self, image):
        output = self._normalized(image)

        if self.noise_enabled:
            output = self.gaussian_noise(output)

        if self.blur_enabled:
            output = self.blur(output)

        if self.resize_enabled:
            output = self.resize_attack(output)

        return output.clamp(0.0, 1.0)
