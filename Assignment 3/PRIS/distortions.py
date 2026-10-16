"""Channel distortions matching Assignment 3/DenseJIN exactly."""

import torch
import torch.nn.functional as F


class DistortionPipeline:
    def __init__(self, config=None):
        attacks = (config or {}).get('attacks', {})
        # Match DenseJIN/config.py: JPEG off; Gaussian noise, blur, and resize on.
        self.jpeg_enabled = attacks.get('jpeg', False)
        self.noise_enabled = attacks.get('gaussian_noise', True)
        self.blur_enabled = attacks.get('blur', True)
        self.resize_enabled = attacks.get('resize', True)
        self.noise_std = float(attacks.get('noise_std', 0.01))
        self.blur_strength = float(attacks.get('blur_strength', 0.1))
        self.resize_scale = float(attacks.get('resize_scale', 0.9))

    def apply(self, image):
        output = image.clamp(0.0, 1.0)
        if self.noise_enabled:
            output = (output + torch.randn_like(output) * self.noise_std).clamp(0.0, 1.0)
        if self.blur_enabled:
            blurred = F.avg_pool2d(output, kernel_size=3, stride=1, padding=1,
                                   count_include_pad=False)
            output = torch.lerp(output, blurred, self.blur_strength)
        if self.resize_enabled:
            _, _, h, w = output.shape
            scale = min(max(self.resize_scale, 0.5), 1.0)
            small_size = (max(1, round(h * scale)), max(1, round(w * scale)))
            reduced = F.interpolate(output, size=small_size, mode='bilinear',
                                    align_corners=False, antialias=True)
            output = F.interpolate(reduced, size=(h, w), mode='bilinear',
                                   align_corners=False)
        return output.clamp(0.0, 1.0)
