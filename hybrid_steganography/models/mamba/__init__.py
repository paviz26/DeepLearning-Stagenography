"""Mamba-inspired feature mapping package."""

from .feature_mapper import FeatureMapper
from .mamba_block import MambaBlock, SelectiveStateSpaceBlock


class MambaFeatureMapper(FeatureMapper):
    """Compatibility alias used by the main model."""

    pass


__all__ = ["MambaFeatureMapper", "FeatureMapper", "MambaBlock", "SelectiveStateSpaceBlock"]
