"""Models package."""

__all__ = [
    "HybridSteganography"
]


def __getattr__(name):
    if name == "HybridSteganography":
        from .hybrid_steganography import HybridSteganography

        return HybridSteganography
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")