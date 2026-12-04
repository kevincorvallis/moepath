"""SSD expert streaming for MoE models on mlx-lm and mlx-vlm."""

from importlib import import_module

from .stindex import SafetensorsIndex

__all__ = ["ExpertReader", "SafetensorsIndex", "StreamingSwitchMLP",
           "switch_forward"]


def __getattr__(name):
    # Planning or verifying an on-disk pack only needs the standard library.
    modules = {"StreamingSwitchMLP": ".pool", "switch_forward": ".pool",
               "ExpertReader": ".reader"}
    if name not in modules:
        raise AttributeError(name)
    attr = getattr(import_module(modules[name], __name__), name)
    globals()[name] = attr
    return attr
