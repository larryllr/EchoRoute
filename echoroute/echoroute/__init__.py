"""
echoroute: Minimalist One-Click Drop-In Plugin for EchoRoute
(Strictly Causal Bounded Working-Set MoE Routing + EchoRoute-Prune + Zero-Copy Triton Active Dispatch).

Usage (1 line, strictly 2 clean presets):
    import echoroute

    handle = echoroute.enable(model)                 # preset="balanced" (default: universal lossless)
    handle = echoroute.enable(model, preset="fast")  # preset="fast" (high-throughput causal pruning)
"""
from .kernels import dispatch_moe_active, echoroute_triton, has_triton_fused_moe
from .plugin import EchoRouteHandle, calibrate_layer_scales, enable, wrap
from .router import PRESETS, EchoRouteConfig, echoroute_torch

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "EchoRouteConfig",
    "EchoRouteHandle",
    "__version__",
    "calibrate_layer_scales",
    "dispatch_moe_active",
    "echoroute_torch",
    "echoroute_triton",
    "enable",
    "has_triton_fused_moe",
    "wrap",
]
