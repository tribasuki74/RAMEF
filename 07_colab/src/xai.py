"""XAI attribution: Grad-CAM, Grad-CAM++, Integrated Gradients, LayerCAM, Score-CAM.

Each method is run on the manipulation logit of a trained checkpoint. Maps are
returned on the CAM native grid (7x7 for ConvNeXt-Tiny) or, for Integrated
Gradients, on the input grid (224x224). Variants and normalization are handled
by callers.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

from . import config
from .model import two_logit_wrapper


def _cam_layer(model: nn.Module):
    """Resolve the target layer string 'features[-1][-1]' on a ConvNeXt-Tiny."""
    parts = config.CAM_LAYER.split(".")
    layer = model
    for p in parts:
        if p.startswith("[") and p.endswith("]"):
            idx = int(p[1:-1])
            layer = layer[idx]
        else:
            layer = getattr(layer, p)
    return layer


def integrated_gradients(model: nn.Module, x: torch.Tensor,
                         steps: int = config.IG_STEPS) -> np.ndarray:
    """Signed IG map (channels) on the input grid. Returns shape (C, H, W)."""
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(model)
    raw = ig.attribute(x, baselines=torch.zeros_like(x), target=0,
                       n_steps=steps, internal_batch_size=8)
    return raw[0].detach().cpu().numpy()


def cam_map(model: nn.Module, x: torch.Tensor, method: str) -> np.ndarray:
    """Grad-CAM-family map for one input. Returns shape (H_native, W_native)."""
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM, ScoreCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam_types = {"Grad-CAM": GradCAM, "Grad-CAM++": GradCAMPlusPlus,
                 "LayerCAM": LayerCAM, "Score-CAM": ScoreCAM}
    layer = _cam_layer(model)
    wrapper = two_logit_wrapper(model)

    class _NativeCAM(cam_types[method]):
        def get_target_width_height(self, input_tensor):
            # ConvNeXt-Tiny final feature stage is 7x7 for 224x224 input.
            return (7, 7)

    with _NativeCAM(model=wrapper, target_layers=[layer]) as cam:
        z = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
    return z


def generate(model: nn.Module, x: torch.Tensor, method: str) -> dict:
    """Produce one attribution map. Returns dict with raw + positive variants."""
    if method == "Integrated Gradients":
        raw = integrated_gradients(model, x)
        z = np.maximum(raw, 0).mean(0)          # positive, channel-averaged
        return {"raw": raw, "positive": z}
    z = cam_map(model, x, method)
    return {"raw": z, "positive": np.maximum(z, 0)}
