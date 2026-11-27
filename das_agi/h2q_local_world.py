"""Action-conditioned orientation prediction with a read-only context memory."""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from ._h2q_sources.evo.world import H2QWorldModelPredictor
from ._h2q_sources.micro.tcrh_layer import Topological_Hash_Encoder
from .rotation_memory import compose


def features(w, a, context):
    return np.concatenate((w / .2, a, context), axis=-1)


class EvoStep(nn.Module):
    """Query the upstream scalar head for each component of a local rotation vector."""

    def __init__(self):
        super().__init__()
        self.head = H2QWorldModelPredictor(manifold_dim=3, hidden_dim=48)

    def forward(self, x):
        # 8 conditioning features + 3 axis indicators + one padding slot = 3 x 4.
        batch = len(x)
        axis = torch.eye(3, dtype=x.dtype, device=x.device).expand(batch, -1, -1)
        inp = torch.cat((x[:, None].expand(-1, 3, -1), axis,
                         x.new_zeros(batch, 3, 1)), dim=-1)
        return self.head(inp.reshape(-1, 3, 4)).reshape(batch, 3)

    @torch.inference_mode()
    def predict(self, x):
        return self(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(float) * .2


class ResidualBank:
    def __init__(self, encoder, keys, residuals):
        self.encoder = encoder
        self.keys = np.asarray(keys)
        self.residuals = np.asarray(residuals)
        if self.keys.ndim != 2 or self.keys.shape[1] != 2 or not len(self.keys):
            raise ValueError("Expected a nonempty bank of 2D contexts")
        if self.residuals.shape != (len(self.keys), 3):
            raise ValueError("Expected one 3-vector per context")
        self.sig, self.tags = self.encode(self.keys)

    @staticmethod
    def new_encoder():
        return Topological_Hash_Encoder(2, hash_dim=16, num_buckets=4)

    @torch.inference_mode()
    def encode(self, x):
        sig, tags = self.encoder(torch.tensor(x, dtype=torch.float32)[:, None])
        return sig[:, 0].numpy(), tags[:, 0].numpy()

    def query(self, keys, mode):
        if mode == "off":
            return np.zeros((len(keys), 3))
        if mode == "nearest":
            return self.residuals[np.argmax(keys @ self.keys.T, axis=1)]
        if mode != "hash":
            raise ValueError(f"Unknown routing mode {mode}")
        sig, tag = self.encode(keys)
        mask = ((tag[:, None] == self.tags[None]) &
                ((sig[:, None] != self.sig[None]).sum(-1) <= 2))
        # No matching historical context: use the base dynamics without correction.
        return (mask @ self.residuals) / mask.sum(1, keepdims=True).clip(min=1)


def exp_rotation(v):
    """Rotation vector (not half-angle) to scalar-first unit quaternion."""
    half = np.linalg.norm(v, axis=-1, keepdims=True) / 2
    return np.concatenate((np.cos(half), .5 * v * np.sinc(half / np.pi)), axis=-1)


def rollout(predict: Callable, q0, w0, actions, context, correction, *, additive=False):
    """Predict all future orientations from initial state, context and proposed actions only."""
    if (actions.ndim != 3 or actions.shape[2] != 3 or actions.shape[1] == 0
            or q0.shape != (len(actions), 4) or w0.shape != (len(actions), 3)
            or context.shape != (len(actions), 2) or correction.shape != w0.shape):
        raise ValueError("Incompatible initial state, action, context or correction dimensions")
    w, q, accum = w0, q0, np.zeros_like(w0)
    result = []
    for a in actions.swapaxes(0, 1):
        w = predict(features(w, a, context)) + correction
        if additive:
            accum = accum + w
            q = compose(q0, exp_rotation(accum))
        else:
            q = compose(q, exp_rotation(w))
        result.append(q)
    return np.stack(result, axis=1)
