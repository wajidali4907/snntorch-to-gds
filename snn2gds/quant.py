"""Fixed-point helpers shared by training, export, and the bit-exact reference.

Conventions (all integers are in units of 2^-f):
  w_int     = clamp(round(w * 2^f), -2^(bw-1), 2^(bw-1)-1)
  theta_int = round(theta * 2^f)
  U is a bu-bit two's-complement register.

Per time step (matches snnTorch Leaky, reset_mechanism="subtract", with a
floor-to-grid state quantizer applied after the update):
  s_prev = U > theta_int
  U      = U - ceil(U / 2^k) + I - theta_int * s_prev
         = U + ((-U) >>> k) + I - theta_int * s_prev
  s      = U > theta_int

"""
from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------- STE ops
# Straight-through estimators: the forward pass rounds/floors, the backward pass
# treats the op as identity so gradients reach the underlying float values.

class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # torch.round uses round-half-to-even, same as np.round in weight_to_int,
        # so training and export agree on ties such as 2.5 -> 2.
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


class _FloorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.floor(x)

    @staticmethod
    def backward(ctx, g):
        return g


def quantize_weight(w: torch.Tensor, bw: int, f: int) -> torch.Tensor:
    """Fake-quantize weights to the bw-bit / f-fractional-bit grid (STE)."""
    scale = 2.0 ** f
    lo, hi = -(2 ** (bw - 1)), 2 ** (bw - 1) - 1    # signed bw-bit range
    q = _RoundSTE.apply(w * scale)                  # to integer units
    # clamp has zero gradient outside [lo, hi], so saturated weights stop receiving
    # task-loss gradient (the STE only passes gradient through the rounding step).
    q = torch.clamp(q, lo, hi)
    return q / scale                                # back to float units, now on the grid


def make_state_quant(f: int):
    """Membrane state quantizer passed to snn.Leaky(state_quant=...): floor to 2^-f grid."""
    scale = 2.0 ** f

    def state_quant(mem: torch.Tensor) -> torch.Tensor:
        # Bit-exact agreement with int_forward relies on float32 representing every
        # intermediate (beta*U, I, theta) exactly, which holds while values fit in the
        # 24-bit mantissa. A tiny negative float error just below an integer would
        # otherwise floor to the next integer down.
        return _FloorSTE.apply(mem * scale) / scale

    return state_quant


def weight_to_int(w: np.ndarray, bw: int, f: int) -> np.ndarray:
    """Export-side version of quantize_weight: returns the integer codes written into the RTL.
    Apply the prune mask to w before calling this, as QLinear.qweight() does."""
    lo, hi = -(2 ** (bw - 1)), 2 ** (bw - 1) - 1
    return np.clip(np.round(w * 2.0 ** f), lo, hi).astype(np.int64)


# ------------------------------------------------- bit-exact integer model
def wrap(x: np.ndarray, bits: int) -> np.ndarray:
    """Two's-complement wrap to `bits` bits (what the RTL register does)."""
    m = 1 << bits
    # Shift into [0, m), take the modulus, shift back to [-m/2, m/2).
    return ((x + (m >> 1)) % m) - (m >> 1)


def int_forward(spikes_in: np.ndarray, weights: list[np.ndarray], theta_int: int,
                k: int, bu: int):
    """Integer reference model.

    spikes_in: [T, B, N_in] in {0,1}
    weights:   list of integer matrices, layer l has shape [N_out, N_in]
    Returns (list of per-layer spike arrays [T, B, N_l], overflow flag).

    The loops run layer-outer, time-inner, while SNN.forward runs time-outer.
    Both orders give the same result because the network is feedforward: layer l
    at step t depends only on layer l-1 at step t and its own state at step t-1.

    The update is computed at full int64 width and wrapped once into bu bits. Since
    two's-complement arithmetic is modular, this equals an RTL datapath that wraps
    every intermediate add to bu bits. `overflow` is True if any wrap changed a value,
    meaning the hardware would diverge from the float model for this input.
    """
    T, B, _ = spikes_in.shape
    layer_spikes = []
    x = spikes_in.astype(np.int64)
    overflow = False
    for W in weights:
        n_out = W.shape[0]
        U = np.zeros((B, n_out), dtype=np.int64)    # membrane register, reset to 0 per sequence
        out = np.zeros((T, B, n_out), dtype=np.uint8)
        Wt = W.T.astype(np.int64)                   # [N_in, N_out] so x[t] @ Wt -> [B, N_out]
        for t in range(T):
            s_prev = (U > theta_int).astype(np.int64)   # delayed-reset decision from last step's U
            I = x[t] @ Wt                               # input current: sum of weights of active inputs
            # (-U) >> k is an arithmetic (floor) shift, same as Verilog >>> on signed
            new = U + ((-U) >> k) + I - theta_int * s_prev
            wrapped = wrap(new, bu)
            overflow |= bool(np.any(wrapped != new))
            U = wrapped
            out[t] = (U > theta_int)                    # strict '>' matches snnTorch's Heaviside
        layer_spikes.append(out)
        x = out.astype(np.int64)                    # this layer's spikes feed the next layer
    return layer_spikes, overflow


# ------------------------------------------------- targets for silicon_cost
def nearest_pow2(w: torch.Tensor) -> torch.Tensor:
    """Signed nearest power of two (0 maps to 0).

    "Nearest" is measured in log2 space (geometric), so 2.9 -> 4 even though 2 is
    closer linearly. For |w| < 1 this returns fractional powers (0.5, 0.25, ...),
    which are not integer codes; nearest_cheap avoids that.
    """
    a = w.abs().clamp_min(1e-12)                    # avoid log2(0); exact zeros handled below
    p = torch.pow(2.0, torch.round(torch.log2(a)))
    return torch.where(w == 0, torch.zeros_like(w), torch.sign(w) * p)


def nearest_cheap(w: torch.Tensor) -> torch.Tensor:
    """Nearest hardware-cheap integer value: 0 or a signed integer power of two (1, 2, 4, ...).
    w is in integer units. Unlike nearest_pow2, never returns fractional powers and can return 0."""
    a = w.abs()
    # Same log2-space rounding as nearest_pow2; clamping to 1 maps 0.5 <= |w| < 1 to 1.
    p = torch.pow(2.0, torch.round(torch.log2(a.clamp_min(1.0))))   # >= 1
    return torch.where(a < 0.5, torch.zeros_like(w), torch.sign(w) * p)   # |w| < 0.5 rounds to 0 in hardware
