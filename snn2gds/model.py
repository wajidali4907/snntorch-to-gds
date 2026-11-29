"""Plain snnTorch network: Linear(no bias) -> Leaky -> Linear(no bias) -> Leaky.

The only hardware-specific choices are the constructor arguments of snn.Leaky
(beta = 1 - 2^-k, fixed threshold, subtract reset, floor state quantizer) and
fake-quantized weights in forward(). The exporter reads these modules directly.

"""
from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

from .config import Config
from .quant import make_state_quant, quantize_weight


class QLinear(nn.Linear):
    """nn.Linear with weights fake-quantized to (bw, f) and an optional prune mask.

    bw: total weight bit width (signed fixed point).
    f:  number of fractional bits, so one integer step equals 2**-f in float units.
        silicon_cost() in train.py multiplies by 2**f to work in these integer units.
    """

    def __init__(self, n_in, n_out, bw, f):
        # No bias: the hardware neuron only sums weighted input spikes.
        super().__init__(n_in, n_out, bias=False)
        self.bw, self.f = bw, f
        # Buffer (saved in state_dict, moved with .to(device), never trained).
        # All ones = dense; apply_prune() in train.py writes zeros here.
        self.register_buffer("mask", torch.ones(n_out, n_in))
        # When True, forward() rounds weights to the fixed-point grid (QAT).
        # SNN.__init__ sets this from cfg.train.qat.
        self.fake_quant = True

    def qweight(self):
        """Weights as the hardware will see them: masked, then (optionally) quantized.

        Masking happens before quantization, so pruned weights are exactly 0 on the grid.
        quantize_weight is expected to use a straight-through estimator, so gradients
        still reach self.weight through the rounding step.
        """
        if not self.fake_quant:
            return self.weight * self.mask
        return quantize_weight(self.weight * self.mask, self.bw, self.f)

    def forward(self, x):
        return nn.functional.linear(x, self.qweight())


class SNN(nn.Module):
    def __init__(self, cfg: Config, n_in: int, n_out: int):
        super().__init__()
        q = cfg.quant
        # beta = 1 - 2^-k makes the leak a shift-and-subtract in hardware:
        # beta * mem = mem - (mem >> k), so no multiplier is needed.
        beta = 1.0 - 2.0 ** (-q.k)
        # Floors the membrane potential to f fractional bits after every update,
        # matching the width of the membrane register in the generated RTL.
        sq = make_state_quant(q.f)
        # Surrogate gradient: the spike is a Heaviside step in the forward pass, and the
        # backward pass uses the fast-sigmoid derivative so gradients can flow through it.
        sg = surrogate.fast_sigmoid(slope=cfg.train.surrogate_slope)
        sizes = [n_in, *cfg.hidden_sizes, n_out]
        self.fcs = nn.ModuleList()
        self.lifs = nn.ModuleList()
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.fcs.append(QLinear(a, b, q.bw, q.f))
            self.fcs[-1].fake_quant = cfg.train.qat
            # Rescale nn.Linear's default (Kaiming-uniform) init. A larger gain helps the
            # first layers reach threshold so the network spikes at all early in training.
            with torch.no_grad():
                self.fcs[-1].weight.mul_(cfg.train.init_gain)
            # Every neuron parameter is fixed (learn_beta/learn_threshold=False) so it can be
            # hard-wired as a constant in the RTL.
            # reset_mechanism="subtract": on a spike, mem -= threshold, keeping the residual
            # charge above threshold (one subtractor in hardware).
            # init_hidden=False: membrane state is passed in and out explicitly in forward().
            # State quantization is only enabled for QAT runs, same as weight quantization.
            self.lifs.append(snn.Leaky(beta=beta, threshold=q.theta, learn_beta=False,
                                       learn_threshold=False, reset_mechanism="subtract",
                                       spike_grad=sg, state_quant=sq if cfg.train.qat else False, init_hidden=False))

    def forward(self, x, return_mem=False):
        """x: [T, B, N_in] -> list of per-layer spike tensors [T, B, N_l].
        return_mem=True also returns the output layer's membrane [T, B, N_out] (used by the mem_* losses)."""
        # Fresh zero membrane state for every layer at the start of each sequence.
        # Newer snnTorch versions provide reset_mem(); older ones use init_leaky().
        mems = [lif.reset_mem() if hasattr(lif, "reset_mem") else lif.init_leaky() for lif in self.lifs]
        recs = [[] for _ in self.lifs]   # per-layer spike outputs, one entry per timestep
        mrec = []                        # output-layer membrane, one entry per timestep
        # Time-outer, layer-inner loop: at each timestep the input propagates through the
        # whole network, so a spike can reach the output in the same step it enters.
        for t in range(x.shape[0]):
            h = x[t]                                    # [B, N_in] input at step t
            for l, (fc, lif) in enumerate(zip(self.fcs, self.lifs)):
                # fc: weighted sum of incoming spikes; lif: leak + integrate + fire + reset.
                h, mems[l] = lif(fc(h), mems[l])
                recs[l].append(h)
            # With snnTorch's default delayed reset, this membrane value is taken before the
            # subtract-reset for a spike fired at this step; the subtraction lands at step t+1.
            # The exporter's RTL should use the same ordering for bit-exact matching.
            mrec.append(mems[-1])
        spikes = [torch.stack(r) for r in recs]         # each [T, B, N_l]
        return (spikes, torch.stack(mrec)) if return_mem else spikes
