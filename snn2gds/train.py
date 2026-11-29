"""Train an SNN three ways: qat | qat_prune | qat_silicon (Eq. 2 of the proposal).
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from . import datasets
from .config import Config, save_config
from .model import SNN
from .quant import nearest_cheap, nearest_pow2


# ---------------------------------------------------------------------------
# Hardware-cost regularizer
# ---------------------------------------------------------------------------

def pow2_log_dist(w: torch.Tensor) -> torch.Tensor:
    """sin^2(pi*log2|w|) for |w| >= 1 (w in integer units): 0 at 1, 2, 4, ..., 1 halfway between in
    log scale. Weights below 1 round to 0 or 1 in hardware, both cheap, so they cost 0 here."""
    a = w.abs()
    # clamp_min(1.0) keeps log2 finite (and its gradient bounded) for entries the
    # torch.where branch discards anyway; without it, log2(0) would produce -inf/NaN grads.
    return torch.where(a >= 1, torch.sin(torch.pi * torch.log2(a.clamp_min(1.0))) ** 2, torch.zeros_like(a))


def silicon_cost(model: SNN, c0: float, c1: float, lam0: float = 1.0, lam1: float = 1.0,
                 p2_zero: bool = False, p2_mode: str = "sq") -> torch.Tensor:
    """lam0*c0*sum|w| + lam1*c1*sum pow2_term(w) on integer-scaled weights (Eq. 2 with separate lambdas).

    Args:
        c0, c1:   per-unit hardware cost coefficients for magnitude and power-of-two distance.
        lam0, lam1: regularization strengths for the two terms.
        p2_zero:  if True, zero counts as a "cheap" target alongside powers of two
                  (nearest_cheap), so small weights can be pulled to 0 as well.
        p2_mode:  "sq"  -> squared distance to the nearest cheap value (target detached);
                  "log" -> smooth periodic penalty in log2 space (pow2_log_dist).
    Returns a scalar tensor summed over all layers (not yet normalized by weight count).
    """
    p2 = nearest_cheap if p2_zero else nearest_pow2
    total = 0.0
    for fc in model.fcs:
        # Convert float weights to the fixed-point integer grid used in hardware:
        # mask removes pruned weights, 2**f scales by the layer's fractional bits.
        w = fc.weight * fc.mask * 2.0 ** fc.f        # integer units
        if p2_mode == "log":
            p2_term = pow2_log_dist(w).sum()
        else:
            # The rounding target is detached, so the gradient is 2*(w - target):
            # each weight is pulled toward its current nearest cheap value.
            p2_term = ((w - p2(w).detach()) ** 2).sum()
        # L1 term approximates logic cost growing with weight magnitude (more adder bits);
        # p2 term rewards weights that can be implemented as shifts.
        total = total + lam0 * c0 * w.abs().sum() + lam1 * c1 * p2_term
    return total


# ---------------------------------------------------------------------------
# Task loss
# ---------------------------------------------------------------------------

def task_loss(model: SNN, x, y, kind: str) -> torch.Tensor:
    """Classification loss on the output layer. x: [T, B, N_in]. Inference always uses spike counts.

    kind:
      "count"    - cross-entropy on output spike counts summed over time (matches inference).
      "mem_step" - cross-entropy at every timestep on output membrane potentials.
      "mem_max"  - cross-entropy on the per-neuron max membrane potential over time.
      "mem_mean" - cross-entropy on the time-averaged membrane potential.
    The membrane-based variants give denser gradients than spike counts, at the cost of a
    mismatch between the training objective and the count-based readout used in evaluate().
    """
    if kind == "count":
        # model(x) returns per-layer spike trains; [-1] is the output layer, shape [T, B, N_out].
        return F.cross_entropy(model(x)[-1].sum(0), y)
    _, mem = model(x, return_mem=True)                  # [T, B, N_out]
    if kind == "mem_step":
        T = mem.shape[0]
        # Flatten time into the batch: [T*B, N_out] logits against labels repeated T times.
        # mem is time-major, so y.repeat(T) lines up as [y_0..y_B-1, y_0..y_B-1, ...].
        return F.cross_entropy(mem.reshape(-1, mem.shape[-1]), y.repeat(T))
    if kind == "mem_max":
        return F.cross_entropy(mem.max(0).values, y)
    if kind == "mem_mean":
        return F.cross_entropy(mem.mean(0), y)
    raise ValueError(f"unknown train.loss {kind!r}")


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------

def apply_prune(model: SNN, frac: float):
    """One-shot, per-layer magnitude pruning: zero out the smallest `frac` of weights in each layer.

    Only the mask is updated; the underlying weights stay in place, and the model is expected
    to multiply by fc.mask in its forward pass so pruned connections contribute nothing.
    """
    for fc in model.fcs:
        w = fc.weight.detach().abs()
        thr = torch.quantile(w.flatten(), frac)
        # Strict '>' means weights exactly equal to the threshold are also pruned.
        fc.mask.copy_((w > thr).float())


# ---------------------------------------------------------------------------
# Data iteration and evaluation
# ---------------------------------------------------------------------------

def _batches(X, Y, bs, shuffle, rng):
    """Yield (X, Y) minibatches of size bs (last one may be smaller). rng is only used when shuffle=True."""
    idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        yield X[j], Y[j]


@torch.no_grad()
def evaluate(model, X, Y, device, bs=512):
    """Accuracy using the hardware readout: predicted class = output neuron with the most spikes."""
    model.eval()
    correct = 0
    for xb, yb in _batches(X, Y, bs, False, None):
        # Datasets are stored batch-major [B, T, N_in]; the SNN expects time-major [T, B, N_in].
        x = torch.from_numpy(xb).float().transpose(0, 1).to(device)
        counts = model(x)[-1].sum(0)                    # [B, N_out] spike counts
        correct += (counts.argmax(1).cpu().numpy() == yb).sum()
    return correct / len(X)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: Config):
    tc = cfg.train
    # Seed both torch (init, dropout, etc.) and the numpy RNG used for batch shuffling.
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (xtr, ytr), (xte, yte) = datasets.load(cfg.dataset, cfg.T, cfg.bias_step)
    tag = "test_acc"
    if tc.val_frac > 0:   # tuning mode: evaluate on a held-out part of the training set (fixed split)
        # The split uses its own fixed seed (12345), independent of tc.seed, so every run in a
        # hyperparameter sweep sees the same validation set. The real test set is left untouched.
        perm = np.random.default_rng(12345).permutation(len(xtr))
        n_val = int(round(tc.val_frac * len(xtr)))
        xte, yte = xtr[perm[:n_val]], ytr[perm[:n_val]]
        xtr, ytr = xtr[perm[n_val:]], ytr[perm[n_val:]]
        tag = "val_acc"
    n_in, n_out = datasets.n_inputs(cfg.dataset, cfg.bias_step), datasets.N_CLASSES[cfg.dataset]
    model = SNN(cfg, n_in, n_out).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr)
    # Cosine decay over the full run, stepped once per epoch.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc.epochs)
    # qat_prune: train dense for the first half, prune once, then fine-tune the sparse model.
    prune_at = tc.epochs // 2 if tc.method == "qat_prune" else None

    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")               # save config up front so partial runs are traceable
    log = []
    for ep in range(tc.epochs):
        if ep == prune_at:
            apply_prune(model, tc.prune_frac)
        model.train()
        tot, n = 0.0, 0
        for xb, yb in _batches(xtr, ytr, tc.batch_size, True, rng):
            x = torch.from_numpy(xb).float().transpose(0, 1).to(device)   # [T, B, N_in]
            y = torch.from_numpy(yb).to(device)
            loss = task_loss(model, x, y, tc.loss)
            if tc.method == "qat_silicon":
                # Normalize the hardware cost by total weight count so lam has a similar
                # meaning across network sizes. (Pruned weights are counted in n_w but
                # contribute 0 cost, since they are masked inside silicon_cost.)
                n_w = sum(fc.weight.numel() for fc in model.fcs)
                # lam_p2 < 0 is a sentinel meaning "use the same lambda for both terms".
                lam1 = tc.lam if tc.lam_p2 < 0 else tc.lam_p2
                loss = loss + silicon_cost(model, tc.c0, tc.c1, tc.lam, lam1, tc.p2_zero, tc.p2_mode) / n_w
            opt.zero_grad()
            loss.backward()
            opt.step()
            # Sample-weighted running sum, so the epoch mean is exact even with a short last batch.
            # Note: for qat_silicon this includes the regularizer, so logged losses are not
            # directly comparable to the qat / qat_prune runs.
            tot += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        acc = evaluate(model, xte, yte, device)
        log.append({"epoch": ep, "loss": tot / n, tag: float(acc)})
        print(f"[{cfg.name}] epoch {ep:3d} loss {tot / n:.4f} {tag} {acc:.4f}", flush=True)

    # Final weights and per-epoch log; these feed the Verilog generation step downstream.
    torch.save(model.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    return model
