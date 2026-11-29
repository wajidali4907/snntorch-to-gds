"""Replay the exported test stimuli through the generated RTL and check every spike.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .config import Config

REPO = Path(__file__).resolve().parent.parent


def _verilator() -> str | None:
    """Path to a Verilator binary: a repo-local build in tools/ wins over one on PATH.
    Returns None if neither exists."""
    local = REPO / "tools" / "verilator" / "bin" / "verilator"
    if local.exists():
        return str(local)
    return shutil.which("verilator")


def run(cfg: Config, simulator: str = "auto") -> dict:
    """Build and run the RTL testbench for cfg's run directory.

    simulator: "verilator", "iverilog", or "auto" (Verilator if found, else Icarus).
    Returns the metrics dict; raises SystemExit if any spike differs from the reference.
    """
    out = cfg.run_dir.resolve()
    rtl, ref = out / "rtl", out / "ref"      # generated Verilog / exported stimuli + expected outputs
    sim = out / "sim"                        # build products and logs
    # Start from a clean sim directory so stale binaries or rtl_counts.txt from a
    # previous run can't be mistaken for this run's results.
    shutil.rmtree(sim, ignore_errors=True)
    sim.mkdir(parents=True)
    srcs = [str(p) for p in sorted(rtl.glob("*.v"))]   # sorted for a deterministic compile order
    vl = _verilator()
    if simulator == "auto":
        simulator = "verilator" if vl else "iverilog"

    if simulator == "verilator":
        # --binary --timing: Verilator 5.x builds a standalone executable and supports
        # the testbench's delays / event controls without a C++ harness.
        # -Wno-fatal / -Wno-lint / -Wno-WIDTH keep warnings from stopping the build.
        # WIDTH warnings are the kind that can hide truncation bugs; the spike-by-spike
        # comparison below is what actually catches them functionally.
        # Note: os.cpu_count() can return None on some platforms, which would pass "-j None".
        build = [vl, "--binary", "--timing", "-j", str(os.cpu_count()), "-Wno-fatal", "-Wno-lint",
                 "-Wno-WIDTH", "--top-module", "tb", "-O3", "-Mdir", str(sim / "obj"), *srcs]
        exe = [str(sim / "obj" / "Vtb"), f"+REF={ref}"]
    else:
        # Icarus: compile to a .vvp file, then run it with vvp (-n: no interactive prompt on $stop).
        build = ["iverilog", "-g2012", "-s", "tb", "-o", str(sim / "tb.vvp"), *srcs]
        exe = ["vvp", "-n", str(sim / "tb.vvp"), f"+REF={ref}"]

    # Build output goes to build.log; check=True raises CalledProcessError on a compile
    # failure, so look in build.log for the reason. (The log file handle is never closed
    # explicitly; it's released when garbage-collected.)
    subprocess.run(build, check=True, cwd=sim, stdout=open(sim / "build.log", "w"), stderr=subprocess.STDOUT)
    # The simulation's exit code is not checked. Pass/fail comes from the testbench's
    # printed message, and the full output is saved to sim.log.
    res = subprocess.run(exe, cwd=sim, capture_output=True, text=True)
    (sim / "sim.log").write_text(res.stdout + res.stderr)
    print(res.stdout[-2000:])                # tail only, to keep the console readable

    passed = "SPIKE_MATCH PASS" in res.stdout
    # If the simulation crashed before writing rtl_counts.txt, this line raises
    # FileNotFoundError before the mismatch message below; check sim.log in that case.
    # ndmin=2 keeps the shape [n_samples, n_classes] even for a single sample.
    counts = np.loadtxt(sim / "rtl_counts.txt", dtype=np.int64, ndmin=2)
    # The verify set can be a prefix of the exported test set, so trim labels to match.
    labels = np.load(ref / "labels.npy")[: len(counts)]
    # Same readout as evaluate() in train.py: the class with the most output spikes.
    # np.argmax and torch.argmax both pick the first index on ties, so they agree.
    acc_rtl = float(np.mean(counts.argmax(1) == labels))
    m = {"simulator": simulator, "spike_match": passed, "n_samples": int(len(counts)),
         "acc_rtl_on_verify_set": acc_rtl}

    (out / "metrics_sim.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    if not passed:
        raise SystemExit("RTL spike mismatch, see " + str(sim / "sim.log"))
    return m
