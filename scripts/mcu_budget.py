"""Analytic memory and traffic budget of one client's local training step, per dataset model (MLP 64-32, float32).
SGD keeps no optimizer state; backpropagation stores each layer's input and pre-activation for a batch. Reported for
batch sizes 64 (the protocol) and 16, against the 256 KB SRAM class of microcontrollers studied by Lin et al. (2022).
Usage: python3 -I scripts/mcu_budget.py -> results/device/mcu_budget.json"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"N-BaIoT": (115, 2), "IoT-23": (67, 2), "CICIoT2023": (39, 2), "MedBIoT": (100, 2)}
HID = (64, 32)
out = {}
for name, (nin, nout) in MODELS.items():
    dims = [nin, *HID, nout]
    params = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
    rec = {"params": params, "weights_kb": params * 4 / 1024, "grads_kb": params * 4 / 1024,
           "update_payload_bytes": {b: int(sum(((a * c * b + 7) // 8 + 8 + (c * b + 7) // 8 + 8) if b < 32 else 4 * (a * c + c)
                                               for a, c in zip(dims[:-1], dims[1:]))) for b in (2, 4, 8, 16, 32)}}
    for bs in (64, 16):
        act = bs * (sum(dims) + sum(HID)) * 4                  # layer inputs + pre-activations of hidden layers
        rec[f"train_ram_kb_bs{bs}"] = (2 * params * 4 + act + bs * nin * 4) / 1024   # weights, grads, activations, one input batch
    out[name] = rec
(ROOT / "results" / "device").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "device" / "mcu_budget.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:11s} params={v['params']:6d} train RAM bs64={v['train_ram_kb_bs64']:.0f} KB bs16={v['train_ram_kb_bs16']:.0f} KB "
          f"update 4-bit={v['update_payload_bytes'][4]} B 8-bit={v['update_payload_bytes'][8]} B fp32={v['update_payload_bytes'][32]} B")
