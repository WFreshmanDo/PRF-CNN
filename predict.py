"""Predict dimensionless fields and permeability for a 1 mm square domain."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import SteadyStateFlowPINNCNN

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def predict(mask):
    if mask.shape != (400, 400) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a 400 x 400 binary mask with 1 for pores.")
    model = SteadyStateFlowPINNCNN(dropout=0.0)
    weights = torch.load(ROOT / "prf_cnn.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    image = torch.from_numpy(mask.astype(np.float32))[None, None]
    fields = model(image)
    # Average across the whole domain, including the solid pixels.
    flux = (fields[:, 1:2] * image).mean().abs()
    permeability = flux.item() * (1e-3 ** 2)
    return fields[0].numpy(), permeability


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, nargs="?", default=ROOT / "data/example.npy")
    parser.add_argument("--save", type=Path, help="New output file for the three fields (.npz)")
    args = parser.parse_args()
    fields, k = predict(np.load(args.mask, allow_pickle=False))
    print(f"k = {k:.6e} m^2")
    if k > 0:
        print(f"log10(k / m^2) = {np.log10(k):.6f}")
    if args.save:
        with args.save.open("xb") as output:
            np.savez_compressed(output, pressure=fields[0], velocity_x=fields[1], velocity_y=fields[2])
