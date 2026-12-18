"""Persist matching projections fitted only on the historical development layouts."""
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import ROOT, file_sha256, load_development, write_json
from fit_matching_probe import pool, view_fit


if __name__ == "__main__":
    with threadpool_limits(4):
        fit = pool(load_development("fit", features=True), "fit")
        views = view_fit(fit)
    out = ROOT / "physical_matching_reference.npz"
    np.savez_compressed(out, **{f"{key}/{i}": part for key, pieces in views.items() for i, part in enumerate(pieces)})
    write_json(ROOT / "physical_matching_reference.json", {"weights_sha256": file_sha256(out),
               "fit_layer_sha256": file_sha256(ROOT / "layers/fit.npz")})
    print("Saved the historical matching projections once for supplementary replay")
