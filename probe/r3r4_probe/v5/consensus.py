"""Recheck finalist probes with seed ensembles in each grouped development fold."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from probe_train import HEADS, Trial, Windows, fit, infer, open_data, save_scores, score_summary, targets, write_json


def run(args):
    data = open_data(args)
    labels = targets(data)
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    dev_rows = np.concatenate([data.folds(fold)[1] for fold in range(3)])
    fit_ids, cal = data.members["fit"], data.members["calibration"]
    rows = {}
    names = []
    seeds = (781, 2309, 6791, 22621)
    for path in args.models:
        pack = torch.load(path, map_location="cpu", weights_only=True)
        cfg = Trial(**pack["trial"])
        name = f"consensus-{path.stem}"
        names.append(name)
        epochs = pack["epochs"]
        old_trace = json.loads((path.parent / "search.json").read_text())[path.stem]
        all_predictions = []
        rows[name] = {}
        for fold in range(3):
            tr, dev = data.folds(fold)
            prediction = []
            partition = f"fold{fold}"
            n = max(3, old_trace[str(fold)]["best"]["epoch"])
            for seed in seeds:
                model, _, _, _ = fit(data, labels, cfg, tr, None, partition, seed, n)
                value, _ = data.input(cfg.bank, tr, partition)
                prediction.append(infer(model, cfg, value, data, dev))
            score = np.mean(prediction, axis=0)
            entry = score_summary(Windows(data.subset(dev), data.T), score)
            rows[name][str(fold)] = {"best": {"epoch": n, **entry}}
            print(name, fold, entry, flush=True)
            all_predictions.append(score)
        save_scores(output / f"oof-{name}.gz", data.subset(dev_rows), np.concatenate(all_predictions))
        prediction = []
        states = []
        for seed in seeds:
            model, specs, _, _ = fit(data, labels, cfg, fit_ids, None, "full", seed, epochs)
            value, _ = data.input(cfg.bank, fit_ids, "full")
            states.append(model.state_dict())
            prediction.append(infer(model, cfg, value, data, cal))
        save_scores(output / f"cal-{name}.gz", data.subset(cal), np.mean(prediction, axis=0))
        torch.save({"trial": pack["trial"], "heads": HEADS, "epochs": epochs, "models": states, "input_dim": value.shape[-1],
                    "features": [{key: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for key, v in col.items()}
                                 for col in specs]}, output / f"{name}.pt")
        write_json(output / "search.json", rows)
    write_json(output / "frozen-models.json", {"materialized": names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "assignment", "tokens", "annotations", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
