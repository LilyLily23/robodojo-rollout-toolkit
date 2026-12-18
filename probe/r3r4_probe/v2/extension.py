"""Test historical transfer and late fusion using only out-of-fold development scores."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from features import HEADS, RiskNetwork, Setting, flatten_blocks
from prepare import write_json
from race import (Dataset, DevScore, SEEDS, blend, grouped_results, log_scores, midpoint,
                  predict, save_model, train)
from policy import read_scores, select_controller

REFERENCE = ("vlm_mid-lstm-64", "safe-lstm-48", "history-gru-48", "plan-gru-48-pre0")


def arr(rows):
    return [np.stack([r["scores"][head] for head in HEADS], axis=-1) for r in rows]


def load_ensemble(path, data):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    config = Setting(**obj["config"])
    transform = {k: [{name: tensor.numpy() for name, tensor in item.items()} for item in specs]
                 for k, specs in obj["transforms"].items()}
    value = data.pad(flatten_blocks(data.features, config, transform))
    return config, value, obj["models"]


def infer_saved(path, data, ids):
    config, value, members = load_ensemble(path, data)
    predictions = []
    for member in members:
        model = RiskNetwork(config, value.shape[-1])
        model.load_state_dict(member)
        predictions.append(predict(model, value, data, ids))
    return blend(predictions)


def average(member_values, weights):
    return [np.average(members, axis=0, weights=weights) for members in zip(*member_values, strict=True)]


def splits(data):
    byfold = [data.fold_ids(fold)[1] for fold in (0, 1, 2)]
    joined = np.concatenate(byfold)
    return byfold, data.rows_for(joined)


def calibrate_and_measure(data, scores, cal):
    cal_rows = data.rows_for(data.calibration)
    validation = data.rows_for(data.validation)
    cuts = midpoint(cal_rows, cal)
    return {"calibration": cuts, "validation": grouped_results(validation, scores, cuts)}


def main(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    data = Dataset(args.cache)
    byfold, rows = splits(data)
    judges = [DevScore(data.rows_for(ids)) for ids in byfold]
    models = {}
    fits = {}
    for config in (Setting("history", arch="gru", legacy=.15),
                   Setting("history", arch="gru", legacy=.35, legacy_reviewed=True),
                   Setting("history", arch="gru", legacy_pretrain=3),
                   Setting("history", arch="gru", legacy_reviewed=True, legacy_pretrain=4)):
        rounds, prediction = [], []
        for fold, ids in enumerate(byfold):
            model, x, _, trace = train(data, config, fold, SEEDS[0], args.epochs)
            rounds.append(max(trace, key=lambda point: point["quality"]))
            prediction.append(predict(model, x, data, ids))
        score = float(np.mean([r["quality"] for r in rounds]))
        models[config.name] = {"development_score": score, "folds": rounds, "config": asdict(config)}
        fits[config.name] = config, sum(prediction, [])
        print(f"{config.name} transfer development score {score:.4f}", flush=True)
    best_transfer = max(models, key=lambda k: models[k]["development_score"])
    data_slice = {}
    for name in REFERENCE:
        source = read_scores(args.base / f"oof-{name}.jsonl.gz")
        if [r["id"] for r in source] != [r["id"] for r in rows]:
            raise ValueError(f"Out-of-fold clocks do not match for {name}")
        data_slice[name] = arr(source)
    data_slice[best_transfer] = fits[best_transfer][1]
    lengths = np.r_[0, np.cumsum(list(map(len, byfold)))]
    def assess(values):
        detail = [judge.assess(values[lengths[i]:lengths[i+1]]) for i, judge in enumerate(judges)]
        return float(np.mean([d["quality"] for d in detail])), detail
    leaderboard = {}
    tested = {}
    # Different receptive fields give independent evidence. Tune convex weights
    # across internal folds and keep the final calibration wholly separate.
    first = REFERENCE[0]
    secondaries = [*REFERENCE[1:], best_transfer]
    recipes = [((first,), (1.,))]
    recipes += [((first, other), (mass, 1-mass)) for other in secondaries for mass in (.25, .4, .55, .7, .85)]
    recipes += [((first, *pair), (mass, (1-mass)/2, (1-mass)/2)) for pair in itertools.combinations(secondaries, 2)
                if not (REFERENCE[2] in pair and best_transfer in pair) for mass in (.4, .55, .7)]
    for n, (sources, weights) in enumerate(recipes):
        oof = average([data_slice[name] for name in sources], weights)
        score, detail = assess(oof)
        leaderboard[n] = {"sources": sources, "weights": weights, "development_score": score, "folds": detail}
        tested[n] = oof
    top_ranking = max(leaderboard, key=lambda n: leaderboard[n]["development_score"])
    top_fusion = max((n for n in leaderboard if n), key=lambda n: leaderboard[n]["development_score"])
    best_for_controller = sorted(leaderboard, key=lambda n: leaderboard[n]["development_score"], reverse=True)[:6]
    best_for_controller = sorted(set(best_for_controller + [0]))
    controller = {}
    for n in best_for_controller:
        path = args.out / f"oof-blend-{n}.jsonl.gz"
        log_scores(path, rows, tested[n])
        strict, flexible, _ = select_controller(path)
        controller[n] = {"strict": strict, "flexible": flexible}
    preferred = max(controller, key=lambda n: controller[n]["flexible"]["objective"])
    ordered = sorted(leaderboard, key=lambda n: leaderboard[n]["development_score"], reverse=True)
    frozen = {"legacy_transfer": models, "best_transfer": best_transfer, "best_ranking_recipe": top_ranking,
              "best_fusion_recipe": top_fusion, "best_controller_recipe": preferred,
              "recipes": leaderboard, "internal_controller": controller, "ordered": ordered}
    write_json(args.out / "frozen_extension.json", frozen)
    config = fits[best_transfer][0]
    epochs = max(3, int(np.median([r["epoch"] for r in models[best_transfer]["folds"]])))
    members, cal, val = [], [], []
    for seed in SEEDS:
        m, x, projectors, _ = train(data, config, 0, seed, epochs, all_folds=True)
        members.append(m)
        cal.append(predict(m, x, data, data.calibration))
        val.append(predict(m, x, data, data.validation))
    calibration = {best_transfer: blend(cal)}
    validation = {best_transfer: blend(val)}
    measured = {best_transfer: calibrate_and_measure(data, validation[best_transfer], calibration[best_transfer])}
    weight_file = args.out / f"{best_transfer}.pt"
    save_model(weight_file, config, projectors, members, measured[best_transfer]["calibration"])
    measured[best_transfer]["sha256"] = sha256(weight_file.read_bytes()).hexdigest()
    cal_rows = data.rows_for(data.calibration)
    val_rows = data.rows_for(data.validation)
    log_scores(args.out / f"cal-{best_transfer}.jsonl.gz", cal_rows, calibration[best_transfer])
    log_scores(args.out / f"val-{best_transfer}.jsonl.gz", val_rows, validation[best_transfer])
    for n in {top_ranking, top_fusion, preferred}:
        recipe = leaderboard[n]
        names = recipe["sources"]
        for name in names:
            if name not in calibration:
                calibration[name] = infer_saved(args.base / f"{name}.pt", data, data.calibration)
                validation[name] = arr(read_scores(args.base / f"val-{name}.jsonl.gz"))
        cal = average([calibration[name] for name in names], recipe["weights"])
        val = average([validation[name] for name in names], recipe["weights"])
        measured[f"blend-{n}"] = {"recipe": recipe, **calibrate_and_measure(data, val, cal)}
        log_scores(args.out / f"cal-blend-{n}.jsonl.gz", cal_rows, cal)
        log_scores(args.out / f"val-blend-{n}.jsonl.gz", val_rows, val)
    write_json(args.out / "results.json", measured)
    print(f"Frozen recipes {top_ranking=} {top_fusion=} {preferred=} / {best_transfer}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=10)
    main(parser.parse_args())
