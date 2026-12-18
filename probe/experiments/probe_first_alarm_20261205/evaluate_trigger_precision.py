"""Score the follow-up branch-precision family on the now-reused fixed-q50 panel."""
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import ROOT, evaluate, file_sha256, first_flags, load_evaluation, read_json, write_json
from train_decoupled_phase import frozen_predictions as decoupled_predictions
from train_slot_phase_probe import frozen_predictions as slot_predictions
from train_trigger_precision import Policy, predict


def frozen_predictions(cohort):
    registry = read_json(ROOT / "frozen_trigger_precision_second_pass.json")
    checkpoint = ROOT / "trigger_precision_models.joblib"
    if file_sha256(checkpoint) != registry["weights_sha256"]:
        raise ValueError("Follow-up checkpoint changed after calibration")
    models = joblib.load(checkpoint)
    readings = {}
    scores = {}
    for name, entry in registry["candidates"].items():
        policy = Policy(**entry["policy"])
        if policy.view not in readings:
            readings[policy.view] = predict(cohort, models[policy.view])
        scores[name] = policy.score(cohort, readings[policy.view]), entry["cutoff"]
    return scores


def compare(cohort, predictions, name, registry):
    masks = cohort.masks()
    scores = {}
    flags = {}
    for tag, (reading, cutoff) in predictions.items():
        flag = first_flags(reading.astype(np.float64) > cutoff, cohort.valid)
        flags[tag] = flag
        scores[tag] = evaluate(flag, cohort, masks)
        result = scores[tag]
        a, n = result["episodes_with_a"], result["episodes"]
        print(f"| {tag} | {result['near']/a:.1%} | {result['combined']/a:.1%} | {result['outside']/n:.1%}（{result['outside']}/{n}） |")
    np.savez_compressed(ROOT / f"{name}_408_alarms.npz", ids=np.array(cohort.ids), steps=cohort.steps, **flags)
    write_json(ROOT / f"{name}_408_reused_panel.json", {
        "scope": "Follow-up design after the primary comparison. Same 408 regression cohort; no evaluation labels used to fit numerical parameters.",
        "registry_sha256": file_sha256(ROOT / registry),
        "scores": scores,
    })


def main():
    cohort, _ = load_evaluation(features=True)
    compare(cohort, frozen_predictions(cohort), "trigger_precision", "frozen_trigger_precision_second_pass.json")
    compare(cohort, decoupled_predictions(cohort, "evaluation"), "decoupled_phase", "frozen_decoupled_phase_followup.json")
    compare(cohort, slot_predictions(cohort), "slot_phase", "frozen_slot_phase_followup.json")


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        main()
