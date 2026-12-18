"""Estimate marginal query utility directly from one-midpoint counterfactuals."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from benchmark import ROOT, read_json, write_json


def report(data, mask, selected, observed):
    delta = observed[:, 2]
    beneficial = (delta[:, 0] >= 0) & (delta[:, 1] >= 0) & (delta[:, 2] <= 0) & (delta != 0).any(axis=1)
    harmful = (delta[:, 0] < 0) | (delta[:, 1] < 0) | (delta[:, 2] > 0)
    keep = selected & mask
    return {"candidate_boundaries": int(mask.sum()), "selected_boundaries": int(keep.sum()),
            "beneficial_total": int((beneficial & mask).sum()), "beneficial_selected": int((beneficial & keep).sum()),
            "harmful_selected": int((harmful & keep).sum()),
            "selected_midpoints": [{"case": c, "midpoint": int(t), "marginal_delta": v.tolist()}
                                   for c, t, v in zip(data["case"][keep], data["midpoint"][keep], delta[keep], strict=True)]}


def main():
    source = ROOT / "midpoint_teacher_examples.npz"
    with np.load(source, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    groups = np.char.add(np.char.add(data["task"], data["selector"].astype(str)),
                         np.char.add("_", data["layout"].astype(str)))
    category = np.searchsorted(np.unique(data["task"]), data["task"])
    age = data["boundary"] / 500.
    frozen = data["frozen_acquisition_score"]
    features = np.column_stack((data["base_scores"], frozen, age, age ** 2, np.eye(len(np.unique(category)))[category]))
    target_by_shift = data["delta_by_a_shift"]
    utility = target_by_shift[..., 0] + .6 * target_by_shift[..., 1] - 2 * target_by_shift[..., 2]
    target = utility.mean(axis=1)
    first = data["panel"] == "first"
    held = data["panel"] == "prospective"
    _, j, repeats = np.unique(groups[first], return_counts=True, return_inverse=True)
    eta = np.sqrt(np.median(repeats) / repeats[j])
    transform = StandardScaler().fit(features[first])
    x = transform.transform(features)
    model = Ridge(alpha=35.).fit(x[first], target[first], sample_weight=eta)
    estimated = model.predict(x)
    cutoff = max(float(np.quantile(estimated[first], .85)), 0.)
    current = read_json(ROOT / "frozen_query_value.json")["candidates"]["query_value_15"]["cutoff"]
    select = {
        "observed_single_midpoint_value": estimated > cutoff,
        "historical_geometry_proxy": frozen > current,
    }
    write_json(ROOT / "observed_midpoint_model_diagnostic.json", {
        "scope": "Retrospective ranking of one-midpoint marginal effects; the first panel fitted the linear model.",
        "cutoff": cutoff, "utility": "near + 0.6*combined - 2*outside, averaged under the prespecified A shifts",
        "first": {name: report(data, first, valid, target_by_shift) for name, valid in select.items()},
        "prospective": {name: report(data, held, valid, target_by_shift) for name, valid in select.items()},
    })
    print("Single-midpoint teacher ranking compared on layouts outside the fitting panel")


if __name__ == "__main__":
    main()
