"""Query-clock training targets and one-alert-per-event held-out metrics."""

from collections import Counter, defaultdict
from math import ceil

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from data import HEADS, HORIZONS
WEIGHTS = {"labeled": 1., "automatic": .65, "pending": .30}


def targets(row):
    clock = np.asarray(row["clocks"])
    onset = np.asarray([e["a"] for e in row["events"]], dtype=int)
    recovery = np.asarray([row["steps"] + 1 if e["b"] is None else e["b"]
                           for e in row["events"]], dtype=int)
    lead = onset[None, :] - clock[:, None]
    active = ((lead <= 0) & (clock[:, None] < recovery[None, :])).any(axis=1)
    labels = np.zeros((len(clock), len(HEADS)), dtype=np.float32)
    weights = np.zeros_like(labels)
    # Weak empty episodes have unknown event coverage. Terminal supervision is independent.
    if len(onset) or row["status"] == "labeled":
        for head, horizon in enumerate(HORIZONS):
            observed_a = ((0 < lead) & (lead <= horizon)).any(axis=1)
            observed_negative = ~active & (clock + horizon <= row["steps"])
            labels[:, head] = observed_a
            weights[:, head] = (observed_a | observed_negative) * WEIGHTS[row["status"]]
        labels[:, 3] = active
        weights[:, 3] = WEIGHTS[row["status"]]
    labels[:, 4] = not row["success"]
    weights[:, 4] = 1
    return labels, weights


def negative_mask(row, horizon):
    labels, weights = targets(row)
    head = HORIZONS.index(horizon)
    return (labels[:, head] == 0) & (weights[:, head] > 0)


def threshold(rows, scores, horizon, budget):
    # Calibrate over episode maxima within observed-negative windows. A strict crossing
    # yields at most the selected fraction of episodes with any off-event high query.
    maxima = []
    for row, score in zip(rows, scores, strict=True):
        negative = negative_mask(row, horizon)
        if negative.any():
            maxima.append(float(score[negative].max()))
    k = ceil((len(maxima) + 1) * (1 - budget))
    if not maxima:
        raise ValueError("Calibration has no episodes with observed-negative windows")
    value = float(np.partition(maxima, k - 1)[k - 1]) if k <= len(maxima) else 1.
    return {"value": value, "episodes": len(maxima),
            "off_event": sum(x > value for x in maxima), "target_episode_rate": budget}


def evaluate(rows, scores, horizon, cutoff):
    total = Counter()
    leads = []
    details = []
    for row, score in zip(rows, scores, strict=True):
        clock = np.asarray(row["clocks"])
        negative = negative_mask(row, horizon)
        high = score > cutoff
        starts = high & ~np.r_[False, high[:-1]]
        count = Counter(episodes=1, negative_episodes=int(negative.any()),
                        off_event_episodes=int((negative & high).any()),
                        negative_queries=int(negative.sum()), off_event_high_queries=int((negative & high).sum()),
                        off_event_alarm_starts=int((negative & starts).sum()))
        remaining = set(np.flatnonzero(high))
        early_queries = {}
        for index, event in enumerate(row["events"]):
            lead = event["a"] - clock
            eligible = np.flatnonzero((0 < lead) & (lead <= horizon))
            count["events"] += 1
            count["early_opportunities"] += bool(len(eligible))
            count["success_events"] += row["success"]
            count["recovered_events"] += event["b"] is not None
            matched = next((i for i in eligible[::-1] if i in remaining), None)
            if matched is None:
                continue
            remaining.remove(matched)
            early_queries[index] = matched
            count["early"] += 1
            count["early_on_success"] += row["success"]
            count["early_recovered"] += event["b"] is not None
            count["early_alarm_starts"] += bool(starts[matched])
            leads.append(int(lead[matched]))
        event_matches = []
        for index, event in enumerate(row["events"]):
            a, b = event["a"], event["b"]
            matched = early_queries.get(index)
            late = None
            if matched is None:
                still_active = (clock >= a) & (clock <= a + 50) & ((clock < b) if b is not None else True)
                late = next((i for i in np.flatnonzero(still_active) if i in remaining), None)
                if late is not None:
                    remaining.remove(late)
                    count["late"] += 1
                else:
                    count["missed"] += 1
            if b is not None:
                settled = np.flatnonzero((clock >= b) & (clock < b + 50) & negative)
                if len(settled):
                    count["post_b_opportunities"] += 1
                    count["post_b_high"] += bool(high[settled[0]])
                    count["post_b_alarm_start"] += bool(starts[settled[0]])
            event_matches.append({"a": a, "b": b, "early_query": None if matched is None else int(clock[matched]),
                                  "late_query": None if late is None else int(clock[late])})
        total.update(count)
        details.append({"id": row["id"], "counts": dict(count), "events": event_matches,
                        "alarm_start_steps": clock[starts].tolist()})
    return {"counts": dict(total), "median_lead_steps": float(np.median(leads)) if leads else None}, details


def ranking_metrics(rows, scores):
    label_weight = list(map(targets, rows))
    labels = np.concatenate([x[0] for x in label_weight])
    mask = np.concatenate([x[1] for x in label_weight]) > 0
    flat = np.concatenate(scores)
    result = {}
    for index, name in enumerate(HEADS[:-1]):
        y, p = labels[mask[:, index], index], flat[mask[:, index], index]
        result[name] = {"positives": int(y.sum()), "count": len(y),
                        "ap": float(average_precision_score(y, p)) if y.any() else None}
    y = np.array([not row["success"] for row in rows])
    last = [s[-1, 4] for s in scores]
    first = [s[0, 4] for s in scores]
    high = [s[:, 4].max() for s in scores]
    if y.any() and not y.all():
        result["terminal"] = {"first_auroc": float(roc_auc_score(y, first)),
                              "last_auroc": float(roc_auc_score(y, last)),
                              "max_auroc": float(roc_auc_score(y, high)),
                              "failures": int(y.sum()), "episodes": len(y)}
    return result


def paired_recall(rows, left, right, *, draws=2000):
    grouped = defaultdict(lambda: np.zeros(3, dtype=int))
    for row, a, b in zip(rows, left, right, strict=True):
        key = (row["task"], row["selector"], row["layout"])
        grouped[key] += [a["counts"].get("early", 0), b["counts"].get("early", 0), a["counts"].get("events", 0)]
    agg = np.stack(list(grouped.values()))
    if not agg[:, 2].sum():
        return None
    rng = np.random.default_rng(20261202)
    sample = agg[rng.integers(len(agg), size=(draws, len(agg)))].sum(axis=1)
    sample = sample[sample[:, 2] > 0]
    difference = (sample[:, 0] - sample[:, 1]) / sample[:, 2]
    return [float(x) for x in np.quantile(difference, [.025, .975])]
