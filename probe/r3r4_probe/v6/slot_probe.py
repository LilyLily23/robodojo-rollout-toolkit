"""Pure within-chunk forecasts using the single policy packet at a q50 query."""

import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_probe import (Probe, Trial, Windows, attach_chunks, attach_flows, TASKS,
                         open_base, stable_prob, weighted_parameters, write_json)
from probe_select import calibration_cutoff, counts, old_interval, summary
from onset_select import bootstrap


OFFSETS = (0, 10, 20, 30, 40)
HEADS = ("near", "early", "active")


def expand_rows(rows, selected=OFFSETS):
    result = []
    for row in rows:
        anchors = [(step + dt, frame + dt, i, j) for i, (step, frame) in enumerate(zip(row["clocks"], row["query_frames"], strict=True))
                   for j, dt in enumerate(OFFSETS) if dt in selected and step + dt < row["steps"]]
        if not anchors or any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(anchors, anchors[1:])):
            raise ValueError(f"Invalid clock for {row['id']}")
        result.append({**row, "clocks": [p[0] for p in anchors], "query_frames": [p[1] for p in anchors],
                       "source_queries": [p[2] for p in anchors], "slots": [p[3] for p in anchors]})
    return result


def bounds(data):
    n, t = data.n_recent, data.T
    rows = expand_rows(data.rows[:n])
    w = Windows(rows, t * len(OFFSETS))
    target = np.zeros((*w.valid.shape, len(HEADS)), dtype=np.float32)
    weights = np.zeros_like(target)
    for event, i in enumerate(w.event_to_row):
        exact = np.stack((w.near[event], w.pre[event], w.during[event]), axis=-1)
        target[i] = np.maximum(target[i], exact)
    for i, row in enumerate(rows):
        if row["events"] or row["status"] == "labeled":
            weight = {"labeled": 1., "automatic": .71, "pending": .40}[row["status"]]
            weights[i] = weight * w.valid[i,:,None]
            weights[i,:,:2] *= np.where(w.active[i,:,None] & (target[i,:,:2] == 0), .27, 1.)
            if row["success"]:
                weights[i] *= 1 + .40 * target[i]
    return torch.from_numpy(target), torch.from_numpy(weights), w


class SlotReadout(Probe):
    def __init__(self, cfg, dim):
        super().__init__(cfg, dim)
        head = self.core.head if cfg.arch == "attention" else self.core.out
        head[-1] = nn.Linear(cfg.width, len(OFFSETS) * len(HEADS))

    def logs(self, source, pieces):
        n, t, _ = source.shape
        p = source.reshape(n, t, len(OFFSETS), len(HEADS))
        if pieces is not None:
            s = torch.stack([pieces[..., i:min(i+6, 10)].amax(-1) for i in (0, 2, 4, 6, 8)], dim=-1)
            p = torch.cat((p[..., :2] + .10 * s[..., None], p[..., 2:]), dim=-1)
        return p

    def forward(self, raw, phase, task):
        source, pieces = self.inputs(raw, phase, task)
        return self.logs(self.core(source, phase, task), pieces).flatten(1, 2)

    def step(self, raw, phase, task, state=None):
        source, pieces = self.inputs(raw, phase, task)
        value, state = self.core.step(source, phase, task, state)
        return self.logs(value, pieces)[:, 0], state


def fallback_at_slots(base, metric, original):
    values = np.zeros(metric.valid.shape, dtype=np.float32)
    for i, row in enumerate(metric.rows):
        slots = np.asarray(row["slots"])
        q = np.asarray(row["source_queries"])
        values[i,:len(slots)] = np.where(slots == 0, base[i,q], 0)
    return values


def pick_scores(values, metric):
    return metric.pack([values[i, np.asarray(r["source_queries"]) * len(OFFSETS) + np.asarray(r["slots"])]
                        for i, r in enumerate(metric.rows)])


def route(score, mode):
    if mode == "all":
        return score
    slots = score.reshape(*score.shape[:-1], -1, len(OFFSETS))
    if mode == "first-close":
        best = (slots >= slots.max(axis=-1, keepdims=True) - .045).argmax(axis=-1)[..., None]
    elif mode == "two":
        best = np.argsort(-slots, axis=-1, kind="stable")[..., :2]
    else:
        best = slots.argmax(axis=-1)[..., None]
    output = np.full_like(slots, -1.)
    np.put_along_axis(output, best, np.take_along_axis(slots, best, axis=-1), axis=-1)
    return output.reshape(score.shape)


def optimum(metric, score, state, budget):
    forced = (state & metric.clean).any(1)
    cut = calibration_cutoff(metric.negative_max(score), forced, budget)
    high = (score > np.float32(cut) + 1e-6) | state
    return cut, summary(counts(metric, high))


def quality(r):
    s = r["rates"]
    return float(.47*s["near"] + .45*s["early"] + .08*s["near_success"] - .045*s["weak_empty"]
                 - 3.*max(0., s["off"] - .08) - .9*max(0., .90 - s["active"]))


@torch.inference_mode()
def infer(model, x, data, ids):
    model.eval()
    return np.concatenate([model(x[s], data.phase[s], data.task[s]).numpy() for s in np.array_split(ids, (len(ids)+59)//60)])


def fit(data, labels, cfg, ids, seed, epochs, dev=None, test=None, routed=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = int(data.rows[int(dev[0])]["fold"]) if dev is not None else "final"
    x, specs = data.input(cfg.bank, ids, f"slot-{idx}")
    target, weights, frame = labels
    y, w = target[ids], weights[ids]
    weak = torch.from_numpy(frame.weak_empty[ids])
    clean = torch.from_numpy(frame.clean[ids])
    w = w + cfg.weak * weak[..., None]
    r, norm = weighted_parameters(y, w)
    chooser = torch.tensor([1., cfg.early, cfg.active]) / norm
    model = SlotReadout(cfg, x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.028)
    best = None
    for epoch in range(1, epochs+1):
        model.train()
        for batch in np.array_split(rng.permutation(len(ids)), (len(ids)+47)//48):
            index = ids[batch]
            p = model(x[index], data.phase[index], data.task[index])
            wgt = w[batch]
            point = F.binary_cross_entropy_with_logits(p, y[batch], weight=wgt, pos_weight=r, reduction="none")
            loss = (point.sum((0, 1)) * chooser).sum() / len(batch)
            flag = clean[batch]
            for k, scale in ((0, .49), (1, .46)):
                s = p[..., k]
                valid = flag.any(1)
                h = s.masked_fill(~flag, -23.).amax(1)
                pos = wgt[..., k] * (y[batch, :, k] > .999)
                h_soft = F.softplus(h) * valid
                wing = h_soft.topk(max(1, len(h) // 7)).values.mean()
                target_loss = (F.softplus(-s) * pos).sum() / pos.sum().clamp_min(1.)
                neg_loss = h_soft.sum() / valid.sum().clamp_min(1)
                loss = loss + scale * (target_loss + .62 * neg_loss + .42 * wing)
                if routed:
                    z = s.reshape(len(batch), -1, len(OFFSETS))
                    positive = (pos > 0).reshape(z.shape)
                    excluded = flag.reshape(z.shape)
                    comparative = positive.any(-1) & excluded.any(-1)
                    high = z.masked_fill(~positive, -20.).amax(-1)
                    low = z.masked_fill(~excluded, -20.).amax(-1)
                    precision = F.softplus(.4 + low - high) * comparative
                    loss = loss + .34 * (precision.sum() / comparative.sum().clamp_min(1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
        if dev is not None:
            p = infer(model, x, data, dev)
            w_dev, base = test
            q = stable_prob(p)[..., 0]
            candidates = [optimum(w_dev, pick_scores(route(q, mode), w_dev), base, .08)[1] for mode in (("all", "peak", "first-close") if routed else ("all",))]
            report = max(candidates, key=quality)
            value = quality(report)
            if best is None or value > best[0]:
                best = (value, epoch, p, report)
    return model, specs, x, best


def train(args):
    data = open_base(args)
    attach_chunks(data, args.cache)
    attach_flows(data, {"flow_a", "flow_b", "flow_c"})
    labels = bounds(data)
    choices = [Trial("slot-vlm-core", "core", "lstm", width=64, chunks=True, weak=.29, active=.48),
               Trial("slot-vlm-early", "early", "gru", width=80, chunks=True, weak=.23, early=1.52),
               Trial("slot-vlm-middle", "middle", "lstm", width=80, chunks=True, weak=.26, early=1.62),
               Trial("slot-vlm-flow", "flow_early", "gru", width=72, chunks=True, weak=.22, active=.56),
               Trial("slot-vlm-early-attention", "early", "attention", width=72, chunks=True, weak=.26, early=1.45),
               Trial("slot-vlm-middle-tcn", "middle", "tcn", width=80, chunks=True, weak=.30, early=1.38)]
    if args.models:
        choices = [c for c in choices if c.name in args.models]
        if len(choices) != len(set(args.models)):
            raise ValueError("Unknown slot readout in --models")
    args.out.mkdir(parents=True, exist_ok=False)
    people = [data.folds(k) for k in range(3)]
    traces, trial_values, folds = {}, {}, []
    for _, valid in people:
        original = Windows(data.subset(valid), data.T)
        origin, cut = old_interval(args.v3, "oof", original)
        m = Windows(expand_rows(data.subset(valid)), data.T * len(OFFSETS))
        folds.append((m, fallback_at_slots(origin, m, original) > cut))
    for cfg in choices:
        traces[cfg.name], trial_values[cfg.name] = {}, []
        for k, (fit_ids, dev) in enumerate(people):
            _, _, _, result = fit(data, labels, cfg, fit_ids, 1441, args.epochs, dev, folds[k], args.routed)
            traces[cfg.name][str(k)] = {"objective": result[0], "epoch": result[1], "metrics": result[3]}
            trial_values[cfg.name].append(result[2])
            print(cfg.name, k, result[1], result[3]["rates"], flush=True)
            write_json(args.out / "search.json", traces)
    chosen = sorted(choices, key=lambda c: np.mean([r["objective"] for r in traces[c.name].values()]), reverse=True)[:3]
    dev = np.concatenate([d for _, d in people])
    originals, expanded = Windows(data.subset(dev), data.T), Windows(expand_rows(data.subset(dev)), data.T*len(OFFSETS))
    iv_raw, iv_cut = old_interval(args.v3, "oof", originals)
    ipv = fallback_at_slots(iv_raw, expanded, originals)
    selection = []
    f = np.asarray([r["fold"] for r in expanded.rows])
    forms = ((1., 0., 0.), (.65, .35, 0.), (.44, .56, 0.), (.67,.24,.09))
    for cfg in chosen:
        p = stable_prob(np.concatenate(trial_values[cfg.name]))
        for w in forms:
            total = p @ np.asarray(w, dtype=np.float32)
            for mode in ("all", "peak", "first-close", "two") if args.routed else ("all",):
                raw = pick_scores(route(total, mode), expanded)
                null = expanded.negative_max(raw)
                for shift in (-.006, .005, .018):
                    iv = ipv > iv_cut + shift
                    for budget in (.067, .074, .080):
                        force = (iv & expanded.clean).any(1)
                        high = iv.copy()
                        for k in range(3):
                            cut = calibration_cutoff(null[f!=k], force[f!=k], budget)
                            high[f==k] |= raw[f==k] > np.float32(cut) + 1e-6
                        result = summary(counts(expanded, high))
                        selection.append((quality(result), cfg, w, iv_cut + shift, budget, mode, result))
    acceptable = [x for x in selection if x[-1]["passes"]["active"] and x[-1]["passes"]["off"]]
    best, spec, head, iv_threshold, budget, mode, report = max(acceptable or selection, key=lambda x:x[0])
    epochs = max(3, round(np.median([v["epoch"] for v in traces[spec.name].values()])))
    full, cal = data.members["fit"], data.members["calibration"]
    models, scores = [], []
    for seed in (1441, 3593, 6977):
        model, specs, x, _ = fit(data, labels, spec, full, seed, epochs, routed=args.routed)
        models.append(model.state_dict())
        scores.append(infer(model, x, data, cal))
    original = Windows(data.subset(cal), data.T)
    expand = Windows(expand_rows(data.subset(cal)), data.T * len(OFFSETS))
    iv_raw, _ = old_interval(args.v3, "cal", original)
    iv = fallback_at_slots(iv_raw, expand, original) > iv_threshold
    p = stable_prob(np.mean(scores, axis=0)) @ np.asarray(head, dtype=np.float32)
    score = pick_scores(route(p, mode), expand)
    cut, calibration = optimum(expand, score, iv, budget)
    target = args.out / "slot-readout.pt"
    torch.save({"schema": "rd-q50-slot-probe", "trial": asdict(spec), "features": [{k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in s.items()} for s in specs],
                "models": models, "dimension": x.shape[-1]}, target)
    info = {"schema": "rd-q50-slot-trigger", "slots": OFFSETS, "recipe": list(head), "training_probe": spec.name, "threshold": cut,
            "iv_threshold": iv_threshold, "development": report, "calibration": calibration, "routing": mode,
            "objective": best, "budget": budget, "hash": sha256(target.read_bytes()).hexdigest()}
    write_json(args.out / "slot-frozen.json", info)
    if args.archive_oof:
        np.savez_compressed(args.out / "development-slot-logits.npz", oof=np.concatenate(trial_values[spec.name]),
                            cal=np.mean(scores, axis=0), oof_ids=np.asarray([data.rows[i]["id"] for i in dev]),
                            cal_ids=np.asarray([data.rows[i]["id"] for i in cal]))
    print("Frozen slot probe", info, flush=True)


class SlotEngine:
    """Emit candidate alarms in the current chunk before any of them is due."""

    def __init__(self, models, specs, config, interval, task):
        from stream_active import Detector as IntervalDetector

        self.models = models
        self.specs = specs
        self.keys = {r["key"] for r in self.specs}
        self.cfg = config
        self.task = torch.tensor([TASKS.index(task)])
        self.interval = IntervalDetector(interval, task)
        self.carry = [None] * len(models)
        self.last = self.plan = None
        self.trail = np.zeros((50, 14), dtype=np.float32)

    @torch.inference_mode()
    def score(self, path, step):
        from stream_probe import from_packet
        from stream_active import transform
        from features import phase_signal

        start = monotonic_ns()
        gap = 0 if self.last is None else step - self.last
        if (self.last is None and step != 0) or (self.last is not None and not 0 < gap <= 50):
            raise ValueError("Invalid q50 packet sequence")
        trail = np.concatenate((self.trail[gap:], self.plan[:gap])) if gap else self.trail
        with np.load(path, allow_pickle=False) as p:
            values, plan = from_packet(p, self.keys, step, trail)
        x = torch.from_numpy(transform(values, self.specs))[None, None]
        phase = torch.from_numpy(phase_signal(step))[None, None]
        outputs = []
        for i, model in enumerate(self.models):
            output, self.carry[i] = model.step(x, phase, self.task, self.carry[i])
            outputs.append(output[0].numpy())
        probability = stable_prob(np.mean(outputs, axis=0)) @ np.asarray(self.cfg["recipe"], dtype=np.float32)
        score = route(probability, self.cfg.get("routing", "all"))
        flags = score > np.float32(self.cfg["threshold"]) + 1e-6
        flags[0] |= self.interval.score(path, step)["interval_score"] > self.cfg["iv_threshold"]
        self.last, self.plan, self.trail = step, plan, trail
        return score, flags, (monotonic_ns() - start) / 1e6


def evaluate(args):
    info = json.loads((args.out / "slot-frozen.json").read_text())
    target = args.out / "slot-readout.pt"
    if sha256(target.read_bytes()).hexdigest() != info["hash"]:
        raise ValueError("Slot-model checksum mismatch")
    pack = torch.load(target, map_location="cpu", weights_only=True)
    readout = [SlotReadout(Trial(**pack["trial"]), pack["dimension"]) for _ in pack["models"]]
    for m, state in zip(readout, pack["models"], strict=True):
        m.load_state_dict(state)
    data = open_base(args)
    attach_chunks(data, args.cache)
    attach_flows(data, {s["key"] for s in pack["features"]})
    cols = []
    specs = [{k:v.numpy() if torch.is_tensor(v) else v for k,v in s.items()} for s in pack["features"]]
    for col in specs:
        raw = data.raw(col["key"])[:data.n_queries]
        if col["part"] is not None:
            raw = raw[:,col["part"]]
        value = ((raw.astype(np.float32) - col["center"]) / col["scale"]).clip(-7,7)
        if col["basis"] is not None:
            value = ((value @ col["basis"]) / col["axis"]).clip(-7,7)
        cols.append(value)
    x = torch.from_numpy(data.pad(np.concatenate(cols, axis=1)))
    ids = data.members["validation"]
    rows = data.subset(ids)
    original, expanded = Windows(rows, data.T), Windows(expand_rows(rows), data.T*len(OFFSETS))
    logits = np.mean([infer(m, x, data, ids) for m in readout], axis=0)
    raw = stable_prob(logits) @ np.asarray(info["recipe"], np.float32)
    dense = pick_scores(route(raw, info.get("routing", "all")), expanded)
    iv_raw, _ = old_interval(args.v3, "val", original)
    state = fallback_at_slots(iv_raw, expanded, original) > info["iv_threshold"]
    flags = (dense > np.float32(info["threshold"]) + 1e-6) | state
    result = summary(counts(expanded, flags))
    details = expanded.score(flags, detail=True)
    details.pop("details")
    details.pop("passes_goal")
    out = {"release": result, "by_group": details, "episodes": len(rows), "original_queries": int(original.valid.sum()),
           "eligible_slots": int(expanded.valid.sum()), "layout_ci95": bootstrap(expanded, flags)}
    if args.raw is not None:
        diffs, periods, mistakes = [], [], 0
        for i, row in enumerate(rows):
            case = args.raw / f"round-{row['round']:02d}" / row["task"] / f"selector{row['selector']}" / f"layout{row['layout']}"
            cur = SlotEngine(readout, specs, info, args.v3, row["task"])
            sequence = np.asarray(expanded.rows[i]["source_queries"])
            slots = np.asarray(expanded.rows[i]["slots"])
            for j, step in enumerate(row["clocks"]):
                p, expected, ms = cur.score(case / "probe" / "hidden" / f"query-{j:06d}" / "arrays.npz", step)
                take = np.flatnonzero(sequence == j)
                ix = slots[take]
                diffs.append(float(np.abs(dense[i,take] - p[ix]).max(initial=0.)))
                mistakes += int(np.not_equal(flags[i,take], expected[ix]).sum())
                if j:
                    periods.append(ms)
        parity = {"queries": len(diffs), "scored_slots": out["eligible_slots"], "max_error": max(diffs),
                  "alarm_mismatches": mistakes, "cpu_ms": np.quantile(periods, [.50, .95]).tolist()}
        if mistakes or parity["max_error"] > 5e-5:
            raise ValueError(f"Slot scheduling disagrees with replay: {parity}")
        out["stream"] = parity
    write_json(args.out / "slot-validation.json", out)
    with gzip.open(args.out / "slot-validation-queries.jsonl.gz", "wt") as f:
        for i, row in enumerate(expanded.rows):
            n = len(row["clocks"])
            values = {k: row[k] for k in ("id", "task", "clocks", "query_frames", "source_queries", "slots", "events")}
            values.update(score=dense[i,:n].tolist(), alarm=flags[i,:n].tolist())
            f.write(json.dumps(values, allow_nan=False) + "\n")
    print("Slot validation", out["release"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    for k in ("cache", "layers", "assignment", "v3", "out"):
        parser.add_argument(f"--{k}", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--routed", action="store_true")
    parser.add_argument("--archive-oof", action="store_true")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    (train if args.action == "train" else evaluate)(args)
