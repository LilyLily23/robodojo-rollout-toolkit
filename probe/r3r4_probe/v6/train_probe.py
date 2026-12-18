"""Train phase-matched causal probes on policy activations and action chunks."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
from probe_train import (ActiveNet, BANKS, Config, HEADS, TASKS, Windows, clock_features, mode_targets,
                         open_data as open_base, save_scores, stable_prob, targets, write_json)
from probe_select import calibration_cutoff, counts, old_interval, rates, summary
from data import frame_to_step
from prepare import layout_key


CHUNK_WIDTH = 42
CHUNK_LENGTH = 10
BANDS = ((-31, -11), (-10, 0), (1, 10), (11, 20), (21, 30), (31, 50), (51, 80))
FLOW = {"flow_a": ("v3", "v6"), "flow_b": ("v6", "v9"), "flow_c": ("v9", "v11"),
        "flow_d": ("v11", "v14"), "flow_e": ("v14", "v17")}
MODAL = {"modal_lo": "v6", "modal_mid": "v9", "modal_hi": "v14"}
VIEWS = {
    "core": ("clock_features", "v12", "plan", "history"),
    "early": ("clock_features", "v3", "v6", "v9", "plan", "history"),
    "middle": ("clock_features", "v7", "v9", "v12", "plan", "history"),
    "late": ("clock_features", "v9", "v12", "v15", "v17", "plan", "history"),
    "broad": ("clock_features", "v3", "v6", "v9", "v12", "v15", "v17", "plan", "history"),
    "expert": ("clock_features", "v6", "v9", "v12", "a6", "a11", "a16", "plan", "history"),
    "history": ("clock_history", "command_history"),
    "flow_early": ("clock_features", "v6", "v9", "flow_a", "flow_b", "flow_c", "plan", "history"),
    "flow_full": ("clock_features", "v9", "flow_a", "flow_b", "flow_c", "flow_d", "flow_e", "plan", "history"),
    "flow_modal": ("clock_features", "v12", "flow_a", "flow_b", "modal_lo", "modal_mid", "plan", "history"),
    "modal": ("clock_features", "v9", "modal_lo", "modal_mid", "modal_hi", "plan", "history"),
    "seam_core": ("clock_features", "v12", "seam", "plan", "history"),
    "seam_early": ("clock_features", "v3", "v6", "v9", "seam", "plan", "history"),
    "seam_middle": ("clock_features", "v7", "v9", "v12", "seam", "plan", "history"),
    "seam_only": ("clock_features", "seam", "plan", "history"),
}


def chunk_features(plan):
    """Each block describes five policy actions already emitted at the query."""
    knots = np.asarray(plan, dtype=np.float32).reshape(*plan.shape[:-2], CHUNK_LENGTH, 5, 14)
    center = knots.mean(axis=-2)
    travel = knots[..., -1, :] - knots[..., 0, :]
    bend = knots[..., -1, :] - 2 * knots[..., 2, :] + knots[..., 0, :]
    return np.concatenate((center, travel, bend), axis=-1)


def action_difference(new, old):
    difference = new - old
    angles = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    difference[..., angles] = (difference[..., angles] + np.pi) % (2 * np.pi) - np.pi
    return difference


def seam_features(plan, trail, step):
    arrived = action_difference(plan[..., 0, :], trail[..., -1, :])
    past = action_difference(trail[..., -1, :], trail[..., -6, :])
    following = action_difference(plan[..., 5, :], plan[..., 0, :])
    bend = action_difference(following, past)
    extended = action_difference(plan[..., 14, :], plan[..., 0, :])
    memory = action_difference(trail[..., -1, :], trail[..., -15, :])
    stability = action_difference(extended, memory)
    yes = (np.asarray(step) > 0).astype(np.float32)[..., None]
    return np.concatenate((yes * arrived, yes * bend, yes * stability, following, extended, yes * memory, yes), axis=-1)


def attach_chunks(data, cache):
    if "chunk" not in data.parts:
        data.parts["chunk"] = chunk_features(np.load(cache / "action.npy", mmap_mode="r"))


def attach_seams(data, cache):
    actions = np.load(cache / "action.npy", mmap_mode="r")
    previous = np.empty_like(actions)
    previous[1:] = actions[:-1]
    previous[data.clock[:data.n_queries] == 0] = 0.
    data.parts["seam"] = seam_features(actions, previous, data.clock[:data.n_queries])


def unit(x):
    return x / np.maximum(np.sqrt((x * x).mean(axis=-1, keepdims=True)), 1e-5)


def derived_features(values, keys):
    result = {}
    for key, (lo, hi) in FLOW.items():
        if key in keys:
            result[key] = unit(values[hi]) - unit(values[lo])
    for key, source in MODAL.items():
        if key in keys:
            z = unit(values[source])
            a, b, c, d = (z[..., i, :] for i in range(4))
            result[key] = np.stack((a - (b + c) * .5, b - c, (a + b + c) / 3 - d), axis=-2)
    return result


def attach_flows(data, keys):
    known = keys & (FLOW.keys() | MODAL.keys())
    need = {part for key in known if key in FLOW for part in FLOW[key]} | {MODAL[key] for key in known if key in MODAL}
    data.parts.update(derived_features({key: data.raw(key) for key in need}, known))


def attach_history(data, cache):
    if "past_chunk" in data.parts:
        return
    plan = np.load(cache / "action.npy", mmap_mode="r")
    past = np.load(cache / "legacy_action_history.npy", mmap_mode="r")
    previous = np.empty_like(plan)
    previous[0] = 0.
    previous[1:] = plan[:-1]
    previous[data.clock[:data.n_queries] == 0] = 0.
    data.parts["past_chunk"] = np.concatenate((chunk_features(previous), chunk_features(past)))
    data.parts["clock_history"] = clock_features(data.clock)
    data.parts["command_history"] = data.parts["history"]


def append_legacy_labels(data, archive):
    source = {row["id"]: row for row in json.loads(archive.read_text())["episodes"]}
    for i in range(data.n_recent, len(data.rows)):
        row = data.rows[i]
        frames = [step + j for j, step in enumerate(row["clocks"])]
        exact = source[row["id"]]["events"]
        events = []
        for old, label in zip(row["events"], exact, strict=True):
            a, b = label["a"], label.get("b")
            if frame_to_step(a, frames) != old["a"] or (b is not None and frame_to_step(b, frames) != old["b"]):
                raise ValueError(f"Legacy annotation changed: {row['id']}")
            events.append({"a_frame": a, "b_frame": b})
        data.rows[i] = {**row, "query_frames": frames, "events": events}
    return targets(SimpleNamespace(n_recent=len(data.rows), T=data.T, rows=data.rows))


def with_legacy(data, ids):
    groups = {layout_key(data.rows[i]) for i in ids}
    old = [i for i in data.legacy if layout_key(data.rows[i]) in groups]
    return np.r_[ids, np.asarray(old, dtype=int)]


@dataclass(frozen=True)
class Trial:
    name: str
    view: str
    arch: str = "gru"
    width: int = 72
    drop: float = .26
    lr: float = .0012
    chunks: bool = False
    weak: float = .17
    match: float = .55
    tail: float = .48
    aux: float = .38
    early: float = 1.28
    known: float = .0
    distill: float = .0
    legacy: float = .0
    residual: bool = False
    paired: float = .0
    ordinal: float = .0
    active: float = .40
    adaptive: bool = False
    revisit: float = .0
    jitter: float = .0
    modes: float = .0
    far: float = .0
    focus: float = .0
    adapter: float = .0
    constrained: float = .0
    bridge: float = .0

    @property
    def bank(self):
        key = f"v6_{self.view}_{int(self.chunks)}"
        chunk = "past_chunk" if self.view == "history" else "chunk"
        BANKS[key] = ((chunk,) if self.chunks else ()) + VIEWS[self.view]
        return key


class QueryAttention(nn.Module):
    def __init__(self, width, dim, drop, output):
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(dim, width), nn.LayerNorm(width), nn.GELU())
        self.task = nn.Embedding(len(TASKS), 8)
        self.mix = nn.Linear(3 * width + 12, width)
        self.temporal = nn.TransformerEncoderLayer(width, 4, 2 * width, drop, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output))

    def forward(self, raw, phase, task):
        z = self.encoder(raw)
        previous = torch.cat((z[:, :1], z[:, :-1]), dim=1)
        n = z.shape[1]
        x = self.mix(torch.cat((z, z - previous, z - z[:, :1], phase, self.task(task)[:, None].expand(-1, n, -1)), dim=-1))
        mask = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        return self.head(self.temporal(x, src_mask=mask, is_causal=True))

    def step(self, raw, phase, task, state=None):
        if state is not None:
            raw = torch.cat((state[0], raw), dim=1)
            phase = torch.cat((state[1], phase), dim=1)
        return self.forward(raw, phase, task)[:, -1:], (raw, phase)


class Probe(nn.Module):
    def __init__(self, spec, dim):
        super().__init__()
        self.spec = spec
        self.band_end = len(HEADS) + len(BANDS) + 2
        self.mode_end = self.band_end + (24 if spec.modes else 0)
        self.output_size = self.mode_end + (2 if spec.bridge else 0)
        if spec.adapter:
            self.adapters = nn.ModuleList([
                nn.Sequential(nn.Linear(self.band_end + 4, 20), nn.LayerNorm(20), nn.GELU(), nn.Linear(20, len(HEADS)))
                for _ in TASKS])
            for head in self.adapters:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        if spec.residual:
            self.register_buffer("centers", torch.zeros(len(TASKS), 23, dim))
            self.register_buffer("spreads", torch.ones(len(TASKS), 23, dim))
            self.residual = nn.Sequential(nn.Linear(dim, 40), nn.LayerNorm(40), nn.GELU())
            extra_dim = 41
        else:
            extra_dim = 0
        if spec.chunks:
            self.block = nn.Sequential(nn.Linear(CHUNK_WIDTH, 32), nn.LayerNorm(32), nn.GELU())
            self.local = nn.Sequential(nn.Conv1d(32, 32, 3, padding=1), nn.GELU())
            self.when = nn.Linear(32, 1)
            dim += 96 - CHUNK_LENGTH * CHUNK_WIDTH
        if spec.arch == "attention":
            self.core = QueryAttention(spec.width, dim + extra_dim, spec.drop, self.output_size)
        else:
            self.core = ActiveNet(Config(spec.bank, arch=spec.arch, width=spec.width, drop=spec.drop), dim + extra_dim)
            self.core.out[-1] = nn.Linear(spec.width, self.output_size)

    def inputs(self, raw, phase, task):
        vector, actions = raw, None
        if self.spec.chunks:
            size = CHUNK_LENGTH * CHUNK_WIDTH
            batch, queries, _ = raw.shape
            x = self.block(raw[..., :size].reshape(batch * queries, CHUNK_LENGTH, CHUNK_WIDTH))
            x = x + self.local(x.transpose(1, 2)).transpose(1, 2)
            rep = torch.cat((x[:, :3].mean(1), x[:, 3:6].mean(1), x[:, 6:].mean(1)), dim=-1)
            vector = torch.cat((rep.reshape(batch, queries, -1), raw[..., size:]), dim=-1)
            actions = self.when(x).reshape(batch, queries, CHUNK_LENGTH)
        if self.spec.residual:
            q = torch.round(phase[..., 0] * 24).long().clamp_(0, 22)
            delta = ((raw - self.centers[task[:, None], q]) / self.spreads[task[:, None], q]).clamp(-7., 7.)
            power = torch.log1p(delta.square().mean(-1, keepdim=True))
            vector = torch.cat((vector, self.residual(delta), power), dim=-1)
        return vector, actions

    @torch.no_grad()
    def normal_reference(self, x, phase, task, clean, weak):
        q = torch.round(phase[..., 0] * 24).long().clamp_(0, 22)
        weight = clean.float() + .46 * weak
        wx = weight[..., None] * x
        for tag in range(len(TASKS)):
            rows = task == tag
            p = q[rows]
            pool = weight[rows]
            group = wx[rows]
            group_x = x[rows]
            center = group.sum((0, 1)) / pool.sum().clamp_min(1.)
            for t in range(23):
                close = (1. - (p - t).abs() / 2.4).clamp_min(0.)
                total = (close * pool).sum()
                mean = (group * close[..., None]).sum((0, 1))
                self.centers[tag, t] = (mean + 8 * center) / (total + 8)
                variance = (((group_x - self.centers[tag, t]).square() * (close * pool)[..., None]).sum((0, 1)) + 10) / (total + 10)
                self.spreads[tag, t] = variance.sqrt().clamp(.25, 5.)

    def readout(self, prediction, actions, phase, task):
        main = prediction[..., :len(HEADS)]
        bands = prediction[..., len(HEADS):self.band_end]
        if self.spec.aux:
            timing = torch.stack((bands[..., 1:5].amax(-1), bands[..., 2:5].amax(-1), bands[..., 1]), dim=-1)
            if actions is not None:
                early = actions[..., :6].amax(-1)
                timing = torch.stack((timing[..., 0], .75 * timing[..., 1] + .25 * early, timing[..., 2]), dim=-1)
            main = torch.cat((.87 * main[..., :3] + .13 * timing, main[..., 3:]), dim=-1)
        if self.spec.ordinal:
            p = bands.softmax(-1)
            mass = torch.stack((p[..., 1:5].sum(-1), p[..., 2:5].sum(-1), p[..., 1]), dim=-1)
            merged = torch.logit(mass.clamp(1e-5, 1 - 1e-5))
            scale = min(.49, self.spec.ordinal)
            main = torch.cat(((1 - scale) * main[..., :3] + scale * merged, main[..., 3:]), dim=-1)
        if self.spec.adapter:
            x = torch.cat((main, bands, phase), dim=-1)
            corrections = torch.stack([head(x) for head in self.adapters], dim=-2)
            indices = task[:, None, None, None].expand(-1, x.shape[1], 1, len(HEADS))
            main = main + self.spec.adapter * corrections.gather(-2, indices).squeeze(-2)
        return main, bands

    def forward(self, raw, phase, task):
        return self.training_outputs(raw, phase, task)[0]

    def bridge_mix(self, main, previous):
        merged = (1 - self.spec.bridge) * main[..., :2] + self.spec.bridge * previous
        return torch.cat((merged, main[..., 2:]), dim=-1)

    def training_outputs(self, raw, phase, task):
        vector, actions = self.inputs(raw, phase, task)
        raw = self.core(vector, phase, task)
        main, bands = self.readout(raw, actions, phase, task)
        future = raw[..., self.mode_end:]
        if self.spec.bridge:
            main = torch.cat((main[:, :1], self.bridge_mix(main[:,1:], future[:,:-1])), dim=1)
        return main, bands, actions, raw[..., self.band_end:self.mode_end], future

    def step(self, raw, phase, task, state=None):
        vector, actions = self.inputs(raw, phase, task)
        prev = None
        if self.spec.bridge and state is not None:
            state, prev = state
        result, state = self.core.step(vector, phase, task, state)
        main = self.readout(result, actions, phase, task)[0]
        if self.spec.bridge:
            main = self.bridge_mix(main, prev) if prev is not None else main
            state = state, result[..., self.mode_end:]
        return main, state


def local_supervision(data, ids):
    b = np.zeros((len(ids), data.T, len(BANDS) + 2), dtype=np.float32)
    action = np.zeros((len(ids), data.T, CHUNK_LENGTH), dtype=np.float32)
    local = np.zeros((len(ids), data.T), dtype=bool)
    for i, row in enumerate(data.subset(ids)):
        frames = np.asarray(row["query_frames"])
        for event in row["events"]:
            delta = event["a_frame"] - frames
            for k, (lo, hi) in enumerate(BANDS):
                b[i, :len(frames), k] = np.maximum(b[i, :len(frames), k], (delta >= lo) & (delta <= hi))
            rec = event["b_frame"]
            if rec is not None:
                b[i, :len(frames), -2] = np.maximum(b[i, :len(frames), -2], (frames >= rec) & (frames <= rec + 85))
            b[i, :len(frames), -1] = np.maximum(b[i, :len(frames), -1], (delta >= -100) & (delta <= 80))
            q = (delta - 1) // 5
            a = np.clip(1. - .73 * np.abs(q[:, None] - np.arange(CHUNK_LENGTH)), 0., 1.)
            action[i, :len(frames)] = np.maximum(action[i, :len(frames)], a * ((delta > 0) & (delta <= 51))[:, None])
            local[i, :len(frames)] |= (delta > 30) & (delta <= 101)
    return torch.from_numpy(b), torch.from_numpy(action), torch.from_numpy(local)


def weighted_parameters(y, weight, eps=.5):
    p = (y * weight).sum((0, 1))
    n = ((1 - y) * weight).sum((0, 1))
    ratio = (n / p.clamp_min(1.)).clamp(1., 28.)
    return ratio, ((p * ratio + n) / len(y)).clamp_min(eps)


def train_teacher(x, phase, task, y, weight, lengths, cfg, rng):
    """A look-ahead view supplies supervision for training rows only."""
    future = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
    allowed = torch.arange(x.shape[1])[None] + 1 < torch.from_numpy(lengths)[:, None]
    delta = (future - x) * allowed[..., None]
    source = torch.cat((x, delta), dim=-1)
    head = ActiveNet(Config(cfg.bank, arch="gru", width=64, drop=.30), source.shape[-1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0014, weight_decay=.025)
    ratio, norm = weighted_parameters(y, weight)
    for _ in range(7):
        head.train()
        for batch in np.array_split(rng.permutation(len(x)), (len(x)+63)//64):
            logits = head(source[batch], phase[batch], task[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y[batch], pos_weight=ratio, reduction="none")
            loss = ((loss * weight[batch]).sum((0, 1)) / norm).mean() / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    head.eval()
    with torch.no_grad():
        logits = torch.cat([head(source[batch], phase[batch], task[batch])
                            for batch in np.array_split(np.arange(len(x)), (len(x)+79)//80)])
    return (logits / 1.65).sigmoid(), allowed


def ranking(logits, hard, weight, clean, weak, local, tasks, match, tail):
    # Compare a valid alarm window against independent, matched clean queries.
    # The trajectory-maximum term also controls when one false hit spoils the episode.
    loss = logits.new_zeros(())
    task_match = tasks[:, None] == tasks[None, :]
    phase_clean = F.max_pool1d(clean.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1) > 0
    for head, coeff in ((0, 1.), (1, .83), (4, .23)):
        s = logits[..., head]
        pos = weight[..., head] * (hard[..., head] > .999)
        edge = F.softplus(-s) * pos
        valid = clean.any(1)
        masked = s.masked_fill(~clean, -22.)
        trajectory = masked.amax(1)
        high = F.softplus(trajectory) * valid
        w_weak = weak.any(1)
        weak_high = F.softplus(s.masked_fill(~weak, -22.).amax(1)) * w_weak
        top = high.topk(max(1, len(high) // 6)).values.mean()
        loss = loss + coeff * (edge.sum() / pos.sum().clamp_min(1) + tail * (top + .68 * high.sum() / valid.sum().clamp_min(1))
                                 + .13 * weak_high.sum() / w_weak.sum().clamp_min(1))
        if match:
            same_phase = F.max_pool1d(masked.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            diff = s[:, None, :] - same_phase[None, :, :]
            mass = pos[:, None, :] * phase_clean[None, :, :] * task_match[..., None]
            compared = (F.softplus(.52 - diff) * mass).sum() / mass.sum().clamp_min(1)
            far = local & clean
            future = (F.softplus(s) * far).sum() / far.sum().clamp_min(1)
            loss = loss + coeff * match * (compared + .14 * future)
    return loss


def layout_pairs(data, ids):
    groups = {}
    for i, row in enumerate(data.subset(ids)):
        groups.setdefault(layout_key(row), []).append(i)
    return [np.asarray(group, dtype=int) for group in groups.values()]


def matched_batches(groups, rng):
    bucket = []
    for i in rng.permutation(len(groups)):
        group = groups[i]
        if len(bucket) + len(group) > 56:
            yield np.array(bucket, dtype=int)
            bucket = []
        bucket.extend(group)
    if bucket:
        yield np.array(bucket, dtype=int)


def paired_loss(scores, labels, weight, clean, weak, group):
    near = group[:, None] == group[None, :]
    near.fill_diagonal_(False)
    compare = clean + .26 * weak.float()
    report = scores.new_zeros(())
    for head, factor in ((0, 1.), (1, .9), (4, .25)):
        p = (labels[..., head] > .999) * weight[..., head]
        valid = p[:, None, :] * compare[None, :, :] * near[..., None]
        rank = scores[..., head]
        delta = rank[:, None] - rank[None]
        report += factor * (F.softplus(.64 - delta) * valid).sum() / valid.sum().clamp_min(1.)
    return report


def difficult_queries(probs, hard, windows, weight, scale):
    mastery = weight.clone()
    p = stable_prob(probs)
    for head in (0, 1):
        s = p[..., head]
        peaks = windows.negative_max(s)
        cutoff = windows.quantile(peaks, .085, correction=False)
        strength = max(.085, float(np.quantile(peaks[np.isfinite(peaks)], .97) - cutoff))
        danger = np.clip((s - cutoff) / strength + .58, 0., 1.8)
        missed = np.clip((cutoff - s) / strength + .35, 0., 1.8)
        pos = hard[..., head].numpy() > .999
        weight_up = windows.clean * danger + pos * missed
        mastery[..., head] *= (1 + scale * torch.from_numpy(weight_up))
    return mastery


def jitter_phase(phase, jitter, rng):
    z = torch.from_numpy(rng.uniform(-jitter, jitter, size=(len(phase), 1)).astype(np.float32)) / 1200.
    t = (phase[..., 0] + z).clamp_min(0.)
    return torch.stack((t, t*t, t.sqrt(), torch.log1p(12*t)), dim=-1)


def constraint_loss(logits, truth, w, clean, cutoff):
    p = logits.sigmoid()
    score = .64*p[...,0] + .36*p[...,1]
    soft = torch.sigmoid((score - cutoff) * 18.)
    possible = clean.any(1)
    false_any = soft.masked_fill(~clean, 0.).amax(1)
    penalty = (false_any * possible).sum() / possible.sum().clamp_min(1.)
    result = .72 * penalty + .40 * F.relu(penalty - .10)
    for head, weight in ((0, 1.), (1, .88)):
        positive = (truth[...,head] > .999) * w[...,head]
        reward = ((1 - soft) * positive).sum() / positive.sum().clamp_min(1.)
        result = result + weight * reward
    return result


@torch.inference_mode()
def infer(model, x, data, ids):
    model.eval()
    return np.concatenate([model(x[part], data.phase[part], data.task[part]).numpy() for part in np.array_split(ids, (len(ids)+79)//80)])


def judge(windows, logits, fallback, state_priority=0.):
    probabilities = stable_prob(logits)
    fixed = (fallback & windows.clean).any(1)
    evaluated = []
    for w in (.57, .79, 1.):
        s = w * probabilities[..., 0] + (1 - w) * probabilities[..., 1]
        null = windows.negative_max(s)
        for limit in (.06, .08, .095):
            eligible = np.isfinite(null)
            target = int(eligible.sum() * limit)
            clean = np.sort(null[eligible & ~fixed])[::-1]
            cut = clean[max(0, min(len(clean) - 1, target - int(fixed.sum())))]
            c = counts(windows, (s > cut) | fallback)
            n, e, d, f, weak, recover = rates(c)
            evaluated.append((.47*n + .44*e + .09*recover - .033*weak - max(.905-d, 0)*.65 - max(f-.08, 0)*1.3, c))
    point = max(evaluated[1::3], key=lambda p: p[0])[1]
    base = float(np.mean([v for v, _ in evaluated]))
    if state_priority:
        single = probabilities[..., 4]
        cutoff = windows.quantile(windows.negative_max(single), .045, correction=False)
        state = summary(counts(windows, single > cutoff))["rates"]["active"]
        base += state_priority * state
    return {"objective": base, **summary(point)}


def fit(data, packet, trial, ids, dev, interval, partition, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, specs = data.input(trial.bank, ids, partition)
    model = Probe(trial, x.shape[-1])
    truth, mass, transition, weak, shoulder = (t[ids] for t in packet)
    if trial.adaptive:
        peak = torch.tensor([{"labeled": 1., "automatic": .94, "pending": .86}[data.rows[i]["status"]] for i in ids])
        shoulder_weight = .22 + .60 * (1 - peak)
        target = torch.maximum(truth * peak[:, None, None], shoulder * shoulder_weight[:, None, None])
    else:
        target = torch.maximum(truth, .26 * shoulder)
    weight = mass.clone() + trial.weak * weak[..., None]
    weight[..., :4] *= 1 + .28 * transition[..., None]
    if trial.legacy:
        weight[torch.from_numpy(data.is_legacy[ids])] *= trial.legacy
    if trial.known:
        confirmed = torch.tensor([data.rows[i]["status"] == "labeled" for i in ids])
        weight *= 1 + trial.known * confirmed[:, None, None]
    windows = Windows(data.subset(ids), data.T)
    clean = torch.from_numpy(windows.clean)
    if trial.residual:
        model.normal_reference(x[ids], data.phase[ids], data.task[ids], clean, weak)
    band, action, local = local_supervision(data, ids)
    if trial.far:
        long_lead = band[..., 3:5].amax(-1)
        weight[..., 1] *= 1 + trial.far * long_lead
        weight[..., 0] *= 1 + .43 * trial.far * long_lead
    if trial.focus:
        tier = weight.new_tensor([{"stack_bowls": 1., "put_bottles_into_dustbin": .87, "build_tower": .49,
                                   "make_kong": .35}.get(data.rows[i]["task"], .05) for i in ids])
        weight *= 1 + trial.focus * tier[:, None, None]
    if trial.modes:
        type_label, type_weight = mode_targets(data, ids, clean)
    if trial.bridge:
        bridge_target = truth[:,1:,:2]
        bridge_weight = weight[:,1:,:2]
        bridge_ratio, bridge_norm = weighted_parameters(bridge_target, bridge_weight)
    ratio, norm = weighted_parameters(target, weight)
    aux_weight = weight[..., :1]
    b_ratio, b_norm = weighted_parameters(band, aux_weight)
    a_ratio, a_norm = weighted_parameters(action, aux_weight)
    if trial.ordinal:
        priorities = band.new_tensor([.9, 1.8, 1.7, 1.6, 1.5, 1.3, 1.1, .5])
        assigned = band[..., :-1] * priorities
        strength, category = assigned.max(-1)
        category = torch.where(strength > 0, category, len(BANDS) + 1)
        stat = torch.bincount(category.flatten(), weights=aux_weight[..., 0].flatten(), minlength=len(BANDS)+2)
        adjust = (stat.sum() / stat.clamp_min(1.)).sqrt().clamp(1., 12.)
    point_mass = torch.tensor([1., trial.early, .52, .35, trial.active]) / norm
    if trial.distill:
        teacher, observed_next = train_teacher(x[ids], data.phase[ids], data.task[ids], truth, weight, data.lengths[ids], trial, rng)
    optim = torch.optim.AdamW(model.parameters(), lr=trial.lr, weight_decay=.023)
    turn = max(4, int(epochs*.62))
    if trial.adapter:
        model.adapters.requires_grad_(False)
    if trial.paired:
        groups = layout_pairs(data, ids)
        group_map = np.zeros(len(ids), dtype=np.int64)
        for i, members in enumerate(groups):
            group_map[members] = i
    records = []
    best = -np.inf
    selected = score = None
    current_weight = weight
    constraint_cut = .76
    for epoch in range(1, epochs + 1):
        if trial.adapter and epoch == turn:
            model.requires_grad_(False)
            model.adapters.requires_grad_(True)
            optim = torch.optim.AdamW(model.adapters.parameters(), lr=trial.lr * 1.65, weight_decay=.05)
        mining = trial.revisit and epoch > max(3, int(epochs * .48)) and epoch % 2 == 0
        active_constraint = trial.constrained and epoch > 3
        if mining or (active_constraint and epoch % 2 == 0):
            predicted = infer(model, x, data, ids)
            if mining:
                current_weight = difficult_queries(predicted, truth, windows, weight, trial.revisit)
                for group in optim.param_groups:
                    group["lr"] = trial.lr * .63
            if active_constraint:
                p = stable_prob(predicted)
                s = .64*p[...,0] + .36*p[...,1]
                estimate = windows.quantile(windows.negative_max(s), .055, correction=False)
                constraint_cut = .35*constraint_cut + .65*estimate
        model.train()
        if trial.adapter and epoch >= turn:
            model.core.eval()
        batches = matched_batches(groups, rng) if trial.paired else np.array_split(rng.permutation(len(ids)), (len(ids)+55)//56)
        for batch in batches:
            at = ids[batch]
            task = data.task[at]
            phase = data.phase[at]
            values = x[at]
            if trial.jitter:
                phase = jitter_phase(phase, trial.jitter, rng)
                offset = CHUNK_LENGTH * CHUNK_WIDTH if trial.chunks else 0
                mask = torch.from_numpy(rng.random(len(at)) < .35)
                values[mask, :, offset:offset+22] = 0.
            main, aux, pieces, kinds, future = model.training_outputs(values, phase, task)
            w = current_weight[batch]
            point = F.binary_cross_entropy_with_logits(main, target[batch], pos_weight=ratio, reduction="none")
            loss = ((point*w).sum((0, 1)) * point_mass).sum() / len(batch)
            if trial.distill:
                m = observed_next[batch, :, None] * w
                distill = F.binary_cross_entropy_with_logits(main / 1.65, teacher[batch], reduction="none")
                loss += 1.65 ** 2 * trial.distill * (distill * m).sum() / m.sum().clamp_min(1.)
            loss += .49 * ranking(main, truth[batch], w, clean[batch], weak[batch], local[batch], task, trial.match, trial.tail)
            if active_constraint:
                loss += trial.constrained * constraint_loss(main, truth[batch], w, clean[batch], constraint_cut)
            if trial.paired:
                pair = paired_loss(main, truth[batch], w, clean[batch], weak[batch], torch.from_numpy(group_map[batch]))
                loss += trial.paired * pair
            if trial.aux:
                aw = aux_weight[batch]
                extra = F.binary_cross_entropy_with_logits(aux, band[batch], pos_weight=b_ratio, reduction="none")
                loss += trial.aux * ((extra * aw).sum((0, 1)) / b_norm).mean() / len(batch)
                if pieces is not None:
                    action_loss = F.binary_cross_entropy_with_logits(pieces, action[batch], pos_weight=a_ratio, reduction="none")
                    loss += .55 * trial.aux * ((action_loss * aw).sum((0, 1)) / a_norm).mean() / len(batch)
            if trial.ordinal:
                aux_class = F.cross_entropy(aux.transpose(1, 2), category[batch], weight=adjust, reduction="none")
                ow = aux_weight[batch, :, 0]
                loss += trial.ordinal * .42 * (aux_class * ow).sum() / ow.sum().clamp_min(1.)
            if trial.modes:
                mode = F.cross_entropy(kinds.transpose(1, 2), type_label[batch], reduction="none")
                mw = type_weight[batch]
                loss += trial.modes * (mode * mw).sum() / mw.sum().clamp_min(1.)
            if trial.bridge:
                lead = F.binary_cross_entropy_with_logits(future[:,:-1], bridge_target[batch], pos_weight=bridge_ratio, reduction="none")
                loss += .49 * ((lead * bridge_weight[batch]).sum((0,1)) / bridge_norm).mean() / len(batch)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optim.step()
        if dev is not None:
            values = infer(model, x, data, dev)
            entry = {"epoch": epoch, **judge(interval[0], values, interval[1], max(trial.active - .50, 0) * .36)}
            records.append(entry)
            if entry["objective"] > best:
                best, score = entry["objective"], values
                selected = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if selected is not None:
        model.load_state_dict(selected)
    return model, specs, score, records


def portfolio(group):
    banks = ("core", "early", "middle", "late", "broad", "expert")
    if group == "bridge":
        return [Trial("v6-bridge-core", "core", "lstm", bridge=.34, weak=.25),
                Trial("v6-bridge-early", "early", "lstm", width=80, bridge=.38, paired=.34),
                Trial("v6-bridge-ordinal", "middle", "gru", width=80, bridge=.41, ordinal=.32, weak=.26),
                Trial("v6-bridge-seam", "seam_early", "lstm", width=80, bridge=.34, chunks=True, far=.57),
                Trial("v6-bridge-chunk", "middle", "gru", width=80, bridge=.47, chunks=True, constrained=.31),
                Trial("v6-bridge-residual", "early", "gru", width=80, bridge=.26, residual=True, known=.56),
                Trial("v6-bridge-teacher", "middle", "lstm", width=80, bridge=.36, distill=.29, chunks=True)]
    if group == "constraint":
        return [Trial("v6-constraint-core", "core", "lstm", width=80, constrained=.60, weak=.23),
                Trial("v6-constraint-early", "early", "gru", width=80, constrained=.67, paired=.30, far=.40),
                Trial("v6-constraint-chunk", "early", "lstm", width=80, chunks=True, constrained=.55, aux=.46),
                Trial("v6-constraint-ordinal", "early", "gru", width=80, constrained=.75, ordinal=.41, adaptive=True),
                Trial("v6-constraint-flow", "flow_early", "gru", width=80, constrained=.50, chunks=True, weak=.32),
                Trial("v6-constraint-review", "middle", "lstm", width=80, constrained=.60, known=.9, revisit=.60),
                Trial("v6-constraint-balanced", "middle", "gru", width=80, constrained=.43, paired=.48, focus=.68, far=.60)]
    if group == "seam":
        return [Trial("v6-seam-core", "seam_core", "lstm", width=72, weak=.24, paired=.36),
                Trial("v6-seam-early", "seam_early", "lstm", width=80, paired=.37, weak=.27, aux=.48),
                Trial("v6-seam-mid", "seam_middle", "gru", width=80, paired=.39, revisit=.65),
                Trial("v6-seam-chunk", "seam_early", "lstm", width=80, chunks=True, weak=.27, far=.52),
                Trial("v6-seam-active", "seam_middle", "gru", width=80, active=1.50, aux=.50),
                Trial("v6-seam-motion", "seam_only", "lstm", paired=.38, chunks=True, aux=.49, weak=.37),
                Trial("v6-seam-ordinal", "seam_core", "tcn", ordinal=.45, adaptive=True, weak=.24),
                Trial("v6-seam-forecast", "seam_early", "attention", distill=.30, far=.65, jitter=24.)]
    if group == "adapter":
        return [Trial("v6-adapter-core", "core", "lstm", width=80, adapter=.60, weak=.26),
                Trial("v6-adapter-early", "early", "gru", width=80, adapter=.70, revisit=.64),
                Trial("v6-adapter-middle", "middle", "lstm", width=80, adapter=.76, adaptive=True, aux=.46),
                Trial("v6-adapter-review", "core", "lstm", adapter=.65, known=.90, far=.75),
                Trial("v6-adapter-chunk", "early", "lstm", width=80, chunks=True, adapter=.68, far=.61),
                Trial("v6-adapter-paired", "middle", adapter=.71, paired=.45, aux=.51),
                Trial("v6-adapter-residual", "middle", "gru", width=80, residual=True, adapter=.73),
                Trial("v6-adapter-state", "early", adapter=.64, active=1.46, early=1.42)]
    if group == "sweep":
        rng = np.random.default_rng(238811)
        sampled = []
        liver = ("early", "middle", "core", "flow_early", "flow_modal", "expert")
        for i in range(30):
            view = liver[i % len(liver)]
            architecture = str(rng.choice(("lstm", "lstm", "gru", "gru", "tcn", "attention")))
            pick = lambda values: float(rng.choice(values))
            sampled.append(Trial(f"v6-sweep-{i+1:02d}", view, architecture, width=int(rng.choice((64, 72, 80, 88))),
                                 drop=pick((.21, .27, .33, .40)), lr=pick((.00078, .001, .0012, .00155)),
                                 chunks=i % 3 == 1, weak=pick((.14, .23, .31, .42)),
                                 match=pick((.23, .40, .55, .72)), tail=pick((.28, .40, .52)),
                                 aux=pick((.23, .37, .52, .68)), early=pick((.78, 1.15, 1.43, 1.69)),
                                 known=pick((0., .42, .85)), distill=pick((0., 0., .26, .40)),
                                 residual=i % 6 == 2, paired=pick((0., 0., .34, .49)),
                                 ordinal=pick((0., 0., .29, .40)), adaptive=bool(i % 4 == 1),
                                 revisit=pick((0., .54, .83)), jitter=pick((0., 0., 20., 34.)),
                                 modes=pick((0., .28, .45)), far=pick((0., .38, .76))))
        return sampled
    if group == "reason":
        return [Trial("v6-reason-early-mine", "early", modes=.54, revisit=.82, weak=.26, far=.70, focus=.45),
                Trial("v6-reason-chunk-mid", "middle", "lstm", width=80, modes=.51, chunks=True, paired=.43, far=.66),
                Trial("v6-reason-flow", "flow_early", "gru", width=80, modes=.46, revisit=.50, known=.50),
                Trial("v6-reason-far", "middle", "lstm", modes=.53, ordinal=.37, early=1.45, far=1.3),
                Trial("v6-reason-known", "middle", "lstm", width=80, modes=.49, adaptive=True, far=.61, known=.95),
                Trial("v6-reason-bottle-stack", "early", "gru", width=80, modes=.52, focus=1.15, far=.85, residual=True),
                Trial("v6-reason-early-jitter", "early", "lstm", width=80, modes=.38, jitter=32., far=.82),
                Trial("v6-reason-verified-pairs", "middle", "gru", width=80, modes=.45, paired=.44, known=.84, focus=.8)]
    if group == "cascade":
        return [Trial("v6-cascade-v4-core", "core", "lstm", width=64, weak=.24, revisit=.94, tail=.42),
                Trial("v6-cascade-v4-early", "early", "gru", width=80, revisit=1.10, match=.45),
                Trial("v6-cascade-reviewed", "middle", "lstm", width=80, revisit=.72, known=.80, adaptive=True),
                Trial("v6-cascade-chunk", "early", "lstm", width=80, chunks=True, revisit=.82, match=.45),
                Trial("v6-cascade-jitter", "middle", "gru", width=72, revisit=.95, jitter=25., weak=.33),
                Trial("v6-cascade-jitter-core", "core", "lstm", jitter=35., revisit=.62, early=1.52),
                Trial("v6-cascade-paired", "early", "gru", paired=.42, revisit=.79, jitter=15.),
                Trial("v6-cascade-ordinal", "middle", "gru", ordinal=.40, revisit=1.10, adaptive=True, early=1.47)]
    if group == "flow":
        return [Trial("v6-flow-early", "flow_early", "lstm", width=80, paired=.46),
                Trial("v6-flow-full", "flow_full", "attention", width=80, aux=.45),
                Trial("v6-flow-modal", "flow_modal", "gru", width=80, weak=.26, tail=.38),
                Trial("v6-flow-modal-core", "modal", "lstm", width=80, paired=.45, aux=.51),
                Trial("v6-flow-residual", "flow_early", "gru", residual=True, weak=.29),
                Trial("v6-flow-reviewed", "flow_modal", "lstm", width=80, ordinal=.30, adaptive=True, known=.92),
                Trial("v6-flow-chunk", "flow_early", "gru", chunks=True, aux=.58, weak=.34),
                Trial("v6-flow-distill", "flow_modal", "lstm", width=80, distill=.36, aux=.45)]
    if group == "state":
        return [Trial("v6-state-core", "core", "lstm", active=1.7, weak=.24, match=.35, aux=.64),
                Trial("v6-state-early", "early", active=1.55, weak=.31, aux=.56),
                Trial("v6-state-middle", "middle", "lstm", active=1.8, known=.65, residual=True),
                Trial("v6-state-matched", "middle", active=1.55, paired=.48, weak=.28),
                Trial("v6-state-chunk", "early", active=1.53, chunks=True, weak=.29, adaptive=True),
                Trial("v6-state-teacher", "core", "lstm", active=1.46, distill=.42, aux=.57),
                Trial("v6-state-expert", "expert", "attention", active=1.76, weak=.30, ordinal=.32)]
    if group == "ordinal":
        return [Trial("v6-ordinal-core", "core", "lstm", ordinal=.44, aux=.21, adaptive=True),
                Trial("v6-ordinal-early", "early", ordinal=.56, aux=.16, adaptive=True, early=1.54),
                Trial("v6-ordinal-middle", "middle", "lstm", width=80, ordinal=.51, aux=.26, weak=.26),
                Trial("v6-ordinal-chunk", "early", "lstm", width=80, chunks=True, ordinal=.39, aux=.34),
                Trial("v6-ordinal-attention", "early", "attention", ordinal=.51, tail=.38),
                Trial("v6-ordinal-paired", "middle", ordinal=.40, paired=.42, adaptive=True, early=1.45),
                Trial("v6-ordinal-residual", "core", "lstm", ordinal=.43, residual=True, adaptive=True),
                Trial("v6-ordinal-teacher", "early", width=80, ordinal=.42, distill=.27, known=.57)]
    if group == "residual":
        return [Trial("v6-residual-core", "core", "lstm", residual=True, aux=.48),
                Trial("v6-residual-early", "early", residual=True, match=.45, weak=.23),
                Trial("v6-residual-attention", "early", "attention", residual=True, tail=.33, early=1.45),
                Trial("v6-residual-middle", "middle", "lstm", width=80, residual=True, weak=.32, aux=.51),
                Trial("v6-residual-chunk", "middle", chunks=True, residual=True, tail=.31),
                Trial("v6-residual-expert", "expert", width=88, residual=True, tail=.37),
                Trial("v6-residual-history", "history", "tcn", chunks=True, residual=True, legacy=.49)]
    if group == "paired":
        return [Trial("v6-paired-early", "early", paired=.46, weak=.23, aux=.48),
                Trial("v6-paired-core-lstm", "core", "lstm", paired=.58, early=1.52),
                Trial("v6-paired-middle", "middle", paired=.60, match=.30, weak=.30),
                Trial("v6-paired-chunk", "early", "lstm", width=80, chunks=True, paired=.49, weak=.25),
                Trial("v6-paired-attention", "middle", "attention", paired=.62, tail=.34),
                Trial("v6-paired-residual", "early", residual=True, paired=.47, known=.46),
                Trial("v6-paired-expert", "expert", paired=.47, weak=.34, aux=.30),
                Trial("v6-paired-teacher", "early", "lstm", width=80, paired=.47, distill=.31)]
    if group == "history":
        return [Trial("v6-history-lstm", "history", "lstm", chunks=True, legacy=.49, aux=.4),
                Trial("v6-history-gru", "history", chunks=True, legacy=.54, aux=.33),
                Trial("v6-history-recent", "history", chunks=True, aux=.42),
                Trial("v6-history-gru-more", "history", chunks=True, legacy=.78, width=96, match=.62),
                Trial("v6-history-compact", "history", "lstm", legacy=.61, early=1.53),
                Trial("v6-history-tcn", "history", "tcn", chunks=True, legacy=.45, weak=.22, match=.83)]
    if group == "teacher":
        return [Trial("v6-teacher-early", "early", distill=.38, match=.45, weak=.20),
                Trial("v6-teacher-middle", "middle", distill=.46, match=.52),
                Trial("v6-teacher-interval", "middle", "lstm", width=80, distill=.52, aux=.58, early=1.50),
                Trial("v6-teacher-chunk", "early", "lstm", width=80, chunks=True, distill=.34, match=.66),
                Trial("v6-teacher-attention", "core", "attention", distill=.53, aux=.42),
                Trial("v6-teacher-broad", "broad", width=80, distill=.31, tail=.32),
                Trial("v6-teacher-expert", "expert", width=80, distill=.40, weak=.21),
                Trial("v6-teacher-task-focus", "early", "lstm", distill=.27, known=.83, early=1.68, match=.82)]
    if group == "chunk":
        return [Trial(f"v6-chunk-{view}", view, chunks=True) for view in banks[:4]] + [
            Trial("v6-chunk-tcn", "middle", "tcn", chunks=True, weak=.24, aux=.62),
            Trial("v6-chunk-lstm", "early", "lstm", width=80, chunks=True, weak=.29, match=.82),
            Trial("v6-chunk-attention", "middle", "attention", chunks=True, aux=.58, early=1.55),
            Trial("v6-chunk-far-rank", "core", chunks=True, weak=.12, match=1., aux=.47, early=1.55),
        ]
    return [Trial(f"v6-match-{view}", view) for view in banks] + [
        Trial("v6-match-attention", "middle", "attention", width=64, tail=.36),
        Trial("v6-match-lstm", "early", "lstm", width=80, match=.76, weak=.19, early=1.48),
        Trial("v6-match-hard-early", "early", match=.96, tail=.56, early=1.72, weak=.22),
        Trial("v6-match-reviewed", "middle", "lstm", known=.9, weak=.23, tail=.43, aux=.54),
    ]


def run(options):
    data = open_base(options)
    attach_chunks(data, options.cache)
    if options.group in {"seam", "bridge"}:
        attach_seams(data, options.cache)
    if options.group in {"flow", "reason", "sweep", "consensus", "constraint"}:
        attach_flows(data, set(FLOW) | set(MODAL))
    if options.group in {"history", "residual"}:
        attach_history(data, options.cache)
        packet = append_legacy_labels(data, options.legacy_annotations)
    else:
        packet = targets(data)
    options.out.mkdir(parents=True, exist_ok=False)
    subsets = [data.folds(k) for k in range(3)]
    state = []
    for train, dev in subsets:
        w = Windows(data.subset(dev), data.T)
        value, cut = old_interval(options.v3, "oof", w)
        state.append((w, value > cut))
    traces, logits, trials = {}, {}, {}
    pool = portfolio(options.group) if not options.seed_trials else [
        Trial(**torch.load(path, map_location="cpu", weights_only=True)["trial"]) for path in options.seed_trials]
    for spec in pool:
        if options.seed_trials:
            spec = replace(spec, name="v6-consensus-" + spec.name.removeprefix("v6-"))
        trials[spec.name] = spec

    def one(spec, fold):
        train, dev = subsets[fold]
        if spec.legacy:
            train = with_legacy(data, train)
        predictions, reports = [], []
        for seed in (1441, 3593, 6977)[:options.oof_seeds]:
            _, _, p, trace = fit(data, packet, spec, train, dev, state[fold], f"fold{fold}-{spec.legacy:g}", seed, options.epochs)
            predictions.append(p)
            reports.append(trace)
        prediction = np.mean(predictions, axis=0)
        report = reports[0]
        if options.oof_seeds == 1:
            best = max(report, key=lambda row: row["objective"])
        else:
            epoch = round(np.median([max(trace, key=lambda row:row["objective"])["epoch"] for trace in reports]))
            priority = max(spec.active - .50, 0) * .36
            best = {"epoch": epoch, **judge(state[fold][0], prediction, state[fold][1], priority)}
        traces.setdefault(spec.name, {})[str(fold)] = {"best": best, "trace": report}
        logits[spec.name, fold] = prediction
        print(spec.name, fold, best["epoch"], round(best["objective"], 4), best["rates"], flush=True)
        write_json(options.out / "search.json", traces)

    for spec in trials.values():
        one(spec, 0)
    rank = lambda name: np.mean([entry["best"]["objective"] for entry in traces[name].values()])
    depth = 3 if options.group == "sweep" else 1
    names = sorted(trials, key=rank, reverse=True)[:options.keep + depth]
    for name in names:
        for fold in (1, 2):
            one(trials[name], fold)
    chosen = sorted(names, key=rank, reverse=True)[:options.keep]
    dev_rows = data.subset(np.concatenate([dev for _, dev in subsets]))
    full, cal = data.members["fit"], data.members["calibration"]
    for name in chosen:
        spec = trials[name]
        fit_ids = with_legacy(data, full) if spec.legacy else full
        epochs = max(3, round(np.median([r["best"]["epoch"] for r in traces[name].values()])))
        checkpoints, forecasts = [], []
        for seed in (1441, 3593, 6977)[:options.seeds]:
            partition = f"all-{spec.legacy:g}"
            model, specs, _, _ = fit(data, packet, spec, fit_ids, None, None, partition, seed, epochs)
            x, _ = data.input(spec.bank, fit_ids, partition)
            checkpoints.append(model.state_dict())
            forecasts.append(infer(model, x, data, cal))
        torch.save({"schema": "rd-probe-v6", "trial": asdict(spec), "heads": HEADS, "epochs": epochs,
                    "models": checkpoints, "input_dim": x.shape[-1],
                    "features": [{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k,v in obj.items()}
                                 for obj in specs]}, options.out / f"{name}.pt")
        save_scores(options.out / f"oof-{name}.gz", dev_rows, np.concatenate([logits[name, k] for k in range(3)]))
        save_scores(options.out / f"cal-{name}.gz", data.subset(cal), np.mean(forecasts, axis=0))
    write_json(options.out / "frozen-models.json", {"materialized": chosen})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "layers", "assignment", "v3", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--group", choices=("chunk", "matched", "teacher", "history", "residual", "paired", "ordinal", "state", "flow", "cascade", "reason", "sweep", "consensus", "adapter", "seam", "constraint", "bridge"), required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--legacy-annotations", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--seed-trials", type=Path, nargs="+")
    parser.add_argument("--oof-seeds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--epochs", type=int, default=13)
    parser.add_argument("--keep", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if args.group in {"history", "residual"} and args.legacy_annotations is None:
        parser.error("--legacy-annotations is required for experiments that include a history model")
    if args.group in {"reason", "sweep", "consensus"} and args.annotations is None:
        parser.error("--annotations is required for models with a reason head")
    if args.group == "consensus" and not args.seed_trials:
        parser.error("--seed-trials lists the finalist checkpoints to re-fit")
    torch.set_num_threads(args.threads)
    run(args)
