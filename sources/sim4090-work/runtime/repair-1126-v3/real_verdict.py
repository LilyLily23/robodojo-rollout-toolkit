"""The real RoboDojo task verdict, read correctly.

Why this module exists
----------------------
``attempt<N>_episode.json["success"]`` (and ``best_of_3.json[*]["success"]``) is
**not** the task verdict.  In ``src/eval_client/eval_env.py`` the array is created
as ``self.success = [True] * self.num_envs`` (lines 114 and 218) and is only ever
assigned ``False`` by failure checks; the single ``= True`` sits in
``is_episode_end()`` (line 856) under ``get_reward() > 1 - 1e-3`` and is a no-op
because the flag is already ``True``.  Its true meaning is "no failure condition
fired".  Measured: it is already ``True`` before the expert suffix runs in 6/6
probed cells, including two with ``take_action_cnt == 0``.  It cannot tell a
faithful replay from one that never moved (both report ``True``).

The verdict is the predicate registered by ``run_reward()`` and evaluated by
``reward_manager`` -- pour: ``is_A_fluid_in_B`` over ``get_particle_positions()``;
fold: garment-landmark geometry; rigid: ``check([...])`` stacks.  ``run_reward()``
arms it; the outcome lands in ``reward_manager.get_reward()`` and never reached
the ``success`` field, so the offline replay never read it.

Public API
----------
``arm(env)``    register this task's predicates.  Call once, right after
                ``env.reset()`` (i.e. before the replayed prefix/suffix).
``read(env)``   read the verdict after the actions.  Returns a plain dict:

                    {"reward": 1.0, "verdict": "pass"|"fail"|"error",
                     "source": "...", "env_idx": 0, "num_envs": 1,
                     "reason": None | "<short code>",
                     "components": {...}}          # predicate-level detail

Both are cheap (no extra simulation steps).  ``read`` is safe to call once per
episode: ``get_reward(final_check=True)`` *pops* satisfied final checks, so do
not call it twice and expect the same answer.

Environment 0 only
-------------------
The replay driver runs ``num_envs == 1``.  If a caller runs more, only env 0 is
read (``ENV_IDX``) and ``num_envs`` is reported alongside the result; the other
envs' verdicts are not summarised here.

Failure attribution
-------------------
Cheap and honest.  The reward manager keeps the pending predicates, so on a fail
we re-evaluate every still-registered check *now* (``check_once``, read-only) and
report which registered predicate is false.  Two limits, stated rather than
hidden:

* A ``trigger_check`` is edge-triggered and popped when satisfied, so a fail
  means "the predicate was never satisfied at a qualifying moment".  Re-evaluating
  it now gives the current value, not the value at the (missed) trigger instant.
* When a failure *condition* fires it calls ``_mark_env_failed`` and does not
  record which condition it was; then the reason is only "a failure condition
  fired", not which one.
"""

from __future__ import annotations

import json

#: ``eval_env.is_episode_end`` promotes an env when ``get_reward() > 1 - 1e-3``.
PASS_THRESHOLD = 1.0 - 1e-3

#: Only env 0 is read (the replay driver runs a single env).
ENV_IDX = 0

_MAX_COMPONENT_CHECKS = 16


def pass_threshold():
    """The predicate threshold used by ``eval_env.is_episode_end``."""
    return PASS_THRESHOLD


def _num_envs(env):
    try:
        return int(env.num_envs)
    except AttributeError:
        return len(getattr(env, "success", [None]))


def _check_name(check):
    """Human/machine readable name of a registered ``(predicate, kwargs)`` check."""
    if isinstance(check, tuple) and len(check) == 2:
        name, func_args = check
        args = {k: v for k, v in dict(func_args or {}).items() if k != "env_idx"}
        return {"predicate": str(name), "args": args}
    if isinstance(check, list):
        return [_check_name(c) for c in check]
    return {"predicate": repr(check)}


def _registrations(env):
    """How many predicate groups are registered for env 0 (instrument self-check)."""
    rm = env.reward_manager
    idx = ENV_IDX
    return {
        "check": len(rm.check_list[idx]),
        "final_check": len(rm.final_check_list[idx]),
        "query": len(rm.query_list[idx]),
        "trigger_check": len(rm.trigger_check_list[idx]),
        "trigger_query": len(rm.trigger_query_list[idx]),
    }


def arm(env, env_idx=ENV_IDX):
    """Register the task's verdict predicates (``env.run_reward()``).

    Must be called after ``env.reset()`` (reset clears the reward manager) and
    before the actions that should count.  Returns a small record that is also
    stashed on the env as ``env._real_verdict_arm``.
    """
    if not hasattr(env, "run_reward"):
        raise RuntimeError(
            "env has no run_reward(): cannot arm the task verdict; "
            "this env cannot report a real verdict")
    previous = getattr(env, "_real_verdict_arm", None)
    env.run_reward()
    record = {
        "armed": True,
        "source": "env.run_reward()",
        "env_idx": env_idx,
        "num_envs": _num_envs(env),
        "registered": _registrations(env),
        "arm_calls": int((previous or {}).get("arm_calls", 0)) + 1,
    }
    if record["arm_calls"] > 1:
        # Harmless for the predicates we use (they are idempotent under the
        # reward manager: duplicates are popped in the same step), but it makes
        # the registration counts meaningless, so say it out loud.
        record["warning"] = "run_reward() armed more than once on this env"
        print(f"[verdict] WARNING: {record['warning']}", flush=True)
    env._real_verdict_arm = record
    print(f"[verdict] armed {json.dumps(record['registered'])}", flush=True)
    return record


def _predicate_name(item):
    """Name of a described check; ``item`` is ``{"check": name|list, ...}``."""
    chk = item.get("check") if isinstance(item, dict) else item
    if isinstance(chk, dict):
        return chk.get("predicate")
    if isinstance(chk, list):
        return [_predicate_name({"check": c}) for c in chk]
    return repr(chk)


def _safe_check_once(rm, check, env_idx):
    try:
        return bool(rm.check_once(check, env_idx)), None
    except Exception as exc:  # noqa: BLE001 - attribution must never mask the verdict
        return None, f"{type(exc).__name__}: {exc}"


def _describe(check_list, rm, env_idx):
    """Name + current value of every check in a registered check-list."""
    out = []
    for check in list(check_list)[:_MAX_COMPONENT_CHECKS]:
        ok, err = _safe_check_once(rm, check, env_idx)
        # ``check`` may itself be a nested list (a check group, e.g. fold's
        # trigger_query), so keep the name under a key rather than merging it in.
        item = {"check": _check_name(check), "ok_now": ok}
        if err:
            item["error"] = err
        out.append(item)
    return out


def _describe_registered(env, env_idx=ENV_IDX):
    """Snapshot of the pending predicates + their values right now (pre-get_reward)."""
    rm = env.reward_manager
    idx = env_idx
    snap = {
        "check": [{"checks": _describe(group, rm, idx)}
                  for group in list(rm.check_list[idx])[:_MAX_COMPONENT_CHECKS]],
        "final_check": [{"checks": _describe(group, rm, idx)}
                        for group in list(rm.final_check_list[idx])[:_MAX_COMPONENT_CHECKS]],
        "trigger_check": [], "query": [], "trigger_query": [],
    }
    for condition, checks, mode, _pre in list(rm.trigger_check_list[idx])[:_MAX_COMPONENT_CHECKS]:
        snap["trigger_check"].append({
            "trigger_mode": mode,
            "condition": _describe(condition, rm, idx),
            "checks": _describe(checks, rm, idx),
        })
    for checks, aim, current in list(rm.query_list[idx])[:_MAX_COMPONENT_CHECKS]:
        snap["query"].append({"checks": _describe(checks, rm, idx),
                              "aim": aim, "current": current})
    for condition, checks, mode, _pre, aim, current in list(
            rm.trigger_query_list[idx])[:_MAX_COMPONENT_CHECKS]:
        snap["trigger_query"].append({"trigger_mode": mode,
                                      "checks": _describe(checks, rm, idx),
                                      "aim": aim, "current": current})
    return snap


def _attribute(snap, env_failed, late_final_pending):
    """Best-effort failure reason from the pending-predicate snapshot."""
    # 1. An env failure condition fired: reward is forced to 0 regardless.
    if env_failed:
        return "failure_condition", {
            "detail": "a failure condition set env.success[0]=False; the marking "
                      "site does not record which condition fired",
        }
    # 2. A trigger-based predicate never became true at a qualifying moment.
    for entry in snap["trigger_check"]:
        failing = [c for c in entry["checks"] if c.get("ok_now") is False]
        if failing:
            cond_now = all(c.get("ok_now") is True for c in entry["condition"])
            return "trigger_predicate_unmet", {
                "detail": "the trigger never saw all predicates satisfied "
                          "(edge-triggered, popped on success); current values below",
                "failing_predicates": [_predicate_name(c) for c in failing],
                "trigger_condition_holds_now": cond_now,
            }
    # 3. A final predicate is still unsatisfied.
    for group in snap["final_check"]:
        failing = [c for c in group["checks"] if c.get("ok_now") is False]
        if failing:
            return "final_predicate_unmet", {
                "failing_predicates": [_predicate_name(c) for c in failing]}
    # 4. A plain check group (rigid tasks) is still unsatisfied.
    for group in snap["check"]:
        failing = [c for c in group["checks"] if c.get("ok_now") is False]
        if failing:
            return "check_predicate_unmet", {
                "failing_predicates": [_predicate_name(c) for c in failing]}
    # 5. A counted query does not match its target.
    for query in snap["query"]:
        if query["current"] != query["aim"]:
            return "query_count_mismatch", {
                "aim": query["aim"], "current": query["current"]}
    for tquery in snap["trigger_query"]:
        if tquery["current"] != tquery["aim"]:
            return "trigger_query_count_mismatch", {
                "aim": tquery["aim"], "current": tquery["current"]}
    if late_final_pending:
        return "final_check_still_pending", {
            "detail": "final checks remain registered after get_reward(final_check=True)"}
    return "unattributed", {
        "detail": "reward was 0 but every registered predicate now evaluates true; "
                  "likely a trigger whose qualifying moment has passed",
    }


def read(env, env_idx=ENV_IDX):
    """Read the real verdict.  Call once, after the last action of the episode.

    Returns ``{reward, verdict, source, env_idx, num_envs, reason, components,
    env_success_flag}``.  ``source`` states exactly which call produced the
    number; ``reason``/``components`` are only filled on a fail.
    """
    rm = getattr(env, "reward_manager", None)
    record = {
        "source": "env.reward_manager.get_reward(final_check=True)[0]",
        "pass_threshold": PASS_THRESHOLD,
        "env_idx": env_idx,
        "num_envs": _num_envs(env),
        "armed": getattr(env, "_real_verdict_arm", None),
        "env_success_flag_before": bool(getattr(env, "success", [True])[env_idx]),
        "take_action_cnt": (int(env.take_action_cnt[env_idx])
                            if getattr(env, "take_action_cnt", None) else None),
    }
    if rm is None:
        record.update({"reward": None, "verdict": "error",
                       "reason": "no_reward_manager",
                       "detail": "env.reward_manager is missing"})
        return record

    snap = _describe_registered(env, env_idx)
    try:
        rewards = rm.get_reward(final_check=True)
        record["raw_rewards"] = [float(v) for v in rewards]
        record["reward"] = float(rewards[env_idx])
        record["verdict"] = ("pass" if record["reward"] > PASS_THRESHOLD else "fail")
    except Exception as exc:  # noqa: BLE001
        record.update({"reward": None, "verdict": "error",
                       "reason": "get_reward_raised",
                       "detail": f"{type(exc).__name__}: {exc}"})
        return record

    record["env_success_flag_after"] = bool(env.success[env_idx])
    record["registrations_after"] = _registrations(env)
    if record["verdict"] == "fail":
        try:
            reason, detail = _attribute(
                snap,
                env_failed=not record["env_success_flag_after"],
                late_final_pending=record["registrations_after"]["final_check"] > 0,
            )
        except Exception as exc:  # noqa: BLE001 - attribution must never mask the verdict
            reason, detail = "attribution_error", f"{type(exc).__name__}: {exc}"
        record["reason"] = reason
        record["reason_detail"] = detail
        record["components"] = snap
    else:
        record["reason"] = None
    return record


def write(path, record):
    """Write a verdict record as JSON (atomically), for evidence."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fd:
        json.dump(record, fd, indent=2, default=str)
        fd.write("\n")
    import os
    os.replace(tmp, path)


def summary(record):
    """One-line human form, for logs."""
    return (f"real_verdict={record.get('verdict')} "
            f"reward={record.get('reward')} "
            f"success_flag={record.get('env_success_flag_after')} "
            f"reason={record.get('reason')}")
