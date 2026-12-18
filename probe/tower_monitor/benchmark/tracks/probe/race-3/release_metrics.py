#!/usr/bin/env python3
"""Review current branch, latency and readout evidence using release-denominator labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from opportunities import HERE, sha256_file, write_json


def rollout_deltas(receipts):
    result={}
    for report in receipts:
        key=report["development_cell"]["id"]
        entry=result.setdefault(key,{})
        for mode, branch in report["branches"].items():
            label=mode
            if label in entry:
                if entry[label]['source_audit_sha256']==branch['file_sha256']:
                    continue
                first=branch.get('first_changed')
                cut=f"E{first['E']}" if first else "replay"
                label=f"{mode}/{cut}/{branch['file_sha256'][:8]}"
                if label in entry:
                    continue
            reference=branch["comparison_to_source_prefix"]
            structure=branch["shared_observed_structure"]
            item={"mode":mode,"source_audit_sha256":branch["file_sha256"],
                  "exact_command_prefix":branch["command_prefix_equal_through"],"state_match":reference["strict_state_match"],
                  "real_terminal_verdict":branch["verdict"] if branch["environment_ended"] else None,
                  "verdict_at_observed_stop":branch["verdict"],"environment_ended":branch["environment_ended"],
                  "steps":branch["steps"],"loss_class":branch["loss_and_restoration"]["impact"],
                  "source_terminal_verdict":report["development_cell"]["verdict"],"policy_wall_ms":branch["rpc_wall_total_ms"],
                  "extra_shadow_calls":len(branch["shadow_queries"]),"executed_policy_calls":branch["drive"],
                  "relative_to_baseline":report.get("live_pairs",{}).get(mode),"code_gate_request_count":len(branch["code_gate"]["requested"]) if branch["code_gate"] else None}
            if branch["first_changed"]:
                item.update(first_changed=branch["first_changed"], first_joint_discontinuity_l2_rad=branch["joint_switch_delta_l2"])
            if structure:
                b,a=structure["archived"],structure["candidate"]
                item.update(share_controlled_through=structure["measured_through"],source_class=b["classification"],candidate_class=a["classification"],
                            protected_blocks=a["protected_blocks"],source_persistent_loss_steps=b.get("persistent_loss_steps_after_prefix"),
                            candidate_persistent_loss_steps=a.get("persistent_loss_steps_after_prefix"))
            entry[label]=item
    return result


def fractions(result):
    exact=[(key, mode, detail) for key,modes in result.items() for mode,detail in modes.items()
           if detail["state_match"] and detail.get("first_changed")]
    support=[(key, mode, detail) for key,mode,detail in exact if detail.get("protected_blocks")]
    positives=[(k,m,r) for k,m,r in support if r["source_persistent_loss_steps"]>0]
    successful_controls=[(k,m,r) for k,m,r in exact if r["source_terminal_verdict"]=="pass"]
    return {"verified_executed_variants":len(exact),"unique_source_layouts":len({k for k,_,_ in exact}),
            "protected_support_comparisons":len(support),"source_with_loss_paired_variants":len(positives),
            "source_with_loss_layouts":len({k for k,_,_ in positives}),
            "candidates_reducing_lost_steps":[[k,m,r["candidate_persistent_loss_steps"]] for k,m,r in positives if
                r["candidate_persistent_loss_steps"]<r["source_persistent_loss_steps"]],
            "candidates_preserving_protected_structure":[[k,m] for k,m,r in positives if r["candidate_class"]=="no_confirmed_loss"],
            "continuation_improved_terminal":[[k,m] for k,m,r in exact if r["source_terminal_verdict"]=="fail" and r["real_terminal_verdict"]=="pass"],
            "true_success_reference_variants":len(successful_controls),"true_success_reference_layouts":len({k for k,_,_ in successful_controls}),
            "true_success_reference_variants_with_natural_terminal":sum(r['environment_ended'] for _,_,r in successful_controls),
             "censored_before_natural_terminal":[[k,m] for k,m,r in exact if not r['environment_ended']],
             "terminal_regret_on_verified_pass":[[k,m] for k,m,r in successful_controls if r["real_terminal_verdict"]=="fail"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branches",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.output.resolve().is_relative_to(HERE):
        raise ValueError("Output must stay in the probe evidence folder")
    vals=[json.loads(x.read_text()) for x in a.branches]
    rollouts=rollout_deltas(vals)
    counts=fractions(rollouts)
    write_json(a.output,{"schema":"tower-race3-probe-release-metrics/v1","control_audit_sha256":{str(x):sha256_file(x) for x in a.branches},
        "paired_across_full_measurement":rollouts,"outcomes":counts,
        "scope":"shared recorded command prefixes, with accepted physical-state tolerances; report variant and unique source coverage",
        "switch_step":"first compared command actually changed, one-based", "timeouts":"retained via coverage outside paired numerators"})
    print(counts)


if __name__=="__main__":
    main()
