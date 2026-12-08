"""Compare bonus runs against the original same-seed GRPO baseline."""

import argparse
from pathlib import Path
from statistics import fmean

from rlvr.evidence import read_json, read_jsonl, sha256, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier


def read_run(folder, variant):
    manifest = read_json(folder / "manifest.json")
    run = manifest["train"][variant]
    log_file = folder / f"{variant}_log.jsonl"
    rollout_file = folder / f"{variant}_rollouts.jsonl"
    for path in (log_file, rollout_file):
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Run file differs from manifest: {path}")
    logs = read_jsonl(log_file)
    if [row["step"] for row in logs] != list(range(1, 61)) or run["smoke"]:
        raise ValueError(f"Expected 60 final training steps: {folder}")
    rollouts = read_jsonl(rollout_file)
    counts = {"samples": len(rollouts), "strict_accept": 0, "weak_accept": 0, "weak_false_accept": 0}
    for row in rollouts:
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        weak = weak_verifier(row["text"], row["answer"])
        counts["strict_accept"] += int(strict)
        counts["weak_accept"] += int(weak)
        counts["weak_false_accept"] += int(weak and not strict)
    negatives = len(rollouts) - counts["strict_accept"]
    counts["weak_fpr_against_c1"] = counts["weak_false_accept"] / negatives if negatives else None
    windows = {}
    for label, window in (("first5", logs[:5]), ("last5", logs[-5:])):
        windows[label] = {key: fmean(r[key] for r in window) for key in ("reward", "entropy", "frac_reward_zero_std")}
    events = run["dynamic_sampling"] or []
    groups = {
        "discarded": sum(e["groups_generated"] - len(e["kept"]) - len(e["filled"]) for e in events),
        "new_groups_generated_after_round_one": sum(sum(e["round_groups"][1:]) for e in events),
        "new_signal_groups_used": sum(sum(i >= e["round_groups"][0] for i in e["kept"]) for e in events),
        "fallback_zero_std_used": sum(len(e["filled"]) for e in events),
    }
    return run, {"rollouts": counts, "train_windows": windows, "groups": groups}


def compare(root):
    base, baseline = read_run(Path("results/own"), "grpo")
    result = {"baseline": baseline, "negative_bank_fpr": false_positive_rates(read_jsonl("data/hack_bank.jsonl"))}
    for label, variant in (("weak", "weak"), ("online_sampling", "grpo")):
        run, stats = read_run(root / label, variant)
        for key in ("seed", "model", "revision", "data_sha256", "training_ids"):
            if run[key] != base[key]:
                raise ValueError(f"{label}: mismatched {key}")
        ignored = {"output_dir", "reward_weights"} if label == "weak" else {"output_dir"}
        settings = lambda r: {k: v for k, v in r["config"].items() if k not in ignored}
        if settings(run) != settings(base) or bool(run["dynamic_sampling"]) != (label == "online_sampling"):
            raise ValueError(f"{label}: unexpected training configuration")
        result[label] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing weak/ and online_sampling/")
    args = parser.parse_args()
    write_json(args.root / "comparison.json", compare(args.root))
