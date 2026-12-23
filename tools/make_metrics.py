import json
import os

from tools.check_optim import run as optimizer_diff
from common.models import count_params, make_student, make_teacher
from optim import SGD, Adam, NAdam
import torch

MODELS = "models"
RESULTS = os.path.join(MODELS, "results")
DEPTHS = [8, 12, 16, 20]

# widths of the pruned student (V4 and V5), taken from prune.py
PRUNED_WIDTHS = (16, 16, 32, 32, 64, 64)

# which log file belongs to which optimizer row
OPTIMIZER_LOGS = {
    "O1": "v2_student_log.json",
    "O2": "o2_adam_log.json",
    "O3": "o3_nadam_log.json",
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def result(name):
    return load_json(os.path.join(RESULTS, f"{name}.json"))


def variant_params():
    teacher = count_params(make_teacher())
    student = count_params(make_student())
    pruned = count_params(make_student(PRUNED_WIDTHS))
    # INT8 keeps the same number of weights, only their storage changes
    return {"V0": teacher, "V1": teacher, "V2": student, "V3": student, "V4": pruned, "V5": pruned}


def optimizer_checks():
    return {
        "O1": optimizer_diff(SGD, torch.optim.SGD, lr=0.05, momentum=0.9, weight_decay=5e-4),
        "O2": optimizer_diff(Adam, torch.optim.Adam, lr=1e-3, weight_decay=5e-4),
        "O3": optimizer_diff(NAdam, torch.optim.NAdam, lr=2e-3, weight_decay=5e-4),
    }


def main():
    params = variant_params()
    trees_log = load_json(os.path.join(MODELS, "trees_log.json"))
    diffs = optimizer_checks()

    metrics = {"teacher_test_acc": load_json(os.path.join(MODELS, "teacher_log.json"))["test_acc"]}

    metrics["variants"] = {}
    for name, count in params.items():
        r = result(name)
        metrics["variants"][name] = {
            "acc": r["acc"],
            "fidelity": r["fidelity"],
            "params": count,
            "size_mb": r["size_mb"],
            "p50_ms": r["p50_ms"],
            "p95_ms": r["p95_ms"],
            "peak_mem_mb": r["peak_mem_mb"],
        }

    metrics["trees"] = {}
    for tree in ("T1", "T2", "T3"):
        metrics["trees"][tree] = {}
        for depth in DEPTHS:
            r = result(f"{tree}_d{depth}")
            metrics["trees"][tree][str(depth)] = {
                "acc": r["acc"],
                "fidelity": r["fidelity"],
                "leaves": trees_log[tree][str(depth)]["leaves"],
                "size_mb": r["size_mb"],
                "p50_ms": r["p50_ms"],
                "p95_ms": r["p95_ms"],
                "peak_mem_mb": r["peak_mem_mb"],
            }

    metrics["optimizers"] = {}
    for name, log_file in OPTIMIZER_LOGS.items():
        log = load_json(os.path.join(MODELS, log_file))
        metrics["optimizers"][name] = {
            "test_acc": log["test_acc"],
            "best_val_acc": log["best_val_acc"],
            "best_epoch": log["best_epoch"],
            "train_time_s": log["train_time_s"],
            "max_diff_vs_torch": diffs[name],
        }

    metrics["cascade"] = {}
    for tau in ("0.80", "0.90", "0.95"):
        r = result(f"C1-{tau}")
        metrics["cascade"][tau] = {
            "acc": r["acc"],
            "tree_share": r["tree_share"],
            "p95_ms": r["p95_ms"],
        }

    stress = result("stress")
    metrics["stress"] = {}
    for name in ("V0", "V5"):
        s = stress[name]
        metrics["stress"][name] = {
            "seq_rps": s["seq_rps"],
            "conc4_rps": s["conc4_rps"],
            "p95_ms": s["p95_ms"],
            "peak_mem_mb": s["peak_mem_mb"],
            "oom_kills": s["oom_kills"],
        }

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("wrote metrics.json")


if __name__ == "__main__":
    main()
