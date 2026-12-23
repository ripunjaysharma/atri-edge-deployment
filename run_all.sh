#!/usr/bin/env bash
# Reproduces every number in the README, from training to metrics.json.
#
#   bash run_all.sh                 full run (training needs a GPU, about 1.5 hours on a T4)
#   SKIP_TRAINING=1 bash run_all.sh reuse the files already in models/ and redo only the
#                                   benchmark, stress test, plots, tests and metrics
#   DRY_RUN=1 bash run_all.sh       only print the commands
#
# Needs Docker. Run it from the repo root, inside the virtual environment.
set -euo pipefail

run() {
    echo
    echo ">>> $*"
    if [ "${DRY_RUN:-0}" != "1" ]; then
        "$@"
    fi
}

MODELS="$(pwd)/models"
BENCH=(--rm --memory=512m --memory-swap=512m --cpus=1 -v "${MODELS}:/models" atri-edge:latest python bench.py)

if [ "${SKIP_TRAINING:-0}" != "1" ]; then
    # Part 1: teacher, optimizers, students, pruning, INT8
    run python train_teacher.py
    run python -m tools.check_optim
    run python train_student.py --optim sgd --out models/v2_student.pt
    run python train_student.py --optim adam --out models/o2_adam.pt
    run python train_student.py --optim nadam --out models/o3_nadam.pt
    run python train_student.py --optim sgd --kd --out models/v3_student.pt
    run python prune.py
    run python export.py
    run python export.py --extras
    run python quantize.py
    # Part 2: decision trees and the cascade
    run python tree_mimic.py --stage train
    run python tree_mimic.py --stage cascade
fi

# test images for the container (uint8 pixels, labels, teacher predictions)
run python -m tools.make_test_npz

# Part 3: the image
run docker build -t atri-edge:latest .

# The first container after a pause reads its libraries from disk and the cgroup
# counter charges that to it (V5 read 138 MB cold against 59 MB warm). Every
# benchmark is therefore run twice, and the second run, which overwrites the
# first one's result file, is the one that is kept.
bench() {
    run docker run "${BENCH[@]}" "$@"
    run docker run "${BENCH[@]}" "$@"
}

for v in V0 V1 V2 V3 V4 V5 C1-0.80 C1-0.90 C1-0.95; do
    bench --variant "$v"
done
for t in T1 T2 T3; do
    for d in 8 12 16 20; do
        bench --variant "$t" --depth "$d"
    done
done
# the table rows for T1, T2 and T3 use the depth with the best validation accuracy
for t in T1 T2 T3; do
    bench --variant "$t"
done

run docker images atri-edge:latest
run python stress.py

run python -m tools.plots
run python -m pytest -q
run python -m tools.make_metrics
