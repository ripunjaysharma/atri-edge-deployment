#!/usr/bin/env bash
# Stretch goal: compile the best T1 tree to plain C and compare it with the sklearn version.
# Run from the repo root, inside the virtual environment, after the models exist.
# The C code is built and timed in a python:3.11-slim container with the same limits as the
# other benchmarks (512 MB, one CPU); gcc is installed inside the container.
set -euo pipefail

python stretch/tree_to_c.py --out-dir stretch/build

docker run --rm --memory=512m --memory-swap=512m --cpus=1 \
    -v "$(pwd)/stretch:/work" -w /work python:3.11-slim bash -c '
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > /dev/null
apt-get install -y -qq gcc libc6-dev > /dev/null
gcc -O2 -c build/tree_t1.c -o build/tree_t1.o
gcc -O2 bench_tree.c build/tree_t1.o -o build/bench_tree
strip build/bench_tree
echo "tree object, .text bytes:   $(size build/tree_t1.o | awk "NR==2 {print \$1}")"
echo "executable (stripped), bytes: $(stat -c %s build/bench_tree)"
./build/bench_tree build/features.bin build/sklearn_pred.bin
' | tee stretch/tree_to_c_results.txt
