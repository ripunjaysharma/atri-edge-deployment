# Edge deployment under a memory budget

CIFAR-10 classifier compressed from a ResNet-18 teacher (11.2 M parameters, 44.7 MB) to a
0.077 MB INT8 student, then benchmarked and served from a Docker container limited to
512 MB of memory and one CPU. Everything below comes from the files in `models/results/`
and `metrics.json` produced by the scripts in this repo.

**Result in one line:** the best variant, V5, meets three of the four targets (p95 latency,
peak memory, file size) and misses the accuracy target by 6.90 points
(86.03 percent against 92.93, target at most 3.0).

| Target for the best variant | Required | V5 measured | Met |
|---|---|---|---|
| Accuracy drop against V0 | at most 3.0 points | 6.90 points | no |
| p95 latency, batch 1 | at most 2 ms | 1.24 ms | yes |
| Peak memory | at most 150 MB | 58.9 MB | yes |
| File size | at most 0.5 MB | 0.077 MB | yes |

## Results

Units: accuracy in percent; fidelity in percent (share of test images where the model agrees
with the teacher's prediction; `metrics.json` stores it as a fraction, as the schema shows); file
size in MB; latency in ms (batch 1, model call only, 100 warm-up and 1000 timed calls on test
images 0 to 999, one thread); peak memory in MB, read from the container's cgroup. Every row ran
in its own container with `--memory=512m --memory-swap=512m --cpus=1`. Test set: 10,000 images.

| Row | Accuracy (%) | Fidelity to teacher (%) | Params | File size (MB) | p50 (ms) | p95 (ms) | Peak memory (MB) | Finding |
|---|---|---|---|---|---|---|---|---|
| V0 | 92.93 | 100.00 | 11,173,962 | 44.686 | 24.19 | 26.70 | 174.6 | Teacher: the accuracy reference, but 44.7 MB and a 26.7 ms p95 are far over every budget. |
| V1 | 92.93 | 99.54 | 11,173,962 | 11.291 | 7.36 | 8.31 | 74.5 | ONNX Runtime INT8 keeps the accuracy (92.93) at a quarter of the size and 3x lower p95, but is still 22x over the size budget. |
| V2 | 88.63 | 89.59 | 288,746 | 1.156 | 1.55 | 1.85 | 62.4 | The small CNN trained on labels alone loses 4.30 points and meets the p95 target, but at 1.16 MB it is over the size budget. |
| V3 | 89.85 | 91.24 | 288,746 | 1.156 | 1.59 | 2.17 | 61.7 | Distillation adds 1.22 points over V2 at the same size; its p95 is 0.33 ms higher than V2's with the same architecture, which I put down to timing noise. |
| V4 | 86.02 | 87.54 | 72,954 | 0.294 | 0.45 | 0.57 | 59.1 | Pruning half the filters shrinks the model to 0.29 MB but costs 3.83 more points. |
| V5 | 86.03 | 87.52 | 72,954 | 0.077 | 1.09 | 1.24 | 58.9 | My INT8 conversion does not change accuracy (86.02 to 86.03) and gives 0.077 MB, but the model is 6.90 points below V0. |
| T1 (depth 8) | 29.99 | 30.18 | 255 leaves | 0.075 | 0.10 | 0.16 | 112.6 | A tree on raw pixels reaches only 29.99 percent, about three times chance level (10 percent), so raw pixels are the wrong input. |
| T2 (depth 12) | 53.09 | 53.66 | 2,576 leaves | 3.446 | 11.54 | 12.29 | 123.3 | Layer2 features lift it to 53.09, but the teacher prefix costs 11.5 ms and 2.7 MB. |
| T3 (depth 12) | 73.46 | 74.50 | 1,221 leaves | 11.451 | 17.09 | 17.88 | 142.9 | Layer3 features give 73.46, still 19.5 points under the teacher, at 17 ms and 11.5 MB. |
| C1 (tau 0.80) | 85.70 | 87.17 | n/a | 0.152 | 1.31 | 1.66 | 115.2 | The tree answers only 2.09 percent of images and accuracy drops 0.33 against V5 alone. |
| C1 (tau 0.90) | 86.01 | 87.50 | n/a | 0.152 | 1.32 | 1.67 | 115.1 | The tree answers 0.05 percent of images, so this is V5 with extra cost. |
| C1 (tau 0.95) | 86.02 | 87.51 | n/a | 0.152 | 1.32 | 1.68 | 114.8 | The tree answers 0.04 percent of images, so this is V5 with extra cost. |

Tree rows use the depth with the best validation accuracy. T2 and T3 include the teacher
prefix network (its ONNX file, latency and memory) as the task mentions. The C1 cascade uses
the T1 tree (depth 8) and falls back to V5 when the tree's confidence is below tau.

The accuracy-against-p95 plot, with the two targets drawn as dashed lines:

![Accuracy against p95 latency](plots/pareto.png)

### Trees at every depth

| Tree | Depth | Accuracy (%) | Fidelity (%) | Leaves | File size | p50 | p95 | Peak memory |
|---|---|---|---|---|---|---|---|---|
| T1 | 8 (best val) | 29.99 | 30.18 | 255 | 0.075 | 0.10 | 0.16 | 112.6 |
| T1 | 12 | 30.47 | 30.72 | 2,285 | 0.659 | 0.10 | 0.15 | 114.2 |
| T1 | 16 | 29.04 | 29.13 | 6,618 | 1.907 | 0.10 | 0.15 | 116.4 |
| T1 | 20 | 27.19 | 27.37 | 10,106 | 2.912 | 0.10 | 0.16 | 117.9 |
| T2 | 8 | 50.10 | 50.83 | 256 | 2.777 | 11.46 | 12.15 | 122.7 |
| T2 | 12 (best val) | 53.09 | 53.66 | 2,576 | 3.446 | 11.54 | 12.29 | 123.3 |
| T2 | 16 | 52.14 | 52.42 | 6,492 | 4.573 | 11.60 | 13.00 | 124.3 |
| T2 | 20 | 51.13 | 51.31 | 8,309 | 5.097 | 11.68 | 13.05 | 124.1 |
| T3 | 8 | 68.15 | 69.01 | 206 | 11.159 | 17.10 | 18.24 | 143.2 |
| T3 | 12 (best val) | 73.46 | 74.50 | 1,221 | 11.451 | 17.09 | 17.88 | 142.9 |
| T3 | 16 | 74.12 | 75.40 | 2,854 | 11.922 | 17.13 | 18.10 | 143.8 |
| T3 | 20 | 73.80 | 75.18 | 3,767 | 12.185 | 17.07 | 17.80 | 144.0 |

### Optimizers (student V2 recipe, 30 epochs, no distillation)

| Optimizer | Test accuracy | Best val accuracy | Best epoch | Train time (s) | Max difference to torch.optim after 10 steps |
|---|---|---|---|---|---|
| O1 SGD | 88.63 | 89.98 | 29 | 343 | 1.19e-07 |
| O2 Adam | 87.93 | 88.66 | 29 | 334 | 0.00e+00 |
| O3 NAdam | 88.53 | 89.56 | 30 | 335 | 0.00e+00 |

![Training loss and validation accuracy for the three optimizers](plots/optimizers.png)

### Stress test (10,000 requests, 512 MB, 1 CPU)

| | V0 | V5 |
|---|---|---|
| requests per second, 1 client | 36.4 | 248.3 |
| requests per second, 4 clients | 38.9 | 410.1 |
| p95 latency, 1 client (ms) | 29.9 | 5.0 |
| p95 latency, 4 clients (ms) | 109.6 | 11.0 |
| peak memory (MB) | 167.3 | 58.0 |
| OOM kills | 0 | 0 |
| failed requests | 0 | 0 |

p95 with 4 clients is higher for V0 because the single CPU queues the four clients' requests,
while throughput barely changes. The plot below is memory over time from `docker stats`
sampled every second, the dashed line marks the switch from 1 client to 4.

![Container memory during the stress test](plots/stress_memory.png)

Screen recording of the 4-client stress run with `docker stats` visible: https://drive.google.com/drive/folders/1azyqIwJ5vFlmQB495pqcXEdjorcfWZr0?usp=sharing

## Written answers

**Optimizers (at most 100 words).** SGD, Adam and NAdam end within 0.7 points of each other on test accuracy (88.63, 87.93, 88.53). Adam and NAdam optimizers lower the training loss faster in the first five epochs while the NAdam optimizer ends lowest. SGD's validation accuracy is noisier early but with the cosine schedule it finishes best. Training time is about the same for all three (334 to 343 s). The differences are small, so on this small CNN the choice of optimizer did not matter much. My versions match torch.optim within 1.2e-7 over 10 steps.

**Why trees fail on pixels and what T1, T2, T3 show (at most 150 words).** A tree can only ask whether one value is above a threshold.A single pixel says little about an object because the same class appears at different places also in different colours so T1 reaches 29.99 percent and gets worse with depth (27.19 at depth 20).The extra leaves probably memorise the teacher's labels on the 90,000 query images and do not generalise. Deeper teacher features have already pooled the evidence for each class, so simple thresholds work like T1 30, T2 53, T3 73 percent. The price is that the prefix network must run first, so T3 takes 17 ms and 11.5 MB. That is most of the teacher's cost for a much worse answer, and V5 beats every tree.

**What dominates memory (at most 150 words).** V0's file is 44.7 MB but its peak is 175 MB so the weights are only part of it. ONNX Runtime also needs buffers for the activations. V5's model is 0.077 MB still its peak is 59 MB which is almost entirely the Python interpreter, NumPy and ONNX Runtime. The cascade confirms that adding a scikit-learn tree (0.15 MB) lifts the peak from 59 to 115 MB, which points to the scikit-learn import (not profiled). Memory stayed flat when going from 1 to 4 clients (docker stats: V0 140 to 142 MiB, V5 51 to 52 MiB). Docker stats reads lower than the cgroup peak because it leaves out file cache. I did not profile inside the runtime.

## Why V5 misses the accuracy target

The loss comes in steps, and the first one alone uses the whole budget:

| Step | Accuracy | Change |
|---|---|---|
| V0 teacher | 92.93 | |
| V3 student with distillation | 89.85 | -3.08 |
| V4 pruned to 50 percent of filters and fine-tuned | 86.02 | -3.83 |
| V5 own INT8 | 86.03 | +0.01 |

The 288,746-parameter student alone is 3.08 points under the teacher, so the
3.0 point budget was already used up before pruning. Pruning then removed another
3.83 points and INT8 costed nothing. Meeting the accuracy target would
need a larger student or less pruning which would raise the file size heavily. I did not test a middle
setting, so I cannot say whether all four targets can be met together. V3 is the only student
within 3.1 points of the teacher, and it is 1.16 MB and 2.17 ms at p95. V5 ran slower than V4
despite being smaller (p95 1.24 against 0.57 ms). I did not profile why.


## Stretch goal (separate from the results above): tree to C

The best t1 tree (depth 8, 255 leaves) is turned into plain nested `if/else' C code by
`stretch/tree_to_c.py` and timed with `stretch/bench_tree.c`. The C code is built with
`gcc -O2` and run in a `python:3.11-slim` container with the same limits as the other
benchmarks (512 MB, one CPU). The same protocol as `bench.py` is used 100 warm-up calls,
then 1000 timed calls on test images 0 to 999, one image at a time. Reproduce with
`bash stretch/run_tree_to_c.sh`. the raw output is in `stretch/tree_to_c_results.txt`.

| | sklearn (T1 depth 8, from `bench.py`) | plain C |
|---|---|---|
| Predictions on 10,000 test images | accuracy 29.99 | identical to sklearn (0 differences) |
| Model size | 74,697 bytes (joblib file) | 7,435 bytes of machine code |
| Whole program size | Python, NumPy, scikit-learn and ONNX Runtime | 18,632 bytes (stripped test program) |
| p50 per call | 0.0999 ms | 0.000456 ms |
| p95 per call | 0.1554 ms | 0.000783 ms |
| Mean per call, looping over 1000 images | n/a | 0.000070 ms |

The C version is 219 times faster at p50 and 198 times faster at p95, and the model
is 10 times smaller. Caveatsare the sklearn number includes Python and `predict_proba`
(it also returns a confidence which the C function does not) one timer read costs about as much
as the tree itself, so the per-call C figures are an upper bound and the looped mean is the
better estimate .The repeated loop lets the CPU's branch predictor learn the 1000 images, so
the looped mean is optimistic. I did not measure peak memory for the C program.

## Setup

Python 3.11. Docker for Part 3.

```
python -m venv .venv
.venv\Scripts\activate            (Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install torch torchvision      (CPU build is enough; I used torch 2.16.0)
```

`requirements.txt` pins the versions the container uses. scikit-learn is pinned to 1.5.2
because the trees are pickled and the container runs that version.

## Reproduce every number

```
bash run_all.sh
```

`run_all.sh` runs the whole pipeline in order: teacher, optimizer check, students (V2, V3 and the
two optimizer runs), pruning (V4), exports, own INT8 (V5), tree distillation and cascade,
the test-image file, the Docker image, all benchmarks, the stress test, plots, tests and
`metrics.json`. Options: `SKIP_TRAINING=1` reuses the files in `models/`; `DRY_RUN=1` prints the
commands. Run it from the repo root inside the virtual environment. It is written for bash
(Linux, macOS, WSL or Git Bash).

Training needs a GPU: the teacher took 1449 s on a Kaggle T4. I trained the teacher, students,
pruned model and trees on Kaggle; the benchmarks and the stress test ran on a laptop. Trained weights are not in the repo (`models/` is git-ignored), so a full
reproduction retrains them. Training is seeded with 42, but GPU runs can differ slightly
between machines.

Tests (`python -m pytest -q`, 9 tests in 5 files): ONNX output matches PyTorch within 1e-4,
INT8 round-trip error is at most scale/2, the pruned net has fewer parameters, fidelity is
computed against the teacher's predictions and not the labels, and each optimizer matches
`torch.optim` within 1e-6 after 10 steps.

Serving one variant by hand:

```
docker build -t atri-edge:latest .
docker run -d --rm -p 8000:8000 -e VARIANT=V5 -v "$(pwd)/models:/models" atri-edge:latest
curl -X POST --data-binary @sample.png http://127.0.0.1:8000/predict
```

`POST /predict` takes the PNG bytes as the raw request body (no multipart form, to avoid an
extra dependency) and returns `variant`, `class_id`, `class_name`, `confidence` and `latency_ms`.

## Files

| File | Purpose |
|---|---|
| `train_teacher.py`, `train_student.py`, `prune.py` | training V0, V2/V3 and the optimizer runs, V4 |
| `optim.py`, `tools/check_optim.py` | my SGD, Adam, NAdam and the cosine schedule, and the check against torch |
| `export.py`, `quantize.py` | ONNX export and ONNX Runtime INT8 (V1), my own INT8 (V5) |
| `tree_mimic.py` | tree distillation (T1 to T3) and the cascade (C1) |
| `bench.py`, `serve.py`, `stress.py`, `Dockerfile` | Part 3 |
| `common/` (`data.py`, `models.py`) | shared code: data split and loaders, the teacher and student networks |
| `tools/` (`plots.py`, `make_metrics.py`, `make_test_npz.py`) | plots, `metrics.json`, test images for the container. Run as `python -m tools.plots` from the repo root |
| `tests/`, `run_all.sh` | tests and the full pipeline |
| `stretch/` | stretch goal: tree to C (`tree_to_c.py`, `bench_tree.c`, `run_tree_to_c.sh`, raw results) |

## Judgement calls and caveats

- Calibration images are the first 512 of the shuffled validation list. The train, validation
  and test split is seeded with 42.
- Reported test accuracy is from the final epoch. The best depth for each tree is chosen on
  validation accuracy not test accuracy (T3 depth 16 is 0.66 points better on test).
- Peak memory is read from the container's cgroup and includes file cache. The first container
  after a pause reads much higher because it loads libraries from disk (V5 read 138 MB cold
  against 59 MB warm; T1 depth 8 read 227 and 308 MB cold against 113 MB warm). I reran those
  cases and report the warm readings. `run_all.sh` runs each benchmark twice and keeps the second.
  I believe cache is the cause but did not prove it.
- The stress client writes the request headers and body in one call. Writing them separately
  added about 45 ms per request through Docker Desktop's port forwarding.
- In `metrics.json` fidelity and tree share are fractions and accuracy is in percent .The tables above show fidelity in percent.
- The INT8 teacher V1 has the same parameter count as V0; only the storage changes.
- One stretch goal was attempted (tree to C, below); the others were not.


## AI Assistance

Written and researched by Ripunjay Sharma