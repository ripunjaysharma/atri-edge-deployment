import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort

MEAN = np.array((0.4914, 0.4822, 0.4465), dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array((0.2470, 0.2435, 0.2616), dtype=np.float32).reshape(1, 3, 1, 1)

ONNX_FILES = {
    "V0": "v0_teacher_fp32.onnx",
    "V1": "v1_teacher_int8.onnx",
    "V2": "v2_student_fp32.onnx",
    "V3": "v3_student_fp32.onnx",
    "V4": "v4_pruned_fp32.onnx",
    "V5": "v5_int8.onnx",
}
PREFIX_FILES = {"T2": "teacher_prefix_l2.onnx", "T3": "teacher_prefix_l3.onnx"}
VARIANTS = list(ONNX_FILES) + ["T1", "T2", "T3", "C1-0.80", "C1-0.90", "C1-0.95"]


def open_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

# standardization and normalizaton
def preprocess(image):
    """One (32, 32, 3) uint8 image -> (1, 3, 32, 32) normalised float32."""
    x = image[None].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return (x - MEAN) / STD


def load_tree(models, name, depth=None):
    import joblib  # imported here so ONNX variants are not charged for sklearn

    if depth is None:
        # no depth asked for: use the one with the best validation accuracy
        with open(os.path.join(models, "trees_log.json")) as f:
            rows = json.load(f)[name]
        depth = max(rows, key=lambda d: rows[d]["val_acc"])
    path = os.path.join(models, f"tree_{name}_d{depth}.joblib")
    return joblib.load(path), path, int(depth)


def build_predictor(variant, models, depth=None):
    """Return (predict(x) -> (class, confidence), list of model files, extra info)."""
    if variant in ONNX_FILES:
        path = os.path.join(models, ONNX_FILES[variant])
        sess = open_session(path)

        def predict(x):
            logits = sess.run(None, {"input": x})[0][0]
            p = np.exp(logits - logits.max())
            p /= p.sum()
            best = int(p.argmax())
            return best, float(p[best])

        return predict, [path], {}

    if variant in ("T1", "T2", "T3"):
        tree, tree_path, depth = load_tree(models, variant, depth)
        files = [tree_path]
        prefix = None
        if variant in PREFIX_FILES:
            prefix_path = os.path.join(models, PREFIX_FILES[variant])
            prefix = open_session(prefix_path)
            files.append(prefix_path)

        def predict(x):
            if prefix is None:
                features = x.reshape(1, -1)
            else:
                features = prefix.run(None, {"input": x})[0]
            proba = tree.predict_proba(features)[0]
            best = int(proba.argmax())
            return int(tree.classes_[best]), float(proba[best])

        return predict, files, {"depth": depth}

    tau = float(variant.split("-")[1])
    tree_predict, tree_files, info = build_predictor("T1", models)
    net_predict, net_files, _ = build_predictor("V5", models)
    used_tree = []

    def predict(x):
        label, confidence = tree_predict(x)
        if confidence >= tau:
            used_tree.append(1)
            return label, confidence
        used_tree.append(0)
        return net_predict(x)

    info.update({"tau": tau, "used_tree": used_tree})
    return predict, tree_files + net_files, info


def peak_memory_mb():
    """Peak memory of this container, read from the cgroup (None outside Linux)."""
    for path in ("/sys/fs/cgroup/memory.peak",
                 "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        if os.path.exists(path):
            with open(path) as f:
                return int(f.read()) / (1024 * 1024)
    return None


def time_calls(predict, images, warmup=100, timed=1000):
    for i in range(warmup):
        predict(preprocess(images[i]))
    times = []
    for i in range(timed):
        x = preprocess(images[i])          # not timed: only the model call counts
        start = time.perf_counter()
        predict(x)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--depth", type=int, choices=[8, 12, 16, 20],
                        help="tree depth for T1/T2/T3 (default: best on validation)")
    parser.add_argument("--models", default="/models" if os.path.isdir("/models") else "models")
    args = parser.parse_args()

    data = np.load(os.path.join(args.models, "test_images.npz"))
    images, labels, teacher_pred = data["images"], data["labels"], data["teacher_pred"]

    predict, files, info = build_predictor(args.variant, args.models, args.depth)
    used_tree = info.pop("used_tree", None)

    p50, p95 = time_calls(predict, images)

    if used_tree is not None:
        used_tree.clear()
    preds = np.array([predict(preprocess(image))[0] for image in images])

    result = {
        "variant": args.variant,
        "acc": float((preds == labels).mean() * 100),
        "fidelity": float((preds == teacher_pred).mean()),
        "size_mb": sum(os.path.getsize(p) for p in files) / 1e6,
        "p50_ms": p50,
        "p95_ms": p95,
        "peak_mem_mb": peak_memory_mb(),
    }
    if used_tree is not None:
        result["tree_share"] = float(np.mean(used_tree))
    result.update(info)

    out_dir = os.path.join(args.models, "results")
    os.makedirs(out_dir, exist_ok=True)
    name = args.variant if args.depth is None else f"{args.variant}_d{args.depth}"
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()