import argparse
import json
import os
import time

import joblib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier
from torchvision import datasets

from common.data import load_data, make_transforms, set_seed, split_data
from common.models import make_teacher

DEPTHS = (8, 12, 16, 20)
TAUS = (0.80, 0.90, 0.95)


def make_query_images(root="data", limit=0):
    train_tf, test_tf = make_transforms()
    plain = datasets.CIFAR10(root, train=True, download=True, transform=test_tf)
    augmented = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    train_idx, _ = split_data(plain.targets)
    if limit:
        train_idx = train_idx[:limit]

    originals = torch.stack([plain[i][0] for i in train_idx])
    set_seed()
    changed = torch.stack([augmented[i][0] for i in train_idx])
    return torch.cat([originals, changed])


class TeacherWithFeatures(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        net = self.net
        x = net.relu(net.bn1(net.conv1(x)))
        x = net.layer1(x)
        f2 = net.layer2(x)
        f3 = net.layer3(f2)
        out = net.layer4(f3)
        logits = net.fc(torch.flatten(net.avgpool(out), 1))
        return logits, self.pool(f2).flatten(1), self.pool(f3).flatten(1)


@torch.no_grad()
def label_with_teacher(net, images, device, batch=500):
    model = TeacherWithFeatures(net).to(device).eval()
    labels, feats2, feats3 = [], [], []
    for start in range(0, len(images), batch):
        x = images[start:start + batch].to(device)
        logits, f2, f3 = model(x)
        labels.append(logits.argmax(dim=1).cpu())
        feats2.append(f2.cpu())
        feats3.append(f3.cpu())
    return (torch.cat(labels).numpy(),
            torch.cat(feats2).numpy(),
            torch.cat(feats3).numpy())


def tree_inputs(images, feats2, feats3):
    return {"T1": images.reshape(len(images), -1).numpy(), "T2": feats2, "T3": feats3}


def fidelity(tree_pred, teacher_pred):
    return float((np.asarray(tree_pred) == np.asarray(teacher_pred)).mean())


def cascade_route(tree_proba, tree_classes, fallback_pred, tau):
    confidence = tree_proba.max(axis=1)
    tree_pred = tree_classes[tree_proba.argmax(axis=1)]
    use_tree = confidence >= tau
    final = np.where(use_tree, tree_pred, fallback_pred)
    return final, use_tree


def stack_dataset(dataset):
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    return images, labels


def train_stage(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)

    net = make_teacher()
    net.load_state_dict(torch.load(args.teacher, map_location="cpu"))
    net.to(device).eval()

    start = time.time()
    query = make_query_images(limit=args.limit)
    q_labels, q2, q3 = label_with_teacher(net, query, device)
    print("query set:", len(query), "built and labelled in", round(time.time() - start), "s")
    X_query = tree_inputs(query, q2, q3)

    _, val_set, _, test_set = load_data()
    sets = {}
    for name, dataset in (("val", val_set), ("test", test_set)):
        images, true_labels = stack_dataset(dataset)
        t_labels, f2, f3 = label_with_teacher(net, images, device)
        sets[name] = (tree_inputs(images, f2, f3), true_labels, t_labels)

    results = {}
    for name in ("T1", "T2", "T3"):
        results[name] = {}
        for depth in DEPTHS:
            tree = DecisionTreeClassifier(
                criterion="gini", min_samples_leaf=5, random_state=42, max_depth=depth)
            t0 = time.time()
            tree.fit(X_query[name], q_labels)
            fit_s = time.time() - t0

            row = {"leaves": int(tree.get_n_leaves()), "fit_time_s": fit_s}
            for split in ("val", "test"):
                X, true_labels, t_labels = sets[split]
                pred = tree.predict(X[name])
                row[f"{split}_acc"] = float((pred == true_labels).mean() * 100)
                row[f"{split}_fidelity"] = fidelity(pred, t_labels) * 100

            path = os.path.join(args.out_dir, f"tree_{name}_d{depth}.joblib")
            joblib.dump(tree, path)
            row["size_mb"] = os.path.getsize(path) / 1e6
            results[name][str(depth)] = row
            print(name, depth, {k: round(v, 3) for k, v in row.items()}, flush=True)

    with open(os.path.join(args.out_dir, "trees_log.json"), "w") as f:
        json.dump(results, f, indent=2)


def best_depth(results, name):
    rows = results[name]
    return max(rows, key=lambda d: rows[d]["val_acc"])


def cascade_stage(args):
    with open(os.path.join(args.out_dir, "trees_log.json")) as f:
        results = json.load(f)
    depth = best_depth(results, "T1")
    tree = joblib.load(os.path.join(args.out_dir, f"tree_T1_d{depth}.joblib"))
    print("best T1 depth (by validation accuracy):", depth)

    _, _, _, test_set = load_data()
    images, true_labels = stack_dataset(test_set)
    X = images.reshape(len(images), -1).numpy()

    sess = ort.InferenceSession(args.v5, providers=["CPUExecutionProvider"])
    v5_pred = np.concatenate([
        sess.run(None, {"input": images[i:i + 500].numpy()})[0].argmax(axis=1)
        for i in range(0, len(images), 500)])
    proba = tree.predict_proba(X)

    out = {"best_depth": int(depth),
           "v5_acc": float((v5_pred == true_labels).mean() * 100)}
    for tau in TAUS:
        final, use_tree = cascade_route(proba, tree.classes_, v5_pred, tau)
        out[str(tau)] = {"acc": float((final == true_labels).mean() * 100),
                         "tree_share": float(use_tree.mean())}
        print(tau, out[str(tau)])
    with open(os.path.join(args.out_dir, "cascade_log.json"), "w") as f:
        json.dump(out, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "cascade"], default="train")
    parser.add_argument("--teacher", default="models/teacher.pt")
    parser.add_argument("--v5", default="models/v5_int8.onnx")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "train":
        train_stage(args)
    else:
        cascade_stage(args)


if __name__ == "__main__":
    main()