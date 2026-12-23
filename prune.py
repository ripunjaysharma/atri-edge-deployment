import argparse
import json
import os
import time

import torch
import torch.nn as nn

from common.data import make_loaders, set_seed
from common.models import accuracy, count_params, make_student
from optim import SGD
from train_student import WEIGHT_DECAY, fit, load_frozen_teacher

def pick_filters(conv, keep_ratio=0.5):
    l1 = conv.weight.detach().abs().sum(dim=(1, 2, 3))
    level = int(round(conv.out_channels * keep_ratio))
    keep = torch.topk(l1, level).indices.sort().values
    return keep

def prune_student(net, keep_ratio=0.5):
    convs = [maximum for maximum in net if isinstance(maximum, nn.Conv2d)]
    bns = [maximum for maximum in net if isinstance(maximum, nn.BatchNorm2d)]
    linear = net[-1]

    keeps = [pick_filters(c, keep_ratio) for c in convs]
    widths = tuple(len(level) for level in keeps)
    small = make_student(widths)

    new_convs = [maximum for maximum in small if isinstance(maximum, nn.Conv2d)]
    new_bns = [maximum for maximum in small if isinstance(maximum, nn.BatchNorm2d)]

    prev_keep = torch.arange(3)
    for idx in range(len(convs)):
        w = convs[idx].weight.data[keeps[idx]][:, prev_keep]
        new_convs[idx].weight.data.copy_(w)
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(new_bns[idx], name).data.copy_(getattr(bns[idx], name).data[keeps[idx]])
        prev_keep = keeps[idx]

    small[-1].weight.data.copy_(linear.weight.data[:, prev_keep])
    small[-1].bias.data.copy_(linear.bias.data)
    return small, widths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", default="models/v3_student.pt")
    parser.add_argument("--teacher", default="models/teacher.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="models/v4_pruned.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    set_seed()
    train_loader, val_loader, test_loader = make_loaders(128, workers=args.workers)

    big = make_student()
    big.load_state_dict(torch.load(args.student, map_location="cpu"))
    params_before = count_params(big)
    small, widths = prune_student(big)
    small.to(device)
    print("widths:", widths, "params:", params_before, "->", count_params(small))

    acc_before = accuracy(small, test_loader, device)
    print("test acc right after pruning (no fine-tune):", acc_before)

    teacher = load_frozen_teacher(args.teacher, device)
    opt = SGD(small.parameters(), lr=0.01, momentum=0.9, weight_decay=WEIGHT_DECAY)

    start = time.time()
    history, best_val, best_epoch = fit(
        small, train_loader, val_loader, opt, 0.01, args.epochs, device,
        teacher=teacher, max_batches=args.max_batches)
    train_time = time.time() - start

    test_acc = accuracy(small, test_loader, device)
    print("test acc after fine-tune:", test_acc, "train time (s):", train_time)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(small.state_dict(), args.out)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump({"widths": list(widths), "params_before": params_before,
                   "params_after": count_params(small),
                   "test_acc_before_finetune": acc_before, "test_acc": test_acc,
                   "best_val_acc": best_val, "best_epoch": best_epoch,
                   "train_time_s": train_time, "history": history}, f, indent=2)

if __name__ == "__main__":
    main()