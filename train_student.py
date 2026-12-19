import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from data import make_loaders, set_seed
from models import accuracy, count_params, make_student, make_teacher
from optim import NAdam, SGD, Adam, cosine_lr

WEIGHT_DECAY = 5e-4

OPTIMIZERS = {
    "sgd": (SGD, dict(lr=0.05, momentum=0.9)),
    "adam": (Adam, dict(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)),
    "nadam": (NAdam, dict(lr=2e-3, beta1=0.9, beta2=0.999, eps=1e-8)),
}

def kd_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.9):
    log_p_student = F.log_softmax(student_logits / T, dim=1)
    log_p_teacher = F.log_softmax(teacher_logits / T, dim=1)
    kl = (log_p_teacher.exp() * (log_p_teacher - log_p_student)).sum(dim=1).mean()
    ce = F.cross_entropy(student_logits, labels)
    return alpha * T * T * kl + (1 - alpha) * ce

def fit(net, train_loader, val_loader, opt, base_lr, epochs, device,
        teacher=None, max_batches=0):
    history = []
    best_val, best_epoch = 0.0, 0
    for epoch in range(epochs):
        opt.lr = cosine_lr(base_lr, epoch, epochs)
        net.train()
        total, count = 0.0, 0
        for b, (item, result) in enumerate(train_loader):
            if max_batches and b >= max_batches:
                break
            item, result = item.to(device), result.to(device)
            out = net(item)
            if teacher is None:
                loss = F.cross_entropy(out, result)
            else:
                with torch.no_grad():
                    t_out = teacher(item)
                loss = kd_loss(out, t_out, result)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            count += 1
        val_acc = accuracy(net, val_loader, device)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch + 1
        history.append({"epoch": epoch + 1, "lr": opt.lr,
                        "train_loss": total / count, "val_acc": val_acc})
        print(history[-1], flush=True)
    return history, best_val, best_epoch

def load_frozen_teacher(path, device):
    teacher = make_teacher()
    teacher.load_state_dict(torch.load(path, map_location=device))
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optim", default="sgd", choices=list(OPTIMIZERS))
    parser.add_argument("--kd", action="store_true")
    parser.add_argument("--teacher", default="models/teacher.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="models/student.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    set_seed()
    train_loader, val_loader, test_loader = make_loaders(128, workers=args.workers)
    net = make_student().to(device)
    teacher = load_frozen_teacher(args.teacher, device) if args.kd else None

    opt_class, settings = OPTIMIZERS[args.optim]
    opt = opt_class(net.parameters(), weight_decay=WEIGHT_DECAY, **settings)

    start = time.time()
    history, best_val, best_epoch = fit(
        net, train_loader, val_loader, opt, settings["lr"], args.epochs, device,
        teacher=teacher, max_batches=args.max_batches)
    train_time = time.time() - start

    test_acc = accuracy(net, test_loader, device)
    print("test acc:", test_acc, "best value:", best_val, "at epoch", best_epoch,
          "train time (s):", train_time)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(net.state_dict(), args.out)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump({"optimizer": args.optim, "kd": args.kd,
                   "params": count_params(net), "test_acc": test_acc,
                   "best_val_acc": best_val, "best_epoch": best_epoch,
                   "train_time_s": train_time, "history": history}, f, indent=2)

if __name__ == "__main__":
    main()