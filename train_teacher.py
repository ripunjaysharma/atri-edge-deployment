import argparse
import json
import os
import time

import torch
import torch.nn as nn

from data import get_loaders, seed_everything
from models import build_teacher, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="models/teacher.pt")
    args = parser.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_loader, val_loader, test_loader = get_loaders(128, num_workers=args.workers)
    model = build_teacher().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)

    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        running, n_batches = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if args.max_batches and i >= args.max_batches:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            n_batches += 1
        scheduler.step()
        val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": running / n_batches, "val_acc": val_acc})
        print(history[-1])

    test_acc = evaluate(model, test_loader, device)
    train_time = time.perf_counter() - start
    print("test acc:", test_acc, "train time (s):", train_time)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump({"test_acc": test_acc, "train_time_s": train_time, "history": history}, f)


if __name__ == "__main__":
    main()