import argparse
import json
import os
import time

import torch
import torch.nn as nn

from common.data import make_loaders, set_seed
from common.models import make_teacher, accuracy

def main():  # defining parameters for teacher training
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="models/teacher.pt")
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    #diving loader function, data and loss function for teacher
    train_loader, val_loader, test_loader = make_loaders(128, workers=args.workers)
    net = make_teacher().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=0.0)

    log = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        net.train()
        loss_sum, steps = 0.0, 0
        for counter, (value, buffer) in enumerate(train_loader):
            if args.max_batches and counter >= args.max_batches:
                break
            value, buffer = value.to(device), buffer.to(device)
            opt.zero_grad() # delete prevous gradients
            loss = loss_fn(net(value), buffer)
            loss.backward()    #training new gradients
            opt.step()  #update new gradients
            loss_sum += loss.item()
            steps += 1
        sched.step()
        val_acc = accuracy(net, val_loader, device)
        log.append({"epoch": epoch + 1, "train_loss": loss_sum / steps, "val_acc": val_acc})
        print(log[-1])

    test_acc = accuracy(net, test_loader, device)
    train_time = time.perf_counter() - start
    print("test acc:", test_acc, "train time (s):", train_time)
# saving models logs 
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(net.state_dict(), args.out)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump({"test_acc": test_acc, "train_time_s": train_time, "history": log}, f)

if __name__ == "__main__":
    main()