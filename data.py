import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset  
from torchvision import datasets, transforms

SEED = 42
CALIB_SIZE = 512  
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_split_indices(targets, seed=SEED, val_per_class=500):
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)

    val_idx = []
    for c in range(10):
        class_idx = np.where(targets == c)[0]
        rng.shuffle(class_idx)
        val_idx.extend(class_idx[:val_per_class].tolist())

    val_idx = np.array(val_idx)
    rng.shuffle(val_idx)

    train_idx = np.setdiff1d(np.arange(len(targets)), val_idx)
    return train_idx, val_idx
def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_tf, eval_tf


def get_datasets(root="data"):
    train_tf, eval_tf = get_transforms()
    full_train = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    full_eval = datasets.CIFAR10(root, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(root, train=False, download=True, transform=eval_tf)

    train_idx, val_idx = make_split_indices(full_train.targets)
    train_set = Subset(full_train, train_idx.tolist())
    val_set = Subset(full_eval, val_idx.tolist())
    calib_set = Subset(full_eval, val_idx[:CALIB_SIZE].tolist())
    return train_set, val_set, calib_set, test_set


def get_loaders(batch_size=128, root="data", num_workers=0):
    train_set, val_set, _, test_set = get_datasets(root)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=g, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader