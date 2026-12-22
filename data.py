import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


SEED = 42
CALIB_SIZE = 512
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# setting all the seeds global, local 
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

#early preprocessing of data
def split_data(labels, seed=SEED, per_class=500):
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)

    val_idx = []

    for c in range(10):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[:per_class].tolist())

    val_idx = np.array(val_idx)
    rng.shuffle(val_idx)

    train_idx = np.setdiff1d(np.arange(len(labels)), val_idx)

    return train_idx, val_idx


def make_transforms():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    return train_tf, test_tf

#making loader function
def load_data(root="data"):
    train_tf, test_tf = make_transforms()

    train_aug = datasets.CIFAR10(
        root,
        train=True,
        download=True,
        transform=train_tf,
    )

    train_plain = datasets.CIFAR10(
        root,
        train=True,
        download=True,
        transform=test_tf,
    )

    test_set = datasets.CIFAR10(
        root,
        train=False,
        download=True,
        transform=test_tf,
    )

    train_idx, val_idx = split_data(train_aug.targets)

    train_set = Subset(train_aug, train_idx.tolist())
    val_set = Subset(train_plain, val_idx.tolist())
    calib_set = Subset(train_plain, val_idx[:CALIB_SIZE].tolist())

    return train_set, val_set, calib_set, test_set


def make_loaders(batch_size=128, root="data", workers=0):
    train_set, val_set, _, test_set = load_data(root)

    gen = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True, # for just training shuffle = true 
        generator=gen,
        num_workers=workers,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=256,
        shuffle=False,
        num_workers=workers,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=256,  #increasing batch size for testing and validation
        shuffle=False,
        num_workers=workers,
    )

    return train_loader, val_loader, test_loader