import numpy as np
from torchvision import datasets


def main():
    raw = datasets.CIFAR10("data", train=False, download=True)
    images = raw.data                                   # (10000, 32, 32, 3) uint8
    labels = np.array(raw.targets, dtype=np.int64)
    np.savez("models/test_images.npz", images=images, labels=labels)
    print("saved", images.shape, labels.shape)


if __name__ == "__main__":
    main()