import numpy as np
import onnxruntime as ort
from torchvision import datasets

MEAN = np.array((0.4914, 0.4822, 0.4465), dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array((0.2470, 0.2435, 0.2616), dtype=np.float32).reshape(1, 3, 1, 1)


def teacher_answers(images, path="models/v0_teacher_fp32.onnx"):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    answers = []
    for start in range(0, len(images), 250):
        x = images[start:start + 250].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        logits = sess.run(None, {"input": (x - MEAN) / STD})[0]
        answers.append(logits.argmax(axis=1))
    return np.concatenate(answers)


def main():
    raw = datasets.CIFAR10("data", train=False, download=True)
    images = raw.data                                   # (10000, 32, 32, 3) uint8
    labels = np.array(raw.targets, dtype=np.int64)
    teacher_pred = teacher_answers(images)
    np.savez("models/test_images.npz", images=images, labels=labels, teacher_pred=teacher_pred)
    print("saved", images.shape, "teacher acc", (teacher_pred == labels).mean() * 100)


if __name__ == "__main__":
    main()