import argparse
import os

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from data import load_data, set_seed
from models import make_teacher


def export_onnx(net, path):
    net.eval()
    dummy = torch.randn(1, 3, 32, 32)

    torch.onnx.export(
        net,
        dummy,
        path,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )


def run_onnx(path, value):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    sess = ort.InferenceSession(
        path,
        opts,
        providers=["CPUExecutionProvider"],
    )

    return sess.run(None, {"input": value})[0]


def onnx_accuracy(path, dataset, batch=250):
    opts = ort.SessionOptions()

    sess = ort.InferenceSession(
        path,
        opts,
        providers=["CPUExecutionProvider"],
    )

    right = 0

    for start in range(0, len(dataset), batch):
        items = [
            dataset[counter]
            for counter in range(start, min(start + batch, len(dataset)))
        ]

        value = np.stack(
            [im.numpy() for im, _ in items]
        ).astype(np.float32)

        temp = np.array([lab for _, lab in items])

        guess = sess.run(
            None, {"input": value}
        )[0].argmax(axis=1)

        right += int((guess == temp).sum())

    return 100.0 * right / len(dataset)


class CalibReader(CalibrationDataReader):
    def __init__(self, calib_set):
        self.images = [
            calib_set[counter][0].numpy()[None]
            for counter in range(len(calib_set))
        ]
        self.pos = 0

    def get_next(self):
        if self.pos >= len(self.images):
            return None

        value = self.images[self.pos]
        self.pos += 1

        return {"input": value}


def quantize_teacher(fp32_path, int8_path, calib_set):
    quantize_static(
        fp32_path,
        int8_path,
        calibration_data_reader=CalibReader(calib_set),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/teacher.pt")
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    set_seed()

    os.makedirs(args.out_dir, exist_ok=True)

    _, _, calib_set, test_set = load_data()

    net = make_teacher()
    net.load_state_dict(
        torch.load(args.weights, map_location="cpu")
    )
    net.eval()

    v0 = os.path.join(args.out_dir, "v0_teacher_fp32.onnx")
    v1 = os.path.join(args.out_dir, "v1_teacher_int8.onnx")

    export_onnx(net, v0)

    value = torch.stack([
        test_set[counter][0] for counter in range(16)
    ])

    with torch.no_grad():
        torch_out = net(value).numpy()

    diff = np.abs(
        torch_out - run_onnx(v0, value.numpy())
    ).max()

    print("V0 peak diff vs PyTorch:", diff)

    quantize_teacher(v0, v1, calib_set)

    for name, path in (("V0", v0), ("V1", v1)):
        acc = onnx_accuracy(path, test_set)
        mb = os.path.getsize(path) / 1e6

        print(f"{name}: test acc {acc:.2f}  size {mb:.2f} MB")


if __name__ == "__main__":
    main()