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

from common.data import load_data, set_seed
from common.models import make_teacher
from common.models import make_student, make_teacher

PRUNED_WIDTHS = (16, 16, 32, 32, 64, 64)
#export onnx function 
def export_onnx(net, path):   
    net.eval() 
    dummy = torch.randn(1, 3, 32, 32)   #expected structure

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
    opts.intra_op_num_threads = 1     #single thread settings
    opts.inter_op_num_threads = 1

    sess = ort.InferenceSession(   #loading function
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

        value = np.stack(    #stack individual images into a batch.
            [im.numpy() for im, _ in items]
        ).astype(np.float32)

        temp = np.array([lab for _, lab in items])

        guess = sess.run(
            None, {"input": value}
        )[0].argmax(axis=1)

        right += int((guess == temp).sum())

    return 100.0 * right / len(dataset)

#supplies calibration images to quantization process.
class CalibReader(CalibrationDataReader):
    def __init__(self, calib_set):
        self.images = [
            calib_set[counter][0].numpy()[None]
            for counter in range(len(calib_set))
        ]
        self.pos = 0

    def get_next(self):  #providing one calibration image at a time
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
    
    #creating partial visionof teacher model
class TeacherPrefix(torch.nn.Module):
    """Teacher up to layer2 (stage=2) or layer3 (stage=3), then global average pool."""

    def __init__(self, net, stage):
        super().__init__()
        self.net = net
        self.stage = stage



    def forward(self, x):
        net = self.net
        x = net.relu(net.bn1(net.conv1(x)))    #performing convolution, batch normalization and relu.
        x = net.layer1(x)
        x = net.layer2(x)
        if self.stage == 3:
            x = net.layer3(x)
        return torch.flatten(net.avgpool(x), 1)   #flattening the output


def export_prefix(net, stage, path):
    prefix = TeacherPrefix(net, stage).eval()     #teacher prefix model is set to evaluation mode
    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(              
        prefix, dummy, path, opset_version=17,
        input_names=["input"], output_names=["features"],
        dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}},
        dynamo=False,
    )


def export_students(out_dir, test_set):
    jobs = (
        ("V2", "v2_student.pt", "v2_student_fp32.onnx", None),     #define the models/versions
        ("V3", "v3_student.pt", "v3_student_fp32.onnx", None),
        ("V4", "v4_pruned.pt", "v4_pruned_fp32.onnx", PRUNED_WIDTHS),     
    )
    value = torch.stack([test_set[i][0] for i in range(16)])
    for name, weights, onnx_name, widths in jobs:
        net = make_student(widths) if widths else make_student()
        net.load_state_dict(torch.load(os.path.join(out_dir, weights), map_location="cpu"))
        net.eval()
        path = os.path.join(out_dir, onnx_name)  #creates outputn path and save 
        export_onnx(net, path)
        with torch.no_grad():
            torch_out = net(value).numpy()
        diff = np.abs(torch_out - run_onnx(path, value.numpy())).max()
        acc = onnx_accuracy(path, test_set)   #Tests accuracy on all 10,000 test images.
        print(f"{name}: peak diff {diff:.2e}  test acc {acc:.2f}  size {os.path.getsize(path) / 1e6:.3f} MB")


def export_prefixes(net, out_dir, test_set):
    value = torch.stack([test_set[i][0] for i in range(16)])
    for stage, width in ((2, 128), (3, 256)):
        path = os.path.join(out_dir, f"teacher_prefix_l{stage}.onnx")
        export_prefix(net, stage, path)
        with torch.no_grad():
            torch_out = TeacherPrefix(net, stage).eval()(value).numpy()    #processing the next image set and converting into numpy array
        onnx_out = run_onnx(path, value.numpy())
        diff = np.abs(torch_out - onnx_out).max()   #maximum difference between PyTorch and onnx features
        print(f"prefix layer{stage}: shape {onnx_out.shape}  peak diff {diff:.2e}  size {os.path.getsize(path) / 1e6:.2f} MB")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/teacher.pt")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--extras", action="store_true", help="export V2/V3/V4 and the teacher prefixes")
    args = parser.parse_args()

    set_seed()

    os.makedirs(args.out_dir, exist_ok=True)

     #Load datasets
    _, _, calib_set, test_set = load_data()

    net = make_teacher()
    net.load_state_dict(
        torch.load(args.weights, map_location="cpu")
    )
    net.eval()

    #if --extras is enabled then exports V2, V3, V4 and teacher params.
    if args.extras:
        export_students(args.out_dir, test_set)
        export_prefixes(net, args.out_dir, test_set)
        return
    v0 = os.path.join(args.out_dir, "v0_teacher_fp32.onnx")
    v1 = os.path.join(args.out_dir, "v1_teacher_int8.onnx")

    export_onnx(net, v0)  # teacher to onnx

    value = torch.stack([
        test_set[counter][0] for counter in range(16)
    ])

    with torch.no_grad():
        torch_out = net(value).numpy()

    diff = np.abs(
        torch_out - run_onnx(v0, value.numpy())
    ).max()

    print("V0 peak diff vs PyTorch:", diff)

    quantize_teacher(v0, v1, calib_set)    #FP32 into INT8 using the 512 calibration images

    for name, path in (("V0", v0), ("V1", v1)):
        acc = onnx_accuracy(path, test_set)
        mb = os.path.getsize(path) / 1e6

        print(f"{name}: test acc {acc:.2f}  size {mb:.2f} MB")


if __name__ == "__main__":
    main()