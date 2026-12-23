import numpy as np
import torch

from export import export_onnx, run_onnx
from common.models import make_teacher


def test_v0_onnx_matches_pytorch(tmp_path):
    # random weights are enough here, the export has to match whatever the weights are
    torch.manual_seed(42)
    net = make_teacher()
    net.eval()

    path = str(tmp_path / "teacher.onnx")
    export_onnx(net, path)

    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        expected = net(x).numpy()
    got = run_onnx(path, x.numpy())

    assert np.abs(expected - got).max() < 1e-4
