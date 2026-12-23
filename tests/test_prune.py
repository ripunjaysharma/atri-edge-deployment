import torch

from common.models import count_params, make_student
from prune import prune_student


def test_pruned_net_has_fewer_params_and_still_runs():
    torch.manual_seed(42)
    net = make_student()
    small, widths = prune_student(net, keep_ratio=0.5)

    assert count_params(small) < count_params(net)
    assert widths == (16, 16, 32, 32, 64, 64)
    assert small.eval()(torch.randn(2, 3, 32, 32)).shape == (2, 10)
