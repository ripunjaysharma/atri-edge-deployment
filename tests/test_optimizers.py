import pytest
import torch

from optim import SGD, Adam, NAdam


def max_diff(my_cls, ref_cls, **kw):
    torch.manual_seed(42)
    w1 = torch.randn(5, 3, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    item = torch.randn(8, 3)

    mine = my_cls([w1], **kw)
    ref = ref_cls([w2], **kw)
    for _ in range(10):
        for w, opt in ((w1, mine), (w2, ref)):
            opt.zero_grad()
            (w @ item.T).pow(2).mean().backward()
            opt.step()
    return (w1 - w2).abs().max().item()


@pytest.mark.parametrize("mine, ref, kw", [
    (SGD, torch.optim.SGD, dict(lr=0.05, momentum=0.9, weight_decay=5e-4)),
    (Adam, torch.optim.Adam, dict(lr=1e-3, weight_decay=5e-4)),
    (NAdam, torch.optim.NAdam, dict(lr=2e-3, weight_decay=5e-4)),
])
def test_optimizer_matches_torch_after_10_steps(mine, ref, kw):
    assert max_diff(mine, ref, **kw) < 1e-6
