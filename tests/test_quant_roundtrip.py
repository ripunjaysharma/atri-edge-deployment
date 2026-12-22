import torch

from quantize import act_params, fake_quant, quantize_weights

# float32 rounding can push the error a hair over scale / 2, so allow a tiny slack
SLACK = 1e-6


def test_weight_roundtrip_error_within_half_a_step():
    torch.manual_seed(42)
    weight = torch.randn(16, 8, 3, 3)

    q, scale = quantize_weights(weight)
    back = q.float() * scale.view(-1, 1, 1, 1)

    error = (weight - back).abs()
    limit = scale.view(-1, 1, 1, 1) / 2 + SLACK
    assert (error <= limit).all()


def test_activation_roundtrip_error_within_half_a_step():
    torch.manual_seed(42)
    x = torch.rand(1000) * 6.0 - 1.0
    scale, zero_point = act_params(x.min().item(), x.max().item())

    back = fake_quant(x, scale, zero_point)

    assert (x - back).abs().max().item() <= scale / 2 + SLACK
