import math
import pytest
import torch
from model import BGLM, GPTConfig, CausalSelfAttention


@pytest.fixture
def small_model():
    torch.manual_seed(13337)
    model = BGLM(
        GPTConfig(
            voc_size=65,
            block_size=8,
            n_embd=32,
            n_head=4,
            n_layer=2,
            dropout=0.0,
        )
    )
    model.eval()
    return model

def test_scale():
    torch.manual_seed(13337)
    csa = CausalSelfAttention(GPTConfig(
                voc_size=65,
                block_size=8,
                n_embd=32,
                n_head=4,
                n_layer=2,
                dropout=0.0,
            ))
    q = torch.randn((8, 4, 65, 8))
    k = torch.randn((8, 4, 65, 8))
    wei = csa.score(q, k)
    va = (wei).var()
    assert 0.9 < va < 1.1

def test_dead_layer():
    torch.manual_seed(13337)
    x = torch.randint(0, 65, (2, 8))
    y = torch.randint(0, 65, (2, 8))
    model = BGLM(GPTConfig(
                voc_size=65,
                block_size=8,
                n_embd=32,
                n_head=4,
                n_layer=2,
                dropout=0.0,
            ))
    _, loss = model(x, y)
    loss.backward()
    fails = []
    for name, p in model.named_parameters():
        if p.grad is None:
            fails.append(name)
    assert fails == []

def test_parameterzahl():
    model = BGLM(GPTConfig(voc_size=65))
    n = sum(p.numel() for p in model.parameters())
    assert n == 10_788_929

def test_maske(small_model):
    torch.manual_seed(13337)
    x = torch.randint(0, 65, (2, 8))
    x2 = x.clone()
    x2[:, 5:] = (x[:, 5:] + 1) % 65
    y = torch.randint(0, 65, (2, 8))

    l1, _ = small_model(x)
    l2, _ = small_model(x2)

    assert torch.allclose(l1[:, :5], l2[:, :5])
    assert not torch.allclose(l1[:, 5:], l2[:, 5:])


def test_shape(small_model):
    x = torch.randint(0, 65, (2, 8))
    y = torch.randint(0, 65, (2, 8))

    l1, _ = small_model(x)
    l2, _ = small_model(x, y)

    assert l1.shape == (2, 8, 65)
    assert l2.shape == (16, 65)


def test_loss(small_model):
    torch.manual_seed(13337)
    x = torch.randint(0, 65, (64, 8))
    y = torch.randint(0, 65, (64, 8))

    _, lo1 = small_model(x)
    _, lo2 = small_model(x, y)

    assert lo1 is None
    assert lo2.shape == ()
    assert abs(lo2 - math.log(65)) < 0.3