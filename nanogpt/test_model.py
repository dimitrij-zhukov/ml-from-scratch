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

    torch.manual_seed(13337)
    csa = CausalSelfAttention(GPTConfig(
                voc_size=65,
                block_size=8,
                n_embd=32,
                n_head=4,
                n_layer=2,
                dropout=0.0,
                scale_attention=False,
            ))
    q = torch.randn((8, 4, 65, 8))
    k = torch.randn((8, 4, 65, 8))
    wei = csa.score(q, k)
    va = (wei).var()
    assert 7.0 < va < 9.0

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

def test_parametercount():
    model = BGLM(GPTConfig(voc_size=65))
    n = sum(p.numel() for p in model.parameters())
    assert n == 10_788_929

def test_mask(small_model):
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

def test_equivalence(small_model):
    torch.manual_seed(13337)
    x = torch.randint(0, 65, (2, 8))
    small_model.eval()

    logits_full, _ = small_model(x)
    l1, _, past_kvs0 = small_model(x[:, :5], past_kvs=None, use_cache=True)
    l2, _, past_kvs1 = small_model(x[:, 5:6], past_kvs=past_kvs0, use_cache=True)
    l3, _, past_kvs2 = small_model(x[:, 6:7], past_kvs=past_kvs1, use_cache=True)
    l4, _, present_kvs = small_model(x[:, 7:8], past_kvs=past_kvs2, use_cache=True)
    logits_cached = torch.cat((l1, l2, l3, l4), dim=1)
    assert torch.allclose(logits_full, logits_cached, atol=1e-5)
    assert len(present_kvs) == small_model.config.n_layer
    assert present_kvs[0][0].shape == (2, 4, 8, 8)

def test_generate_equivalence(small_model):
    torch.manual_seed(13337)
    x = torch.randint(0, 65, (2, 3))
    torch.manual_seed(13337)
    out_no_cache = small_model.generate(x, max_new_tokens=4, use_cache=False)
    torch.manual_seed(13337)
    out_yes_cache = small_model.generate(x, max_new_tokens=4, use_cache=True)
    assert torch.equal(out_no_cache, out_yes_cache)
    assert (2, 7) == out_yes_cache.shape

    x = torch.randint(0, 65, (2, 5))
    torch.manual_seed(13337)
    out_no_cache = small_model.generate(x, max_new_tokens=6, use_cache=False)
    torch.manual_seed(13337)
    out_yes_cache = small_model.generate(x, max_new_tokens=6, use_cache=True)
    assert torch.equal(out_no_cache, out_yes_cache)
    assert (2, 11) == out_yes_cache.shape

    out_no_tok = small_model.generate(x, max_new_tokens=0, use_cache=True)
    assert torch.equal(out_no_tok, x)