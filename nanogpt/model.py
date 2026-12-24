import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class GPTConfig:
    voc_size: int
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    scale_attention: bool = True

    def __post_init__(self):
      assert self.n_embd % self.n_head == 0

    @property
    def head_size(self) -> int:
      return self.n_embd // self.n_head

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
       super().__init__()
       self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
       self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
       self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
       self.nhead = config.n_head
       self.proj = nn.Linear(config.n_embd, config.n_embd)
       self.register_buffer('tril', torch.tril(torch.ones(config.block_size, config.block_size)))
       self.dropout = nn.Dropout(config.dropout)
       self.sc_at = config.scale_attention

    def score(self, q, k):
      if self.sc_at:
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
      else:
        wei = q @ k.transpose(-2, -1)
      return wei

    def forward(self, x, past_kv=None):
      B, T_new, C = x.shape
      q = self.query(x)
      k = self.key(x)
      q = q.view(B, T_new, self.nhead, -1)
      k = k.view(B, T_new, self.nhead, -1)
      q = q.transpose(1, 2)
      k = k.transpose(1, 2)
      v = self.value(x)
      v = v.view(B, T_new, self.nhead, -1)
      v = v.transpose(1, 2)
      if past_kv is not None:
        past_k = past_kv[0]
        past_v = past_kv[1]
        _, _, T_prev, _ = past_k.shape
        present_kv = (torch.cat((past_k, k), dim=2), torch.cat((past_v, v), dim=2))
        k, v = present_kv
      else:
        T_prev = 0
        present_kv = (k, v)
      T_total = T_prev + T_new
      wei = self.score(q, k)
      wei = wei.masked_fill(self.tril[T_prev:T_total, :T_total] == 0, float('-inf'))
      wei = F.softmax(wei, dim=-1)
      wei = self.dropout(wei)
      out = wei @ v
      out = out.transpose(1, 2)
      out = torch.reshape(out, (B, T_new, -1))
      return self.dropout(self.proj(out)), present_kv

class FeedForward(nn.Module):
    def __init__(self, config):
      super().__init__()
      self.net = nn.Sequential(
         nn.Linear(config.n_embd, 4 * config.n_embd),
         nn.ReLU(),
         nn.Linear(4 * config.n_embd, config.n_embd),
         nn.Dropout(config.dropout)
      )

    def forward(self, x):
      return self.net(x)

class Block(nn.Module):
    def __init__(self, config):
      super().__init__()
      self.sa = CausalSelfAttention(config)
      self.ffwd = FeedForward(config)
      self.ln1 = nn.LayerNorm(config.n_embd)
      self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x, past_kv=None):
      x_new, present_kv = self.sa(self.ln1(x), past_kv)
      x = x + x_new
      x = x + self.ffwd(self.ln2(x))
      return x, present_kv

class BGLM(nn.Module):

  def __init__(self, config):
    super().__init__()
    self.config = config
    self.token_embedding_table = nn.Embedding(config.voc_size, config.n_embd)
    self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
    self.blocks = nn.ModuleList(list(Block(config) for _ in range(config.n_layer)))
    self.ln_f = nn.LayerNorm(config.n_embd)
    self.lm_head = nn.Linear(config.n_embd, config.voc_size)
    self.cbs = config.block_size

  def forward(self, idx, targets=None, past_kvs=None, use_cache=False):
    B, T = idx.shape

    if past_kvs is not None:
      past_kv = past_kvs[0]
      past_k = past_kv[0]
      _, _, T_prev, _ = past_k.shape
    else:
      T_prev = 0

    tok_emb = self.token_embedding_table(idx)
    pos_emb = self.position_embedding_table(torch.arange(T_prev, T_prev + T, device=idx.device))
    x = tok_emb + pos_emb
    present_kvs = []
    for i, bl in enumerate(self.blocks):
      if past_kvs is not None:
        past_kv = past_kvs[i]
      else:
        past_kv = None
      x, present_kv = bl(x, past_kv)
      present_kvs.append(present_kv)
    x = self.ln_f(x)
    logits = self.lm_head(x)

    if targets is None:
      loss = None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C)
      targets = targets.view(B*T)
      loss = F.cross_entropy(logits, targets)

    if use_cache == False:
      return logits, loss
    else:
      return logits, loss, present_kvs

  def generate(self, idx, max_new_tokens, use_cache=False):
    if max_new_tokens <= 0: return idx
    past_kvs = None
    for _ in range(max_new_tokens):
      if past_kvs is not None:
        T_prev = past_kvs[0][0].shape[2]
      else:
        T_prev = 0
      if T_prev >= self.cbs:
        T_prev = 0
        past_kvs = None
      if T_prev == 0:
        idx_cond = idx[:, -(self.cbs):]
      else:
        idx_cond = idx[:, -1:]
      with torch.no_grad():
        if use_cache == False:
          logits, _ = self(idx_cond)
        else:
          logits, _, present_kvs = self(idx_cond, targets=None, past_kvs=past_kvs, use_cache=True)
          past_kvs = present_kvs
      logits = logits[:, -1, :]
      probs = F.softmax(logits, dim=-1)
      idx_next = torch.multinomial(probs, num_samples=1)
      idx = torch.cat((idx, idx_next), dim=1)
    return idx
