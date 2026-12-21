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

    def __post_init__(self):
      assert self.n_embd % self.n_head == 0

    @property
    def head_size(self) -> int:
      return self.n_embd // self.n_head

# Dockerfile test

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

    def score(self, q, k):
      wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
      return wei

    def forward(self, x):
      B, T, C = x.shape
      q = self.query(x)
      k = self.key(x)
      q = q.view(B, T, self.nhead, -1)
      k = k.view(B, T, self.nhead, -1)
      q = q.transpose(1, 2)
      k = k.transpose(1, 2)
      wei = self.score(q, k)
      wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
      wei = F.softmax(wei, dim=-1)
      wei = self.dropout(wei)
      v = self.value(x)
      v = v.view(B, T, self.nhead, -1)
      v = v.transpose(1, 2)
      out = wei @ v
      out = out.transpose(1, 2)
      out = torch.reshape(out, (B, T, -1))
      return self.dropout(self.proj(out))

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

    def forward(self, x):
      x = x + self.sa(self.ln1(x))
      x = x + self.ffwd(self.ln2(x))
      return x

class BGLM(nn.Module):

  def __init__(self, config):
    super().__init__()
    self.token_embedding_table = nn.Embedding(config.voc_size, config.n_embd)
    self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
    self.blocks = nn.Sequential(*(Block(config) for _ in range(config.n_layer)))
    self.ln_f = nn.LayerNorm(config.n_embd)
    self.lm_head = nn.Linear(config.n_embd, config.voc_size)
    self.cbs = config.block_size

  def forward(self, idx, targets=None):
    B, T = idx.shape

    tok_emb = self.token_embedding_table(idx)
    pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
    x = tok_emb + pos_emb
    x = self.blocks(x)
    x = self.ln_f(x)
    logits = self.lm_head(x)

    if targets is None:
      loss = None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C)
      targets = targets.view(B*T)
      loss = F.cross_entropy(logits, targets)
    return logits, loss

  def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
      idx_cond = idx[:, -(self.cbs):]
      logits, loss = self(idx_cond)
      logits = logits[:, -1, :]
      probs = F.softmax(logits, dim=-1)
      idx_next = torch.multinomial(probs, num_samples=1)
      idx = torch.cat((idx, idx_next), dim=1)
    return idx
