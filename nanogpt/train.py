from model import BGLM, GPTConfig
import torch

#hyperparam
batch_size = 64
max_iters = 5000
eval_interval = 500
lr = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
voc_size = len(chars)
stoi = {s:i for i,s in enumerate(chars)}
itos = {i:s for i,s in enumerate(chars)}
encode = lambda s: [stoi[ch] for ch in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(len(data) * 0.9)
train_data = data[:n]
val_data = data[n:]

#config = GPTConfig(voc_size=65, block_size=8, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
config = GPTConfig(voc_size=len(chars))

def get_batch(split):
  data = train_data if split == 'train' else val_data
  ix = torch.randint(len(data) - config.block_size, (batch_size,))
  x = torch.stack([data[i:config.block_size + i] for i in ix])
  y = torch.stack([data[i+1:config.block_size + i + 1] for i in ix])
  x, y = x.to(device), y.to(device)
  return x, y

xb, yb = get_batch('train')

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'eval']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

torch.manual_seed(13337)
model = BGLM(config)

m = model.to(device)
print(sum(p.numel() for p in m.parameters()))

optimizer = torch.optim.AdamW(m.parameters(), lr)

for iter in range(max_iters):
    if (iter+1) % eval_interval == 0:
       losses = estimate_loss()
       print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['eval']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=300)[0].tolist()))