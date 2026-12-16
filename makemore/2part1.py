import torch
import torch.nn.functional as F

words = open('names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))

stoi = {s:i+1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s, i in stoi.items()}

"""
X, Y = [], []
block_size = 3

for w in words[:5]:
    print(w)
    context = [0] * block_size

    for ch in w + '.':
        ix = stoi[ch]
        X.append(context)
        Y.append(ix)
        context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)
"""

block_size = 3
dims = 12
hidden_n = 300

g = torch.Generator().manual_seed(2147483647)

C = torch.randn((len(chars) + 1, dims), generator=g)
W1 = torch.randn((dims * block_size, hidden_n), generator=g) * 0.2
#  b1 = torch.randn((hidden_n,), generator=g) * 0.01
W2 = torch.randn((hidden_n, len(chars) + 1), generator=g) * 0.01
b2 = torch.randn((len(chars) + 1, ), generator=g) * 0

bngain = torch.ones((1, hidden_n))
bnbias = torch.zeros((1, hidden_n))

params = [C, W1, b1, W2, b2, bngain, bnbias]

#counts = logits.exp()
#prob = counts / counts.sum(1, keepdims=True)
#loss = -prob[torch.arange(32), Y].log().mean()

for p in params:
    p.requires_grad = True

def build_dataset(words):
    X, Y = [], []

    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y

import random
random.seed(42)
random.shuffle(words)

n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])

#lre = torch.linspace(-3, 1, 1000)
#lrs = 10**lre
#lri = []
#lossi = []
#stepi = []

bnmean_running = torch.zeros((1, hidden_n))
bnstd_running = torch.ones((1, hidden_n))

r = range(100000)

for i in r:

    batch_size = 100
    ix = torch.randint(0, Xtr.shape[0], (batch_size,))

    emb = C[Xtr[ix]]
    embcat = emb.view(-1, dims * block_size)
    hpreact = embcat @ W1 #+ b1
    bnmeani = hpreact.mean(0, keepdim=True)
    bnstdi = hpreact.std(0, keepdim=True)
    hpreact = bngain * (hpreact - bnmean) / bnstd + bnbias

    with torch.no_grad():
        bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
        bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi

    h = torch.tanh(hpreact)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    for p in params:
        p.grad = None

    loss.backward()

    lr = 0.1 if i < (len(r) / 2) else 0.01
    #lr = lrs[i]
    for p in params:
        p.data += -lr * p.grad

    #lri.append(lre[i])
    #lossi.append(loss.item())
    #stepi.append(i)

#plt.plot(lri, lossi)

"""
print(loss.item())

emb = C[Xdev]
h = torch.tanh(emb.view(-1, dims * block_size) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ydev)
print(loss.item())
"""


g = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    out = []
    context = [0] * block_size

    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break

    print(''.join(itos[i] for i in out))