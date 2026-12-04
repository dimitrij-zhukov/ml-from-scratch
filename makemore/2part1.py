import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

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
layer_size = 300

g = torch.Generator().manual_seed(2147483647)

C = torch.randn((len(chars) + 1, dims), generator=g)
W1 = torch.randn((dims * block_size, layer_size), generator=g)
b1 = torch.randn((layer_size,), generator=g)
W2 = torch.randn((layer_size, len(chars) + 1), generator=g)
b2 = torch.randn((len(chars) + 1, ), generator=g)

params = [C, W1, b1, W2, b2]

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

r = range(100000)

for i in r:

    batch_size = 100
    ix = torch.randint(0, Xtr.shape[0], (batch_size,))

    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1, dims * block_size) @ W1 + b1)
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