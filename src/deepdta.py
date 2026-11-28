"""DeepDTA-style two-branch 1D CNN (SMILES branch + protein branch) in PyTorch."""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .metrics import rmse

dev = "cuda" if torch.cuda.is_available() else "cpu"
MAX_D, MAX_P = 100, 1000          # max SMILES / protein length (longer are truncated)


def build_vocab(seqs):
    """Character vocabulary. Build from TRAIN only. 0 is reserved for padding/unknown."""
    chars = sorted(set("".join(seqs)))
    return {c: i + 1 for i, c in enumerate(chars)}


def encode(s, vocab, L):
    x = np.zeros(L, dtype=np.int64)
    for i, c in enumerate(s[:L]):
        x[i] = vocab.get(c, 0)
    return x


class DTIData(Dataset):
    def __init__(self, df, dvocab, pvocab):
        d_cache = {s: encode(s, dvocab, MAX_D) for s in df.Drug.unique()}
        p_cache = {s: encode(s, pvocab, MAX_P) for s in df.Target.unique()}
        self.d = np.stack([d_cache[s] for s in df.Drug])
        self.p = np.stack([p_cache[s] for s in df.Target])
        self.y = df.Y.values.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.d[i], self.p[i], self.y[i]


class Branch(nn.Module):
    def __init__(self, vocab_size, emb=64, ch=32, ks=(4, 8, 12)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, emb, padding_idx=0)
        layers, c_in = [], emb
        for k in ks:
            layers += [nn.Conv1d(c_in, ch, k), nn.ReLU()]
            c_in = ch
            ch *= 2
        self.conv = nn.Sequential(*layers)
        self.out = c_in

    def forward(self, x):
        h = self.conv(self.emb(x).transpose(1, 2))
        return h.max(dim=2).values          # global max pooling


class DeepDTA(nn.Module):
    def __init__(self, d_vocab_size, p_vocab_size, dropout=0.3):
        super().__init__()
        self.d, self.p = Branch(d_vocab_size), Branch(p_vocab_size)
        self.head = nn.Sequential(
            nn.Linear(self.d.out + self.p.out, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 1))

    def forward(self, d, p):
        return self.head(torch.cat([self.d(d), self.p(p)], 1)).squeeze(1)


def predict(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for d, p, _ in loader:
            out.append(model(d.to(dev), p.to(dev)).cpu().numpy())
    return np.concatenate(out)


def train_cnn(train, val, seed=0, epochs=100, patience=10, lr=1e-3,
              weight_decay=1e-5, batch_size=256, dropout=0.3):
    """Train with early stopping on VALIDATION RMSE. Never sees the test set.

    Returns (model with best-val weights, dvocab, pvocab, best_val_rmse).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dvocab, pvocab = build_vocab(train.Drug), build_vocab(train.Target)

    tl = DataLoader(DTIData(train, dvocab, pvocab), batch_size=batch_size, shuffle=True)
    vl = DataLoader(DTIData(val, dvocab, pvocab), batch_size=512)

    model = DeepDTA(len(dvocab), len(pvocab), dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for d, p, y in tl:
            d, p, y = d.to(dev), p.to(dev), y.to(dev)
            loss = nn.functional.mse_loss(model(d, p), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = rmse(val.Y.values, predict(model, vl))
        print(f"  epoch {ep:3d}  val RMSE {v:.4f}")
        if v < best:
            best, bad = v, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print("  early stopping")
                break
    model.load_state_dict(best_state)
    return model, dvocab, pvocab, best


def predict_df(model, df, dvocab, pvocab):
    return predict(model, DataLoader(DTIData(df, dvocab, pvocab), batch_size=512))
