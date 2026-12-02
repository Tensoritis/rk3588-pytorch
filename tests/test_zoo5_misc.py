"""Third model zoo, graphs / point clouds / recommenders / coordinate networks / RL: GraphSAGE and GAT (sparse
scatter aggregation), SchNet (continuous-filter convolution), DGCNN (kNN EdgeConv), an Instant-NGP style hash-grid
network, Nature-DQN, NCF and a two-tower retrieval model with in-batch negatives.

Same method as test_zoo.py: one training step, CPU fp32 vs convert() + npu_mode(). See tests/zoo_common.py.

    python3 tests/test_zoo5_misc.py [--only gat,dgcnn] [--precision fp16|bf16] [--fake]
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import zoo_common as zc  # noqa: E402


def scatter_mean(src, index, n):
    out = src.new_zeros(n, src.shape[-1]).index_add_(0, index, src)
    cnt = src.new_zeros(n).index_add_(0, index, torch.ones_like(index, dtype=src.dtype)).clamp_min(1)
    return out / cnt[:, None]


class GraphSAGE(nn.Module):
    def __init__(self, fin=64, hid=128, classes=8, layers=2):
        super().__init__()
        dims = [fin] + [hid] * (layers - 1)
        self.lin = nn.ModuleList([nn.Linear(2 * d, hid if i < layers - 1 else classes) for i, d in enumerate(dims)])

    def forward(self, x, edge_index):
        src, dst = edge_index
        for i, lin in enumerate(self.lin):
            agg = scatter_mean(x[src], dst, x.shape[0])
            x = lin(torch.cat([x, agg], -1))
            if i < len(self.lin) - 1:
                x = F.relu(x)
        return x


class GATLayer(nn.Module):
    def __init__(self, fin, fout, heads):
        super().__init__()
        self.h, self.fo = heads, fout
        self.w = nn.Linear(fin, heads * fout, bias=False)
        self.a_src, self.a_dst = nn.Parameter(0.1 * torch.randn(heads, fout)), nn.Parameter(0.1 * torch.randn(heads, fout))

    def forward(self, x, edge_index):
        src, dst = edge_index
        N = x.shape[0]
        h = self.w(x).view(N, self.h, self.fo)
        e = F.leaky_relu((h * self.a_src).sum(-1)[src] + (h * self.a_dst).sum(-1)[dst], 0.2)         # (E, heads)
        mx = torch.full((N, self.h), float("-inf")).scatter_reduce(0, dst[:, None].expand(-1, self.h), e.detach(), "amax")
        w = (e - mx[dst]).exp()
        den = torch.zeros(N, self.h).index_add_(0, dst, w)
        att = w / den[dst].clamp_min(1e-12)
        out = torch.zeros(N, self.h, self.fo).index_add_(0, dst, h[src] * att[..., None])
        return out.reshape(N, -1)


class GATNet(nn.Module):
    def __init__(self, fin=64, hid=16, heads=4, classes=8):
        super().__init__()
        self.l1, self.l2 = GATLayer(fin, hid, heads), GATLayer(hid * heads, classes, 1)

    def forward(self, x, edge_index):
        return self.l2(F.elu(self.l1(x, edge_index)), edge_index)


def random_graph(n, e, g):
    ei = torch.randint(0, n, (2, e), generator=g)
    loops = torch.arange(n)[None].expand(2, -1)
    return torch.cat([ei, loops], 1)


class SchNetish(nn.Module):
    def __init__(self, atoms=10, c=64, rbf=24, layers=3, cutoff=5.0):
        super().__init__()
        self.emb = nn.Embedding(atoms, c)
        self.register_buffer("centers", torch.linspace(0, cutoff, rbf))
        self.filters = nn.ModuleList([nn.Sequential(nn.Linear(rbf, c), nn.Softplus(), nn.Linear(c, c)) for _ in range(layers)])
        self.pre = nn.ModuleList([nn.Linear(c, c, bias=False) for _ in range(layers)])
        self.post = nn.ModuleList([nn.Sequential(nn.Linear(c, c), nn.Softplus(), nn.Linear(c, c)) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(c, c // 2), nn.Softplus(), nn.Linear(c // 2, 1))

    def forward(self, z, pos, edge_index):
        src, dst = edge_index
        d = (pos[src] - pos[dst]).norm(dim=-1, keepdim=True)
        rbf = torch.exp(-10.0 * (d - self.centers) ** 2)
        h = self.emb(z)
        for f, pre, post in zip(self.filters, self.pre, self.post):
            msg = pre(h)[src] * f(rbf)                                                   # continuous-filter convolution
            h = h + post(torch.zeros_like(h).index_add_(0, dst, msg))
        return self.readout(h).sum(0)


class EdgeConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(2 * i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

    def forward(self, x, k):                                                             # x: (B, C, N)
        B, C, N = x.shape
        d = torch.cdist(x.transpose(1, 2), x.transpose(1, 2))
        idx = d.topk(k, dim=-1, largest=False).indices                                   # (B, N, k)
        xt = x.transpose(1, 2)                                                           # (B, N, C)
        nb = xt[torch.arange(B)[:, None, None], idx]                                     # (B, N, k, C)
        ctr = xt[:, :, None].expand(-1, -1, k, -1)
        feat = torch.cat([ctr, nb - ctr], -1).permute(0, 3, 1, 2)                        # (B, 2C, N, k)
        return self.f(feat).max(-1)[0]


class DGCNNish(nn.Module):
    def __init__(self, classes=10, k=12):
        super().__init__()
        self.k = k
        self.e1, self.e2, self.e3 = EdgeConv(3, 32), EdgeConv(32, 32), EdgeConv(32, 64)
        self.glob = nn.Sequential(nn.Conv1d(128, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, classes))

    def forward(self, x):                                                                # (B, 3, N)
        a = self.e1(x, self.k)
        b = self.e2(a, self.k)
        c = self.e3(b, self.k)
        return self.head(self.glob(torch.cat([a, b, c], 1)).max(-1)[0])


class HashGridNeRF(nn.Module):
    """Multiresolution hash encoding (trilinear lookups into learned tables) followed by a tiny MLP."""

    def __init__(self, levels=6, table=2 ** 14, feat=2, base=8, growth=1.6):
        super().__init__()
        self.res = [int(base * growth ** i) for i in range(levels)]
        self.table = table
        self.emb = nn.ModuleList([nn.Embedding(table, feat) for _ in range(levels)])
        for e in self.emb:
            nn.init.uniform_(e.weight, -1e-2, 1e-2)
        self.mlp = nn.Sequential(nn.Linear(levels * feat, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
        self.register_buffer("primes", torch.tensor([1, 2654435761, 805459861]))

    def forward(self, x):                                                                # (B, 3) in [0, 1)
        feats = []
        for res, emb in zip(self.res, self.emb):
            xs = x * res
            x0 = xs.floor().long()
            w = xs - x0
            acc = 0
            for corner in range(8):
                off = torch.tensor([(corner >> 0) & 1, (corner >> 1) & 1, (corner >> 2) & 1])
                idx = ((x0 + off) * self.primes)
                h = (idx[:, 0] ^ idx[:, 1] ^ idx[:, 2]) % self.table
                wt = torch.where(off.bool(), w, 1 - w).prod(-1, keepdim=True)
                acc = acc + wt * emb(h)
            feats.append(acc)
        return self.mlp(torch.cat(feats, -1))


class DQNNet(nn.Module):
    def __init__(self, actions=6):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                  nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, actions))

    def forward(self, x):
        return self.fc(self.conv(x))


class NCF(nn.Module):
    def __init__(self, users=5000, items=3000, d=32):
        super().__init__()
        self.gu, self.gi = nn.Embedding(users, d), nn.Embedding(items, d)
        self.mu, self.mi = nn.Embedding(users, d), nn.Embedding(items, d)
        self.mlp = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.out = nn.Linear(d + 32, 1)

    def forward(self, u, i):
        gmf = self.gu(u) * self.gi(i)
        mlp = self.mlp(torch.cat([self.mu(u), self.mi(i)], -1))
        return self.out(torch.cat([gmf, mlp], -1)).squeeze(-1)


class TwoTower(nn.Module):
    def __init__(self, vocab=5000, d=64):
        super().__init__()
        self.q, self.d_ = nn.EmbeddingBag(vocab, d, mode="mean"), nn.EmbeddingBag(vocab, d, mode="mean")
        self.qm = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64))
        self.dm = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, q, doc):
        a, b = F.normalize(self.qm(self.q(q)), dim=-1), F.normalize(self.dm(self.d_(doc)), dim=-1)
        return a @ b.t() / 0.05                                                          # in-batch negatives


# ----------------------------------------------------------------------------------------------------------
def cases():
    g = torch.Generator().manual_seed(5)
    rn, ri, ru = zc.make_rng(5)
    C = {}
    C["graphsage"] = (lambda: GraphSAGE(), lambda: (rn(2048, 64), random_graph(2048, 16000, g), ri(8, 2048)),
                      lambda o, x, e, y: F.cross_entropy(o, y))
    C["gat"] = (lambda: GATNet(), lambda: (rn(1024, 64), random_graph(1024, 8000, g), ri(8, 1024)),
                lambda o, x, e, y: F.cross_entropy(o, y))
    C["schnet"] = (lambda: SchNetish(), lambda: (ri(10, 40), 3 * rn(40, 3), random_graph(40, 400, g), rn(1)),
                   lambda o, z, p, e, y: F.mse_loss(o, y))
    C["dgcnn"] = (lambda: DGCNNish(), lambda: (rn(8, 3, 256), ri(10, 8)), zc.ce)
    C["hashgrid_nerf"] = (lambda: HashGridNeRF(), lambda: (ru(2048, 3), rn(2048, 4)), lambda o, x, y: F.mse_loss(o, y))
    C["dqn_atari"] = (lambda: DQNNet(), lambda: (ru(32, 4, 84, 84), ri(6, 32), rn(32)),
                      lambda o, x, a, t: F.smooth_l1_loss(o.gather(1, a[:, None]).squeeze(1), t))
    C["ncf"] = (lambda: NCF(), lambda: (ri(5000, 1024), ri(3000, 1024), (ru(1024) > 0.5).float()),
                lambda o, u, i, y: F.binary_cross_entropy_with_logits(o, y))
    C["two_tower"] = (lambda: TwoTower(), lambda: (ri(5000, 64, 12), ri(5000, 64, 24)),
                      lambda o, q, d: F.cross_entropy(o, torch.arange(o.shape[0])))
    return C


N_IN = {"graphsage": 2, "gat": 2, "schnet": 3, "dgcnn": 1, "hashgrid_nerf": 1, "dqn_atari": 1, "ncf": 2, "two_tower": 2}

if __name__ == "__main__":
    zc.main(cases, N_IN, __doc__)
