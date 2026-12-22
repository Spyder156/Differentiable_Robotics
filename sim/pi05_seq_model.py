import torch, torch.nn as nn
D = 256; H = 512
class Seq(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Linear(2048, H); self.z = nn.Linear(D, H); self.d = nn.Linear(D, H); self.pos = nn.Embedding(64, H)
        layer = nn.TransformerEncoderLayer(H, 8, 1024, dropout=0.1, batch_first=True, norm_first=True); self.net = nn.TransformerEncoder(layer, 4); self.out = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, D + 1))
    def forward(self, c, z, dprev):
        K = c.shape[1]; x = self.c(c) + self.z(z) + self.d(dprev) + self.pos(torch.arange(K, device=c.device))[None]
        mask = torch.triu(torch.ones(K, K, device=c.device, dtype=torch.bool), 1); return self.out(self.net(x, mask=mask))
