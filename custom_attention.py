import torch
import torch.nn as nn
import torch.nn.functional as F


class ECA(nn.Module):
    """Efficient Channel Attention: 1D conv over the pooled channel descriptor (channel-count agnostic)."""
    def __init__(self, k=3):
        super().__init__()
        k = int(k)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        y = self.pool(x).squeeze(-1).transpose(-1, -2)          # B,1,C
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)        # B,C,1,1
        return x * self.act(y)


class CBAMAttn(nn.Module):
    """Convolutional Block Attention Module: channel attention followed by spatial attention."""
    def __init__(self, c1, ratio=16, k=7):
        super().__init__()
        c1, ratio, k = int(c1), int(ratio), int(k)
        mid = max(c1 // ratio, 4)
        self.mlp = nn.Sequential(nn.Conv2d(c1, mid, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(mid, c1, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa
