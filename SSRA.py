import torch
from torch import nn
import torch.nn.functional as F

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class RMSNorm(torch.nn.Module):

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        add_unit_offset: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.add_unit_offset = add_unit_offset
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        x = self._norm(x.float()).type_as(x)
        if self.add_unit_offset:
            output = x * (1 + self.weight)
        else:
            output = x * self.weight
        return output


class SSRA(nn.Module):
    def __init__(self, dim, head_num=4):
        super().__init__()
        self.SA = SpatialAttention(kernel_size=3)
        self.down_func = nn.AvgPool2d(kernel_size=(7, 7), stride=7)
        self.norm = nn.GroupNorm(1, dim)
        self.channel = dim
        self.dim = dim
        self.q = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=False)
        self.k = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=False)
        self.v = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=False)
        self.RMSNorm = RMSNorm(dim=dim)
        self.ca_gate = nn.Sigmoid()
        self.alpha = nn.Parameter(torch.ones(1))


    def forward(self, x):
        x = x * self.SA(x)
        y = self.down_func(x)
        _, _, h_, w_ = y.size()

        y = self.norm(y)
        q = self.q(y)
        k = self.k(y)
        v = self.v(y)

        q = F.silu(q)
        k = F.silu(k)
        v = F.silu(v)

        attn = q @ k.transpose(-2, -1) * self.alpha
        attn = attn @ v

        attn = attn.permute(0, 2, 3, 1)
        attn = self.RMSNorm(attn)
        attn = attn.permute(0, 3, 1, 2)
        attn = attn.mean((2, 3), keepdim=True)
        attn = self.ca_gate(attn)
        return attn * x