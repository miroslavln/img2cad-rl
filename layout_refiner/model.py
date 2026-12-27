"""Scene layout refiner: corrects position, size and rotation of all objects in a scene together."""

from __future__ import annotations

import torch
from torch import nn

OBJ_DIM = 18


def _mlp(*d: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(d[:-1], d[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class LayoutRefiner(nn.Module):
    """`joint=False` processes each object alone; `use_points=False` hides the depth points. Both are ablations."""

    def __init__(self, dim: int = 192, depth: int = 4, classes: int = 15, joint: bool = True, use_points: bool = True) -> None:
        super().__init__()
        self.joint, self.use_points = joint, use_points
        self.pt = _mlp(6, 64, 128, dim)
        self.bg = _mlp(3, 64, 128, dim)
        self.obj = _mlp(OBJ_DIM, dim, dim)
        self.cls = nn.Embedding(classes, dim)
        self.mix = nn.Linear(4 * dim, dim)
        layer = nn.TransformerEncoderLayer(dim, 6, dim * 3, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 7))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return refined boxes `(B, N, 7)`: center, log extents, yaw in radians."""
        box, mask = b["box"], b["mask"]
        f = self.pt(b["pt"])
        g = self.bg(b["bg"]).max(1).values
        if not self.use_points:
            f, g = f * 0, g * 0
        x = self.mix(torch.cat([f.max(2).values, f.mean(2), self.obj(b["obj"]), self.cls(b["cls"])], -1))
        if self.joint:
            t = torch.cat([g[:, None], x], 1)
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
            x = self.enc(t, src_key_padding_mask=pad)[:, 1:]
        else:
            n = x.shape[1]
            t = torch.stack([g[:, None].expand(-1, n, -1), x], 2).flatten(0, 1)
            x = self.enc(t)[:, 1].unflatten(0, (-1, n))
        d = self.head(x)
        ext = box[..., 3:6]
        size = ext.norm(dim=-1, keepdim=True)
        yaw = box[..., 6]
        c, s = yaw.cos(), yaw.sin()
        o = d[..., :3] * size
        ctr = box[..., :3] + torch.stack([o[..., 0] * c - o[..., 1] * s, o[..., 0] * s + o[..., 1] * c, o[..., 2]], -1)
        return torch.cat([ctr, ext.log() + d[..., 3:6], (yaw + d[..., 6])[..., None]], -1)


def layout_loss(out: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 on relative position, log size and yaw. Scene-wide shift and scale are removed because scoring removes them."""
    m = mask[..., None].float()
    n = m.sum(1, keepdim=True)
    size = gt[..., 3:6].norm(dim=-1, keepdim=True)
    gc, oc = gt[..., :3], out[..., :3]
    gm, om = (gc * m).sum(1, keepdim=True) / n, (oc * m).sum(1, keepdim=True) / n
    k = (((gc - gm) * (oc - om) * m).sum((1, 2), keepdim=True) / (((oc - om) ** 2 * m).sum((1, 2), keepdim=True) + 1e-6)).clamp(0.7, 1.4)
    pos = ((oc - om) * k - (gc - gm)).abs() / size
    ext = (out[..., 3:6] + k.log() - gt[..., 3:6].log()).abs()
    dy = out[..., 6] - gt[..., 6]
    yaw = (2 * dy).sin().abs()  # zero every 90 degrees, as the target is the nearest equivalent box
    per = 3.0 * pos.sum(-1) + ext.sum(-1) + 0.5 * yaw
    return (per * mask).sum() / mask.sum()
