"""detkit.py - shared detection pieces for the Phase 3 semi- / weakly supervised detection S checks.

CenterNet-lite (Zhou et al. 2019 "Objects as Points", ResNet variant): torchvision ResNet-18 (ImageNet weights) ->
3 deconvolution stages to stride 4 -> heads: class heat-map (3), box size (2), centre offset (2). Focal loss on the
heat-map (alpha 2, beta 4), L1 on size / offset at object centres. Decoding: 3x3 max-pool peaks, top 100.
Evaluation: VOC-style AP at IoU 0.5 per class (all-point interpolation), mAP50 = mean over the 3 classes.
Frames: KITTI_5k 160 x 512 (data/kdet.npz). Boxes: [cls, x1, y1, x2, y2] in pixels, cls -1 = padding.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

NC, H, W, S = 3, 160, 512, 4
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_x(u8):
    """uint8 [N, H, W, 3] -> ImageNet-normalised float [N, 3, H, W]."""
    x = u8.permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)


class CenterNet(nn.Module):
    def __init__(self, pretrained=True, unc=False):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        ups, c = [], 512
        for o in (256, 128, 64):
            ups += [nn.ConvTranspose2d(c, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
            c = o
        self.up = nn.Sequential(*ups)

        def head(o, bias=0.0):
            h = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, o, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h
        self.hm, self.wh, self.off = head(NC, -2.19), head(2), head(2)
        self.unc = head(2) if unc else None                    # log-variance of the size (UT v2)

    def forward(self, x):
        f = self.up(self.body(x))
        out = dict(hm=self.hm(f), wh=self.wh(f), off=self.off(f))
        if self.unc is not None:
            out["unc"] = self.unc(f)
        return out


def gaussian_radius(h, w, min_overlap=0.7):
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return max(0, int(min(r1, r2, r3)))


def targets(boxes, dev, weights=None):
    """boxes [N, M, 5] (pixels) -> heat-map [N, C, H/4, W/4], size / offset maps and an index mask; weights [N, M]
    (optional per-box weight, e.g. pseudo-label confidence) multiplies the heat-map peak and the regression mask."""
    n = len(boxes)
    h, w = H // S, W // S
    hm = torch.zeros(n, NC, h, w)
    wh = torch.zeros(n, 2, h, w)
    off = torch.zeros(n, 2, h, w)
    reg = torch.zeros(n, 1, h, w)
    b = boxes.detach().cpu().numpy()
    wt = None if weights is None else weights.detach().cpu().numpy()
    for i in range(n):
        for k in range(b.shape[1]):
            c, x1, y1, x2, y2 = b[i, k]
            if c < 0:
                continue
            x1, x2 = np.clip([x1, x2], 0, W - 1) / S
            y1, y2 = np.clip([y1, y2], 0, H - 1) / S
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0.5 or bh <= 0.5:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ix, iy = int(min(cx, w - 1)), int(min(cy, h - 1))
            r = max(0, gaussian_radius(math.ceil(bh), math.ceil(bw)))
            sg = (2 * r + 1) / 6
            ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
            g = np.exp(-(xs * xs + ys * ys) / (2 * sg * sg))
            peak = 1.0 if wt is None else float(wt[i, k])
            t, bo = min(iy, r), min(h - iy, r + 1)
            l_, ri = min(ix, r), min(w - ix, r + 1)
            patch = hm[i, int(c), iy - t:iy + bo, ix - l_:ix + ri]
            gg = torch.from_numpy(g[r - t:r + bo, r - l_:r + ri]).float() * peak
            hm[i, int(c), iy - t:iy + bo, ix - l_:ix + ri] = torch.maximum(patch, gg)
            wh[i, :, iy, ix] = torch.tensor([bw, bh])
            off[i, :, iy, ix] = torch.tensor([cx - ix, cy - iy])
            reg[i, 0, iy, ix] = max(reg[i, 0, iy, ix].item(), peak)
    return hm.to(dev), wh.to(dev), off.to(dev), reg.to(dev)


def focal(pred_logit, gt, soft=False):
    p = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    if soft:                                                       # quality-focal style for soft targets
        return (F.binary_cross_entropy(p, gt, reduction="none") * (p - gt).abs() ** 2).sum() / \
            max(1.0, float((gt > 0.5).sum()))
    pos = gt.eq(1).float()
    neg = 1 - pos
    lp = torch.log(p) * (1 - p) ** 2 * pos
    ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum()
    return -(lp.sum() + ln.sum()) / max(1.0, float(n))


def det_loss(out, tg, soft=False):
    hm, wh, off, reg = tg
    lh = focal(out["hm"], hm, soft)
    m = reg.sum().clamp_min(1)
    lwh = (F.l1_loss(out["wh"], wh, reduction="none") * reg).sum() / m
    lo = (F.l1_loss(out["off"], off, reduction="none") * reg).sum() / m
    return lh + 0.1 * lwh + lo


@torch.no_grad()
def decode(out, k=100):
    """-> list of [K, 6] tensors (cls, score, x1, y1, x2, y2) in pixels."""
    hm = torch.sigmoid(out["hm"])
    peak = (F.max_pool2d(hm, 3, 1, 1) == hm).float() * hm
    n, c, h, w = peak.shape
    sc, idx = peak.reshape(n, -1).topk(k)
    cls = idx // (h * w)
    pix = idx % (h * w)
    ys, xs = (pix // w).float(), (pix % w).float()
    res = []
    for i in range(n):
        o = out["off"][i].reshape(2, -1)[:, pix[i]]
        s = out["wh"][i].reshape(2, -1)[:, pix[i]]
        cx, cy = (xs[i] + o[0]) * S, (ys[i] + o[1]) * S
        bw, bh = s[0].clamp_min(0) * S, s[1].clamp_min(0) * S
        res.append(torch.stack([cls[i].float(), sc[i], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1))
    return res


def iou(a, b):
    """a [n, 4], b [m, 4] -> [n, m]"""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(2)
    ar = lambda z: (z[:, 2] - z[:, 0]).clamp_min(0) * (z[:, 3] - z[:, 1]).clamp_min(0)  # noqa: E731
    return inter / (ar(a)[:, None] + ar(b)[None] - inter).clamp_min(1e-6)


def map50(dets, gts):
    """dets: list of [K, 6] (cls, score, box); gts: [N, M, 5]. VOC all-point AP at IoU 0.5, mean over classes."""
    aps = []
    for c in range(NC):
        recs, n_gt = [], 0
        for i, d in enumerate(dets):
            g = gts[i][gts[i][:, 0] == c][:, 1:]
            n_gt += len(g)
            dc = d[d[:, 0] == c]
            used = torch.zeros(len(g), dtype=torch.bool)
            for j in dc[:, 1].argsort(descending=True):
                tp = 0
                if len(g):
                    io = iou(dc[j:j + 1, 2:], g)[0]
                    best = io.argmax()
                    if io[best] >= 0.5 and not used[best]:
                        used[best] = True
                        tp = 1
                recs.append((dc[j, 1].item(), tp))
        if n_gt == 0:
            continue
        recs.sort(key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in recs])
        fp = np.cumsum([1 - r[1] for r in recs])
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum()))
    return float(np.mean(aps)) if aps else 0.0


@torch.no_grad()
def evaluate(net, x_u8, gts, dev, bs=32):
    net.eval()
    dets = []
    for i in range(0, len(x_u8), bs):
        dets += [d.cpu() for d in decode(net(to_x(x_u8[i:i + bs].to(dev))))]
    net.train()
    return map50(dets, [g[g[:, 0] >= 0].cpu() for g in gts])


def flip(x, b):
    """horizontal flip of normalised images [N, 3, H, W] and pixel boxes [N, M, 5]."""
    b = b.clone()
    v = b[:, :, 0] >= 0
    x1 = b[:, :, 1].clone()
    b[:, :, 1] = torch.where(v, W - b[:, :, 3], b[:, :, 1])
    b[:, :, 3] = torch.where(v, W - x1, b[:, :, 3])
    return x.flip(-1), b


def strong(x):
    """photometric strong augmentation + cutout (geometry unchanged, boxes stay valid) - STAC style."""
    n, dev = len(x), x.device
    c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.8
    b = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.8
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c + m + b
    x = x + torch.randn_like(x) * 0.1
    for i in range(n):
        for _ in range(3):
            s = int(torch.randint(8, 32, (1,)))
            y0, x0 = int(torch.randint(0, H - s, (1,))), int(torch.randint(0, W - s, (1,)))
            x[i, :, y0:y0 + s, x0:x0 + s] = 0
    return x


def dets_to_boxes(dets, thr, maxb=40, per_class=None):
    """teacher detections -> padded pseudo boxes [N, maxb, 5] and their scores [N, maxb].
    thr: float or per-class tensor."""
    n = len(dets)
    out = torch.full((n, maxb, 5), -1.0)
    sc = torch.zeros(n, maxb)
    for i, d in enumerate(dets):
        d = d.cpu()
        t = thr if isinstance(thr, float) else thr[d[:, 0].long()].cpu()
        keep = d[d[:, 1] >= t][:maxb]
        out[i, :len(keep), 0] = keep[:, 0]
        out[i, :len(keep), 1:] = keep[:, 2:]
        sc[i, :len(keep)] = keep[:, 1]
    return out, sc
