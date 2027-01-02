"""wsod.py - weakly supervised object detection (image-level labels) on KITTI_5k, first-pass check (S).

    python p3/wsod.py --model wsddn     # wsddn oicr pcl mist wsod2
Data: data/kdet.npz (p3/prep_p3kdet.py), 160 x 512; training uses only image-level labels derived from the boxes
(which of Car / Pedestrian / Cyclist occur); boxes are used for evaluation only. Metric: val mAP50 (also CorLoc in
notes). Reference: class-agnostic objectness alone (every proposal scored by its edge-density objectness for every
class). Pass: training loss decreased and mAP50 above that reference.
Proposals (Workshop stand-in for selective search / edge boxes): sliding windows (heights 24 / 48 / 96 px, aspect
0.5 / 1 / 2, stride 16), the 300 with the highest edge-density objectness per frame (Sobel magnitude inside minus
in a surrounding ring). Network: ResNet-18 (ImageNet) to layer3, RoIAlign 7 x 7, two FC 1024 (shared heads).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import batched_nms, nms, roi_align

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from detkit import H, NC, W, iou, map50, to_x  # noqa: E402

NOTES = {
    "wsddn": "WSDDN (Bilen & Vedaldi 2016): classification softmax over classes x detection softmax over proposals, "
             "image score = sum over proposals, BCE with the image labels",
    "oicr": "OICR (Tang et al. 2017): WSDDN + 3 online instance-classifier refinement streams (C + background), "
            "pseudo labels from the previous stream's top proposal per present class (IoU >= 0.5), weighted CE",
    "pcl": "PCL (Tang et al. 2018): refinement with proposal clusters - cluster centres = top proposals per present "
           "class after NMS 0.4 (up to 3), members by IoU >= 0.5, cluster-level loss on the mean member probability",
    "mist": "MIST (Ren et al. 2020): multiple pseudo boxes per class (top 15 % of proposals, NMS 0.2) for the "
            "refinement streams + a box-regression branch trained on them (applied at inference). Workshop: no "
            "Concrete DropBlock",
    "c_midn": "C-MIDN (Gao et al. 2019): two coupled MIDN (WSDDN) branches; the second sees the proposals with the "
              "first branch's top proposal per present class and its IoU >= 0.5 neighbours suppressed; the mean of "
              "both feeds 3 OICR refinement streams",
    "melm": "MELM (Wan et al. 2018) reduced: WSDDN + minimum-entropy term (0.1 x entropy of the per-class proposal "
            "distribution for present classes) + 3 OICR refinement streams. Workshop: no clique partition",
    "c_wsl": "C-WSL (Gao et al. 2018): count-guided - per present class as many pseudo boxes as the image's object "
             "count (counts derived from the boxes, a weak count label), top proposals after NMS 0.3, for 3 OICR "
             "refinement streams",
    "w2f": "W2F (Zhang et al. 2018) reduced: OICR (3 streams) as the weak detector, then pseudo ground-truth mining "
           "on the training images (per present class: the top box and every box >= 0.5 x its score after NMS "
           "0.3, at most 6), and a fully-supervised detector (detkit CenterNet, ImageNet ResNet-18) trained on "
           "the mined boxes for half the budget; the CenterNet is evaluated",
    "casd": "CASD (Huang et al. 2020) reduced: comprehensive attention self-distillation over the flip "
            "transformation - the WSDDN and refinement scores of the image and of its flipped copy (flipped "
            "proposals) are tied by MSE (weight 1) and their average gives the pseudo labels of 3 OICR streams. "
            "Workshop: no multi-scale / layer-wise attention maps",
    "wsod2": "WSOD2 (Zeng et al. 2019): OICR whose pseudo-label weights combine top-down scores with bottom-up "
             "evidence (proposal objectness), the mix moving from bottom-up to top-down over training. Workshop: "
             "edge-density objectness as the bottom-up evidence (paper: superpixel straddling, edges, contrast)",
}


def proposals(x, keep=300):
    """x normalised [N, 3, H, W] -> boxes [N, keep, 4] (pixels) and objectness [N, keep]."""
    dev = x.device
    g = x.mean(1, keepdim=True)
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev).view(1, 1, 3, 3)
    mag = (F.conv2d(g, k, padding=1) ** 2 + F.conv2d(g, k.transpose(2, 3), padding=1) ** 2).sqrt()[:, 0]
    ii = F.pad(mag.cumsum(1).cumsum(2), (1, 0, 1, 0))                                    # integral image
    cy, cx = torch.meshgrid(torch.arange(8, H, 16, device=dev), torch.arange(8, W, 16, device=dev), indexing="ij")
    bs = []
    for h in (24, 48, 96):
        for asp in (0.5, 1.0, 2.0):
            w = h * asp
            bs.append(torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).reshape(-1, 4))
    b = torch.cat(bs)
    b[:, 0::2] = b[:, 0::2].clamp(0, W - 1)
    b[:, 1::2] = b[:, 1::2].clamp(0, H - 1)
    b = b[((b[:, 2] - b[:, 0]) > 8) & ((b[:, 3] - b[:, 1]) > 8)]

    def box_sum(bx):
        x1, y1, x2, y2 = (bx[:, i].long() for i in range(4))
        return ii[:, y2, x2] - ii[:, y1, x2] - ii[:, y2, x1] + ii[:, y1, x1]
    area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None]
    ring = b.clone()
    mw, mh = (b[:, 2] - b[:, 0]) * 0.25, (b[:, 3] - b[:, 1]) * 0.25
    ring[:, 0], ring[:, 2] = (b[:, 0] - mw).clamp(0, W - 1), (b[:, 2] + mw).clamp(0, W - 1)
    ring[:, 1], ring[:, 3] = (b[:, 1] - mh).clamp(0, H - 1), (b[:, 3] + mh).clamp(0, H - 1)
    inner = box_sum(b)
    outer = box_sum(ring) - inner
    ra = ((ring[:, 2] - ring[:, 0]) * (ring[:, 3] - ring[:, 1]))[None] - area
    obj = inner / area - outer / ra.clamp_min(1)
    top = obj.topk(keep, 1).indices
    return b[top], obj.gather(1, top)


class Net(nn.Module):
    def __init__(self, k_ref=3, reg=False):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(256 * 49, 1024), nn.ReLU(), nn.Dropout(0.3),
                                nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.3))
        self.cls, self.det = nn.Linear(1024, NC), nn.Linear(1024, NC)
        self.ref = nn.ModuleList([nn.Linear(1024, NC + 1) for _ in range(k_ref)])
        self.reg = nn.Linear(1024, 4) if reg else None

    def forward(self, x, boxes):
        f = self.body(x)
        rois = torch.cat([torch.cat([torch.full((len(b), 1), float(i), device=x.device), b], 1)
                          for i, b in enumerate(boxes)])
        h = self.fc(roi_align(f, rois, 7, 1 / 16, aligned=True))
        self.h = h
        n, p = len(boxes), boxes.shape[1]
        c = F.softmax(self.cls(h), 1).view(n, p, NC)
        d = F.softmax(self.det(h).view(n, p, NC), 1)
        refs = [F.softmax(r(h), 1).view(n, p, NC + 1) for r in self.ref]
        reg = self.reg(h).view(n, p, 4) if self.reg is not None else None
        return c * d, refs, reg


def pseudo(prev, boxes, labels, mode, w_bu=None, alpha=1.0, counts=None):
    """prev [N, P, C] class scores -> targets [N, P] (C = background) and weights [N, P]; for 'mist' also boxes."""
    n, p, _ = prev.shape
    tgt = torch.full((n, p), NC, dtype=torch.long, device=prev.device)
    wt = torch.zeros(n, p, device=prev.device)
    gts = []
    for i in range(n):
        best_iou = torch.zeros(p, device=prev.device)
        gb = []
        for c in torch.where(labels[i] > 0)[0]:
            sc = prev[i, :, c]
            if w_bu is not None:
                sc = alpha * sc / sc.max().clamp_min(1e-6) + (1 - alpha) * w_bu[i]
            if mode == "mist":
                k = max(1, int(0.15 * p))
                top = sc.topk(k).indices
                keep = top[nms(boxes[i][top], sc[top], 0.2)]
            elif mode == "count":
                top = sc.topk(min(50, p)).indices
                keep = top[nms(boxes[i][top], sc[top], 0.3)][: max(1, int(counts[i, c]))]
            elif mode == "pcl":
                top = sc.topk(min(10, p)).indices
                keep = top[nms(boxes[i][top], sc[top], 0.4)][:3]
            else:
                keep = sc.argmax()[None]
            for j in keep:
                io = iou(boxes[i], boxes[i][j][None])[:, 0]
                upd = io > best_iou
                sel = upd & (io >= 0.5)
                tgt[i, sel] = c
                wt[i, sel] = prev[i, j, c].detach()
                best_iou = torch.where(upd, io, best_iou)
                gb.append(torch.cat([boxes[i][j], c.float()[None]]))
        bg = best_iou < 0.5
        wt[i, bg] = prev[i].max(0).values.max().detach() if len(gb) else 0.0
        gts.append(torch.stack(gb) if gb else torch.zeros(0, 5, device=prev.device))
    return tgt, wt, gts


def deltas(b, g):
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    gw, gh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
    return torch.stack([((g[:, 0] + g[:, 2]) - (b[:, 0] + b[:, 2])) / 2 / bw,
                        ((g[:, 1] + g[:, 3]) - (b[:, 1] + b[:, 3])) / 2 / bh,
                        torch.log(gw / bw), torch.log(gh / bh)], 1)


def apply_deltas(b, d):
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    cx, cy = (b[:, 0] + b[:, 2]) / 2 + d[:, 0] * bw, (b[:, 1] + b[:, 3]) / 2 + d[:, 1] * bh
    w, h = bw * d[:, 2].clamp(-2, 2).exp(), bh * d[:, 3].clamp(-2, 2).exp()
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def to_dets(boxes, scores):
    """boxes [P, 4], scores [P, C] -> [K, 6] after per-class NMS 0.4, top 100."""
    p = len(boxes)
    cls = torch.arange(NC, device=boxes.device).repeat(p)
    bb = boxes.repeat_interleave(NC, 0)
    sc = scores.reshape(-1)
    keep = batched_nms(bb, sc, cls, 0.4)[:100]
    return torch.cat([cls[keep, None].float(), sc[keep, None], bb[keep]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-min", type=float, default=150)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"wsod_{m}", "WSL_A", "S-train", a.max_min)
    try:
        z = np.load(DATA / "kdet.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    xtr, btr = torch.from_numpy(z["x_train"]), torch.from_numpy(z["b_train"])
    xva, bva = torch.from_numpy(z["x_val"]), torch.from_numpy(z["b_val"])
    cnt = torch.stack([torch.bincount(b[b[:, 0] >= 0][:, 0].long(), minlength=NC) for b in btr]).float()
    lab = cnt.clamp(max=1)
    try:
        net = Net(k_ref=0 if m == "wsddn" else 3, reg=m == "mist").to(dev)
    except Exception as e:
        return finish(run, "blocked", f"backbone weights: {type(e).__name__}", notes=NOTES[m])
    cls2, det2 = nn.Linear(1024, NC).to(dev), nn.Linear(1024, NC).to(dev)
    opt = torch.optim.SGD(list(net.parameters()) + (list(cls2.parameters()) + list(det2.parameters())
                          if m == "c_midn" else []), 1e-3, momentum=0.9, weight_decay=5e-4)
    step = 0
    for step in range(a.steps):
        i = rng.choice(len(xtr), a.bs)
        x = to_x(xtr[i].to(dev))
        if rng.random() < 0.5:
            x = x.flip(-1)
        y = lab[i].to(dev)
        with torch.no_grad():
            boxes, obj = proposals(x)
        sc, refs, reg = net(x, boxes)
        img = sc.sum(1).clamp(1e-6, 1 - 1e-6)
        loss = F.binary_cross_entropy(img, y)
        prev = sc
        if m == "casd":
            bf = boxes.clone()
            bf[..., 0], bf[..., 2] = x.shape[-1] - 1 - boxes[..., 2], x.shape[-1] - 1 - boxes[..., 0]
            scf, refsf, _ = net(x.flip(-1), bf)
            loss = loss + F.binary_cross_entropy(scf.sum(1).clamp(1e-6, 1 - 1e-6), y) + F.mse_loss(sc, scf) + \
                sum(F.mse_loss(r_, rf_) for r_, rf_ in zip(refs, refsf))
            prev = (sc + scf) / 2
        if m == "c_midn":
            n_, p_ = boxes.shape[:2]
            dl2 = det2(net.h).view(n_, p_, NC)
            with torch.no_grad():
                sup = torch.zeros(n_, p_, NC, dtype=torch.bool, device=dev)
                for i_ in range(n_):
                    for c in torch.where(y[i_] > 0)[0]:
                        j_ = sc[i_, :, c].argmax()
                        sup[i_, :, c] = iou(boxes[i_], boxes[i_][j_][None])[:, 0] >= 0.5
            sc2 = F.softmax(cls2(net.h), 1).view(n_, p_, NC) * F.softmax(dl2.masked_fill(sup, -1e4), 1)
            loss = loss + F.binary_cross_entropy(sc2.sum(1).clamp(1e-6, 1 - 1e-6), y)
            prev = (sc + sc2) / 2
        if m == "melm":
            pd = sc / sc.sum(1, keepdim=True).clamp_min(1e-6)
            ent = -(pd * pd.clamp_min(1e-8).log()).sum(1)
            loss = loss + 0.1 * (ent * y).sum() / y.sum().clamp_min(1)
        bu = None
        if m == "wsod2":
            o = obj - obj.min(1, keepdim=True).values
            bu = o / o.max(1, keepdim=True).values.clamp_min(1e-6)
        for k, r in enumerate(refs):
            alpha = min(1.0, step / (0.5 * a.steps)) if m == "wsod2" else 1.0
            mode = {"mist": "mist", "pcl": "pcl", "c_wsl": "count"}.get(m, "oicr")       # w2f: OICR first
            tgt, wt, gts = pseudo(prev.detach(), boxes, y, mode, bu, alpha, counts=cnt[i].to(dev))
            lp = -torch.log(r.gather(2, tgt[..., None])[..., 0].clamp_min(1e-6))
            if m == "pcl":                                                 # cluster-level loss for fg members
                fg = tgt < NC
                lc = 0
                for i_ in range(len(tgt)):
                    for c in tgt[i_][fg[i_]].unique():
                        mem = fg[i_] & (tgt[i_] == c)
                        lc = lc - wt[i_][mem].mean() * torch.log(r[i_, mem, c].mean().clamp_min(1e-6))
                loss = loss + (lc + (lp * wt * (~fg)).sum()) / tgt.numel() * 10
            else:
                loss = loss + (lp * wt).mean()
            if m == "mist" and k == len(refs) - 1:
                lr = 0
                for i_ in range(len(boxes)):
                    if len(gts[i_]) == 0:
                        continue
                    io = iou(boxes[i_], gts[i_][:, :4])
                    best, j = io.max(1)
                    pos = best >= 0.5
                    if pos.any():
                        lr = lr + F.smooth_l1_loss(reg[i_][pos], deltas(boxes[i_][pos], gts[i_][j[pos], :4]))
                loss = loss + lr
            prev = r[..., :NC] if m != "casd" else (r[..., :NC] + refsf[k][..., :NC].detach()) / 2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    net.eval()
    dets, base, corloc = [], [], []
    with torch.no_grad():
        for j in range(0, len(xva), 8):
            x = to_x(xva[j:j + 8].to(dev))
            boxes, obj = proposals(x)
            sc, refs, reg = net(x, boxes)
            final = sc if not refs else sum(r[..., :NC] for r in refs) / len(refs)
            for i_ in range(len(x)):
                bx = apply_deltas(boxes[i_], reg[i_]) if reg is not None else boxes[i_]
                dets.append(to_dets(bx, final[i_]).cpu())
                o = obj[i_] - obj[i_].min()
                base.append(to_dets(boxes[i_], (o / o.max().clamp_min(1e-6))[:, None].expand(-1, NC)).cpu())
                g = bva[j + i_]
                g = g[g[:, 0] >= 0]
                for c in g[:, 0].unique():
                    top = bx[final[i_][:, int(c)].argmax()].cpu()
                    corloc.append(float(iou(top[None], g[g[:, 0] == c][:, 1:]).max() >= 0.5))
    gts = [g[g[:, 0] >= 0] for g in bva]
    val, ref = map50(dets, gts), map50(base, gts)
    if m == "w2f":                                              # weak -> full: mine pseudo GT, train CenterNet
        from detkit import CenterNet, det_loss, evaluate, targets
        mined = torch.full((len(xtr), 24, 5), -1.0)
        with torch.no_grad():
            for j in range(0, len(xtr), 8):
                x = to_x(xtr[j:j + 8].to(dev))
                boxes, _ = proposals(x)
                sc, refs, reg = net(x, boxes)
                final = sum(r[..., :NC] for r in refs) / len(refs)
                for i_ in range(len(x)):
                    rows = []
                    for c in torch.where(lab[j + i_] > 0)[0]:
                        s_ = final[i_][:, c]
                        keep = nms(boxes[i_], s_, 0.3)
                        keep = keep[s_[keep] >= 0.5 * s_[keep[0]]][:6]
                        for k_ in keep:
                            rows.append(torch.cat([c.float()[None].cpu(), boxes[i_][k_].cpu()]))
                    if rows:
                        rr = torch.stack(rows)[:24]
                        mined[j + i_, :len(rr)] = rr
        det = CenterNet().to(dev)
        od = torch.optim.AdamW(det.parameters(), 2e-4, weight_decay=1e-4)
        for k_ in range(a.steps // 2):
            i = rng.choice(len(xtr), 8)
            l_ = det_loss(det(to_x(xtr[i].to(dev))), targets(mined[i], dev))
            od.zero_grad()
            l_.backward()
            od.step()
            if k_ % 25 == 0:
                run.log(step + 1 + k_, loss_det=l_.item())
        val = evaluate(det, xva, bva, dev)
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, mAP50 above objectness alone" if ok else ("no loss decrease" if not conv else
                                                                   "mAP50 not above objectness alone")
    finish(run, "pass" if ok else "fail", reason, "val mAP50 (Car, Pedestrian, Cyclist)", val, ref,
           NOTES[m] + f"; CorLoc (val, present classes) {np.mean(corloc):.3f}; {len(xtr)} train frames with "
           f"image-level labels, {step + 1} steps")


if __name__ == "__main__":
    main()
