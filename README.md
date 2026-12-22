# WSL_Det_WSDDN

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.detection` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI_5k 160 x 512, image-level labels derived from the boxes (boxes only for evaluation) |
| Verdict | **pass** - converged, mAP50 above objectness alone |
| Metric | val mAP50 (Car, Pedestrian, Cyclist) = **0.0017** (reference: chance / trivial baseline = 0.0002) |
| Training loss, first 10 % → last 10 % | 0.44499 → 0.17652 |
| Compute | 0.044 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

WSDDN (Bilen & Vedaldi 2016): classification softmax over classes x detection softmax over proposals, image score = sum over proposals, BCE with the image labels; CorLoc (val, present classes) 0.035; 5011 train frames with image-level labels, 6000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsod.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsod.py --model wsddn
python - <<'EOF'
import json; print(json.load(open("runs/wsod_wsddn/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
