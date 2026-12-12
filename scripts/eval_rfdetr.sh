#!/bin/sh
# Evaluate a trained RF-DETR checkpoint exactly like v3:
#   detections on Seraphim val/test, COCO drone-free test photos and the external set,
#   threshold picked on val, one scorer for everything, ONNX export and parity check.
# Usage: sh scripts/eval_rfdetr.sh models/drone-rfdetr-small.pth small
set -eu
W=${1:-models/drone-rfdetr-small.pth}
NAME=${2:-small}
PY=${PY:-.venv-rfdetr/bin/python}
DEVICE=${DEVICE:-cpu}  # CPU by default, so the GPU stays free for other jobs
P=results_rfdetr/preds
mkdir -p "$P" results_rfdetr

for s in seraphim_val:data/subset_v2/val/images seraphim_test:data/subset_v2/test/images \
         coco_neg:data/negatives/images external:data/external_svanstrom/images; do
  n=${s%%:*}; img=${s#*:}
  [ -f "$P/$n.json" ] || $PY -m dronedet.rfdetr_detect predict --weights "$W" --images "$img" --out "$P/$n.json" --device "$DEVICE"
done

$PY scripts/pick_threshold.py --preds "$P/seraphim_val.json" --out results_rfdetr/val_threshold.json
T=$($PY -c "import json; print(json.load(open('results_rfdetr/val_threshold.json'))['threshold'])")
echo "threshold picked on val: $T"

$PY scripts/score_predictions.py --name "rfdetr_$NAME" --threshold "$T" \
  --seraphim-val "$P/seraphim_val.json" --seraphim-test "$P/seraphim_test.json" \
  --coco-neg "$P/coco_neg.json" --external "$P/external.json" --out results_rfdetr/metrics.json
cp results_rfdetr/metrics.json results_external/rfdetr.json

# ONNX: export, then check it scores the same as PyTorch on the first 1,000 test images.
ONNX=models/drone-rfdetr-$NAME.onnx
[ -f "$ONNX" ] || $PY -m dronedet.rfdetr_detect export --weights "$W" --out "$ONNX"
$PY -m dronedet.rfdetr_detect predict --onnx "$ONNX" --images data/subset_v2/test/images --limit 1000 \
  --out "$P/seraphim_test_onnx_1000.json"
$PY - "$P" "$T" <<'EOF'
import json, sys
sys.path.insert(0, ".")
from pathlib import Path
from dronedet.scoring import coco_map, load_ground_truth
p, t = Path(sys.argv[1]), float(sys.argv[2])
onnx = json.loads((p / "seraphim_test_onnx_1000.json").read_text())["preds"]
torch = json.loads((p / "seraphim_test.json").read_text())["preds"]
gt = load_ground_truth(Path("data/subset_v2/test/images"))
gt = {n: gt[n] for n in onnx}
out = {"images": len(gt), "pytorch": coco_map(gt, {n: torch[n] for n in gt}), "onnx_cpu": coco_map(gt, onnx)}
Path("results_rfdetr/onnx_parity.json").write_text(json.dumps(out, indent=2) + "\n")
print(out)
EOF
