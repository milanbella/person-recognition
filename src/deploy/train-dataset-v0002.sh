#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/srv/system-files/person-recognition
TRAINING="$ROOT/training"
DATASET="$ROOT/state/model-training/datasets/dataset-v0002"
RUNS="$ROOT/state/model-training/training-runs"
PYTHON="$TRAINING/.venv/bin/python"

if [[ "$(id -un)" != ovie ]]; then
    echo 'Run this script as ovie, not root.' >&2
    exit 1
fi
if systemctl is-active --quiet person-recognition-live.service; then
    echo 'Stop person-recognition-live.service before training to avoid GPU contention.' >&2
    exit 1
fi
[[ -x "$PYTHON" && -f "$DATASET/data.yaml" ]] || {
    echo 'Training interpreter or dataset is missing.' >&2
    exit 1
}
exec 9>"$TRAINING/.training.lock"
flock -n 9 || { echo 'Another scripted training run is active.' >&2; exit 1; }

export PYTHONUNBUFFERED=1
export YOLO_CONFIG_DIR="$TRAINING/ultralytics-settings"
export PATH="$TRAINING/.venv/bin:$PATH"
mkdir -p "$RUNS" "$TRAINING/logs" "$TRAINING/models"
NAME="dataset-v0002-yolo26n-$(date -u +%Y%m%dT%H%M%SZ)"
[[ ! -e "$RUNS/$NAME" ]] || { echo 'Run already exists; try again later.' >&2; exit 1; }
LOG="$TRAINING/logs/$NAME.log"

train() {
    "$PYTHON" - "$DATASET" <<'PY'
import pathlib
import re
import sys
import torch
import yaml

root = pathlib.Path(sys.argv[1])
config = yaml.safe_load((root / 'data.yaml').read_text())
assert pathlib.Path(config['path']).resolve() == root.resolve(), 'Wrong dataset root'
names = config['names']
labels = names.values() if isinstance(names, dict) else names
assert all(re.fullmatch(r'[0-9]{3,}_.+', name) for name in labels), 'Incompatible product class names'
for split in ('train', 'val'):
    images = list((root / config[split]).glob('*.jpg'))
    assert images, f'Empty {split} split'
    assert all((root / 'labels' / split / (p.stem + '.txt')).is_file() for p in images), 'Missing labels'
    print(f'{split}: {len(images)} images')
assert torch.cuda.is_available(), 'CUDA is not available'
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__)
PY
    echo "New run: $RUNS/$NAME"
    echo "Console log: $LOG"
    echo 'Services will not be started or stopped by this script.'
    # Ultralytics downloads the pretrained base here if it is not already present.
    cd "$TRAINING/models"
    "$TRAINING/.venv/bin/yolo" detect train \
        model=yolo26n.pt \
        data="$DATASET/data.yaml" \
        imgsz=640 \
        epochs=100 \
        patience=20 \
        batch=8 \
        workers=8 \
        device=0 \
        project="$RUNS" \
        name="$NAME" \
        exist_ok=False
    echo "Training finished. Best checkpoint: $RUNS/$NAME/weights/best.pt"
    echo 'Services remain in their previous state; restart them when ready.'
}

train 2>&1 | tee "$LOG"
