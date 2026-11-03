"""Small isolated migration check; does not change any deployed model or dataset."""
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path('/srv/system-files/person-recognition')
os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'training/ultralytics-settings')
import yaml
from ultralytics import YOLO

def main():
    assert sys.version_info[:2] == (3, 14)
    check = ROOT / 'training/verification-py314-20261030'
    os.chdir(check)
    original = ROOT / 'state/model-training/datasets/dataset-v0002'
    data = yaml.safe_load((original / 'data.yaml').read_text())
    for split, quota in [('train', 2), ('val', 1)]:
        counts = Counter()
        images = check / 'dataset/images' / split
        labels = check / 'dataset/labels' / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for label in sorted((original / 'labels' / split).glob('*.txt')):
            lines = label.read_text().splitlines()
            if not lines:
                continue
            category = int(lines[0].split()[0])
            if counts[category] >= quota:
                continue
            image = original / 'images' / split / (label.stem + '.jpg')
            shutil.copy2(image, images / image.name)
            shutil.copy2(label, labels / label.name)
            counts[category] += 1
        assert len(counts) == len(data['names']), (split, counts)
        print('CHECK SPLIT', split, dict(counts), flush=True)
    data['path'] = str(check / 'dataset')
    data.pop('test', None)
    config = check / 'data.yaml'
    config.write_text(yaml.safe_dump(data))
    shutil.copy2(ROOT / 'training/models/yolo26n.pt', check / 'yolo26n.pt')
    model = YOLO(str(check / 'yolo26n.pt'))
    model.train(data=str(config), epochs=2, imgsz=640, batch=4, workers=2,
                device=0, project=str(check), name='smoke-' + str(int(time.time())),
                exist_ok=False, plots=False)
    weights = check / 'export-source.pt'
    shutil.copy2(ROOT / 'state/model-training/training-runs/dataset-v0002-yolo26n-20261028T180118Z/weights/best.pt', weights)
    YOLO(str(weights)).export(format='onnx', imgsz=640, batch=3, opset=20,
                             simplify=True, dynamic=False, nms=True, end2end=False, device='cpu')
    print('PY314 TRAINING AND EXPORT PASSED', flush=True)


if __name__ == '__main__':
    main()
