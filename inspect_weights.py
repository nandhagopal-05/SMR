import torch
import sys
from pathlib import Path

# Need to ensure the ESOD directory is in the path for unpickling
sys.path.append(str(Path('.').absolute()))

ckpt = torch.load('weights/pretrained/yolov5m.pt', map_location='cpu')
# Assuming ckpt['model'] exists and is the YOLOv5 model
model = ckpt['model']

print('Model class:', type(model))
# Check if model has a .model attribute (YOLOv5 Model wrapper) or is direct
if hasattr(model, 'model'):
    print('Last layer:', model.model[-1])
    print('Number of classes:', model.nc if hasattr(model, 'nc') else 'N/A')
