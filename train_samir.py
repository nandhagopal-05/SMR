# Copyright (c) Alibaba, Inc. and its affiliates.
import sys
import os
from pathlib import Path

# Add root project path to sys.path so proposed_modules can be imported
sys.path.insert(0, str(Path(__file__).parent.parent.parent.absolute()))
sys.path.insert(0, str(Path(__file__).parent.absolute()))

import torch
from proposed_modules.samir_parser import SAMIRHeatMapParser
import models.yolo as yolo_module
from models.yolo import Model

# Patch Model initialization to auto-inject SAMIR module into HeatMapParser layers
original_model_init = Model.__init__

def samir_model_init(self, *args, **kwargs):
    original_model_init(self, *args, **kwargs)
    # Post-process layers to swap HeatMapParser with SAMIRHeatMapParser
    for i, m in enumerate(self.model):
        if 'HeatMapParser' in type(m).__name__ and not isinstance(m, SAMIRHeatMapParser):
            print(f"[SAMIR] Upgrading layer {i} ({type(m).__name__}) to SAMIRHeatMapParser...")
            device = next(m.parameters()).device if list(m.parameters()) else torch.device('cpu')
            new_parser = SAMIRHeatMapParser(
                c=m.c,
                ratio=m.ratio,
                threshold=m.threshold,
                mask_only=getattr(m, 'mask_only', False),
                cluster_only=getattr(m, 'cluster_only', False)
            ).to(device)

            # Preserve properties
            new_parser.i = m.i
            new_parser.f = m.f
            new_parser.type = 'proposed_modules.samir_parser.SAMIRHeatMapParser'
            new_parser.np = sum([p.numel() for p in new_parser.parameters()])
            self.model[i] = new_parser

Model.__init__ = samir_model_init

# Import and execute train.py entrypoint
if __name__ == '__main__':
    import train
    train.main() if hasattr(train, 'main') else None
