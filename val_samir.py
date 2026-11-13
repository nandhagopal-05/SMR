import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ESOD_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ESOD_ROOT))

from models.common import HeatMapParser
from proposed_modules.samir_parser import apply_samir


# Preserve original ESOD slicing implementations.
_original_fast = HeatMapParser.ada_slicer_fast
_original_regular = HeatMapParser.ada_slicer


def samir_fast(self, mask_pred, ratio=8, threshold=0.3):
    refined = apply_samir(mask_pred)
    return _original_fast(self, refined, ratio, threshold)


def samir_regular(self, mask_pred, ratio=8, threshold=0.3):
    refined = apply_samir(mask_pred)
    return _original_regular(self, refined, ratio, threshold)


# Patch the original parser class, including checkpoint-loaded instances.
HeatMapParser.ada_slicer_fast = samir_fast
HeatMapParser.ada_slicer = samir_regular

print("[SAMIR] Parameter-free refinement enabled.")
print("[SAMIR] Original ESOD checkpoint weights will be retained.")

# Execute the original ESOD validation CLI with the supplied arguments.
runpy.run_module("test", run_name="__main__")
