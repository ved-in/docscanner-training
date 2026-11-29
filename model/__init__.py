"""DocScanner model package.

cfg.py loads the model settings; encoder.py and update.py build Rec's recurrent
flow updater; rec.py exposes the rectifier; seg.py defines the U2-Net-P
document localizer.
"""

from .cfg import load
from .rec import Rec
from .seg import U2NetP

__all__ = ["load", "Rec", "U2NetP"]
