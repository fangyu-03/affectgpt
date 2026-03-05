"""
Controlled imports to avoid circular import during registry registration.
1) Import base classes first (BaseModel, etc.)
2) Then import model implementations that register themselves.
"""
# ---- base / common ----
from .base_model import BaseModel  # noqa: F401

# If you have other base classes, add them here explicitly, e.g.:
# from .blip2 import Blip2Base

# ---- then import actual models (registration side-effects) ----
# Import only what you need; add more if other architectures are used.
from . import affectgpt  # noqa: F401
from . import affectgpt_mef  # noqa: F401 方向二 LoRA-MEF
