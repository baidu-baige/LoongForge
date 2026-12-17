"""Compatibility names for old imports; algorithms live in the generic backend."""
from .morphology import SIDES, get_backend
ARM_CAP=3.0
FINGER_CAP=.1

def __getattr__(name):
    return getattr(get_backend('panda'), name)
