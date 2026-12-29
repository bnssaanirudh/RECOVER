from __future__ import annotations
import numpy as np
from .base import BaseBackend

class TEPBackend(BaseBackend):
    """Adapter contract for the real Tennessee Eastman implementation.

    IMPORTANT:
    This starter kit intentionally does not pretend a specific third-party TEP API.
    Wire your chosen, verified TEP simulator here after checking:
      1) fault injection at arbitrary times,
      2) controllable setpoints / manipulated variables,
      3) shutdown/safety limits,
      4) repeatable seeding,
      5) closed-loop regulatory layer.
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Real TEP backend not wired yet. Use SyntheticProcessBackend for pipeline "
            "smoke tests, then follow PROMPTS.md -> Prompt 3 to implement this adapter."
        )
