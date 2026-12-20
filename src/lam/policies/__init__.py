"""Custom policies for LeRobot.

Importing this package registers the policy config classes with LeRobot's
``PreTrainedConfig`` registry, so importing ``lam.policies`` before calling
``make_policy`` / ``make_policy_config`` is enough to use them.
"""

from .smolvla import SmolVLAConfig as SmolVLAConfig
from .smolvla import SmolVLAPolicy as SmolVLAPolicy
from .smolvla import make_smolvla_lam_pre_post_processors as make_smolvla_lam_pre_post_processors
from .smolvla_roboeval import SmolVLARoboEvalConfig as SmolVLARoboEvalConfig
from .smolvla_roboeval import SmolVLARoboEvalPolicy as SmolVLARoboEvalPolicy

__all__ = [
    "SmolVLAConfig",
    "SmolVLAPolicy",
    "SmolVLARoboEvalConfig",
    "SmolVLARoboEvalPolicy",
    "make_smolvla_lam_pre_post_processors",
]
