"""lam RL algorithms.

Importing this package registers all algorithm configs with LeRobot's
``RLAlgorithmConfig`` registry.
"""

from .awr import AWRAlgorithm as AWRAlgorithm
from .awr import AWRConfig as AWRConfig
from .base import LamRLAlgorithm as LamRLAlgorithm
from .configs import LamAlgorithmConfig as LamAlgorithmConfig
from .factory import get_algorithm_class as get_algorithm_class
from .factory import make_algorithm as make_algorithm
from .factory import make_algorithm_config as make_algorithm_config
from .grpo import GRPOAlgorithm as GRPOAlgorithm
from .grpo import GRPOConfig as GRPOConfig
from .policy_api import policy_log_prob as policy_log_prob
from .ppo import PPOAlgorithm as PPOAlgorithm
from .ppo import PPOConfig as PPOConfig
from .recap import RECAPAlgorithm as RECAPAlgorithm
from .recap import RECAPConfig as RECAPConfig

__all__ = [
    "AWRAlgorithm",
    "AWRConfig",
    "GRPOAlgorithm",
    "GRPOConfig",
    "LamAlgorithmConfig",
    "LamRLAlgorithm",
    "PPOAlgorithm",
    "PPOConfig",
    "RECAPAlgorithm",
    "RECAPConfig",
    "get_algorithm_class",
    "make_algorithm",
    "make_algorithm_config",
    "policy_log_prob",
]
