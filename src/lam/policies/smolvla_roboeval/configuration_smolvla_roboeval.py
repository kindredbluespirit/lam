"""Configuration for the RoboEval-adapted SmolVLA policy (`smolvla_roboeval`).

This policy keeps the SmolVLA backbone (SmolVLM2 VLM + reduced-width action expert) and
replaces SmolVLA's text-prompt / single-state-token interface with the RoboEval interface
and the conditioning + value-head design of Ilia Larchenko's RoboEvalSolution:

* no text prompt: a learned task token + task AdaRMS channel and an advantage token +
  advantage AdaRMS channel in the action expert
* 30-D RoboEval state tokenized as 2 continuous + 30 per-dimension bin/sincos tokens
* 30-step, 14-D ee-delta action chunks at 20 Hz
* value heads on a learned query token (success / completion / stage / behaviour-to-go)
  with late elapsed-time fusion
* a WM-flow Q-residual + future-completion head on a query token at the tail of the action
  suffix, trained with the prefix heads' stop-gradient predictions as the value baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig

# RoboEval action / state / task constants (mirrors Ilia's RoboEvalSolution constants.py).
ACTION_DIM = 14  # 2 x (3 pos + 3 rotvec) + 2 grippers, ee-delta
ACTION_HORIZON = 30  # 1.5 s at 20 Hz
STATE_DIM = 30  # 14 arm joints + 2 grippers + 14 arm velocities
NUM_TASKS = 8
NUM_STAGES = 5
TOGO_HEAD_WIDTH = 11  # time, cpl, jpl, opl, scc, ecc, sc, mjj, mcj, bavd, bgvd
WM_VECTOR_DIM = 1 + NUM_STAGES + TOGO_HEAD_WIDTH  # 17


@PreTrainedConfig.register_subclass("smolvla_roboeval")
@dataclass
class SmolVLARoboEvalConfig(PreTrainedConfig):
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = ACTION_HORIZON
    n_action_steps: int = ACTION_HORIZON

    # RoboEval dimensions.
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    max_state_dim: int = STATE_DIM
    max_action_dim: int = ACTION_DIM

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Model-side camera names. The LeRobot batch keys are looked up as
    # ``observation.images.<name>`` first, then as the bare ``<name>``.
    image_keys: tuple[str, ...] = (
        "head_rgb",
        "front_rgb",
        "external_rgb",
        "left_rgb",
        "right_rgb",
    )
    resize_imgs_with_padding: tuple[int, int] | None = (512, 512)
    empty_cameras: int = 0

    # Backbone.
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    vlm_config: dict | None = None  # optional transformers SmolVLMConfig dict (for offline/tiny tests)
    load_vlm_weights: bool = False
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    attention_mode: str = "cross_attn"
    num_vlm_layers: int = 16
    num_expert_layers: int = -1
    self_attn_every_n_layers: int = 2
    expert_width_multiplier: float = 0.75
    min_period: float = 4e-3
    max_period: float = 4.0

    # Flow matching / inference.
    num_steps: int = 10
    use_cache: bool = True

    # Task / state / conditioning.
    num_tasks: int = NUM_TASKS
    state_num_bins: int = 256
    state_velocity_dims: tuple[int, int] = (16, 30)
    state_sincos_dim: int = 256
    state_sincos_min_period: float = 0.01
    state_sincos_max_period: float = 4.0
    token_init_std: float = 0.02

    advantage_conditioning: bool = True
    neutral_prob_at_zero: float = 0.5
    neutral_prob_at_max: float = 0.1
    max_adv_for_neutral: float = 2.0
    use_cfg: bool = False
    cfg_weight: float = 1.5

    # Value / Q heads.
    num_stage_outputs: int = NUM_STAGES
    togo_head_width: int = TOGO_HEAD_WIDTH
    wm_vector_dim: int = WM_VECTOR_DIM
    aux_time_max_steps: float = 800.0
    aux_time_num_freqs: int = 8
    aux_time_hidden: int = 256

    # Loss weights (Ilia's RoboEval recipe).
    success_loss_weight: float = 0.1
    completion_loss_weight: float = 0.1
    stage_loss_weight: float = 0.05
    togo_loss_weight: float = 0.05
    wm_flow_vector_loss_weight: float = 0.05
    wm_flow_success_loss_weight: float = 0.05
    wm_flow_completion_loss_weight: float = 0.05
    wm_flow_t_max: float = 0.5

    # Optimizer presets.
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0
    optimizer_fused: bool | None = None
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    compile_model: bool = False
    compile_mode: str = "max-autotune"

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) must be <= chunk_size ({self.chunk_size})."
            )
        if self.state_dim != self.max_state_dim:
            raise ValueError("RoboEval state tokens use the native state_dim; max_state_dim must equal state_dim.")
        if self.action_dim != self.max_action_dim:
            raise ValueError("RoboEval actions use the native action_dim; max_action_dim must equal action_dim.")
        if self.num_stage_outputs != NUM_STAGES:
            raise ValueError(f"RoboEval has {NUM_STAGES} stage outputs, got {self.num_stage_outputs}.")
        if self.togo_head_width != TOGO_HEAD_WIDTH:
            raise ValueError(f"RoboEval togo head width is {TOGO_HEAD_WIDTH}, got {self.togo_head_width}.")
        if self.wm_vector_dim != 1 + self.num_stage_outputs + self.togo_head_width:
            raise ValueError(
                f"wm_vector_dim ({self.wm_vector_dim}) != 1 + num_stage_outputs + togo_head_width "
                f"({1 + self.num_stage_outputs + self.togo_head_width})."
            )
        v0, v1 = self.state_velocity_dims
        if not 0 <= v0 < v1 <= self.state_dim:
            raise ValueError(f"state_velocity_dims {self.state_velocity_dims} is outside state_dim {self.state_dim}.")
        if self.max_adv_for_neutral <= 0:
            raise ValueError("max_adv_for_neutral must be positive.")
        if not 0.0 <= self.neutral_prob_at_max <= 1.0 or not 0.0 <= self.neutral_prob_at_zero <= 1.0:
            raise ValueError("neutral advantage probabilities must be in [0, 1].")
        if self.num_steps < 1:
            raise ValueError("num_steps must be >= 1.")

    def validate_features(self) -> None:
        if self.input_features is None:
            raise ValueError("`input_features` must be resolved before `validate_features()` is called.")
        if not any(ft.type is FeatureType.VISUAL for ft in self.input_features.values()):
            raise ValueError("RoboEval SmolVLA requires at least one camera feature.")
        if self.output_features is None or self.action_feature is None:
            raise ValueError("RoboEval SmolVLA requires an ACTION output feature.")
        state_feature = self.robot_state_feature
        if state_feature is not None and state_feature.shape != (self.state_dim,):
            raise ValueError(
                f"RoboEval SmolVLA expects a {self.state_dim}-D state, got feature shape {state_feature.shape}."
            )
        if self.action_feature.shape != (self.action_dim,):
            raise ValueError(
                f"RoboEval SmolVLA expects {self.action_dim}-D actions, got feature shape "
                f"{self.action_feature.shape}."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
            fused=self.optimizer_fused,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
