#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
SmolVLA:

[Paper](https://huggingface.co/papers/2506.01844)

Designed by Hugging Face.

Install smolvla extra dependencies:
```bash
pip install -e ".[smolvla]"
```

Example of finetuning the smolvla pretrained model (`smolvla_base`):
```bash
lerobot-train \
--policy.path=lerobot/smolvla_base \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of finetuning a smolVLA. SmolVLA is composed of a pretrained VLM,
and an action expert.
```bash
lerobot-train \
--policy.type=smolvla \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of using the smolvla pretrained model outside LeRobot training framework:
```python
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
```

"""

import copy
import math
from collections import deque
from typing import Any, Unpack

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.configs import FeatureType
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.feature_spec import FeatureSpec
from lerobot.utils.import_utils import require_package

from lerobot.policies.common.flow_matching import (
    FlowConvention,
    euler_integrate,
    make_flow_matching_inputs,
    sample_noise,
    sample_time_beta,
)
from lerobot.policies.common.vla_utils import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)
from lerobot.policies.pretrained import PreTrainedPolicy, RTCActionSelectKwargs
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.utils import (
    populate_queues,
)
from .configuration_smolvla import SmolVLAConfig
from .smolvlm_with_expert import SmolVLMValueExpert, SmolVLMWithExpertModel


def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def safe_arcsin(value):
    # This ensures that the input stays within
    # [−1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):
    # Directly inverts the gripper_from_angular function.
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


def two_hot_encode(values: Tensor, min_val: float, max_val: float, num_bins: int) -> Tensor:
    """Encode scalar targets as soft two-hot distributions over evenly spaced bins."""
    values = values.to(dtype=torch.float32)
    pos = ((values - min_val) / (max_val - min_val)).clamp(0.0, 1.0) * (num_bins - 1)
    lower = pos.floor().long()
    upper = (lower + 1).clamp(max=num_bins - 1)
    frac = (pos - lower.to(pos.dtype)).clamp(0.0, 1.0)
    targets = torch.zeros(
        values.shape[0], num_bins, dtype=torch.float32, device=values.device
    )
    targets.scatter_add_(1, lower[:, None], (1.0 - frac)[:, None])
    targets.scatter_add_(1, upper[:, None], frac[:, None])
    return targets


class SmolVLAPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatching model to train and run inference within LeRobot."""

    config_class = SmolVLAConfig
    name = "smolvla_lam"

    def supports_rtc(self) -> bool:
        return True

    def __init__(
        self,
        config: SmolVLAConfig,
        **kwargs,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """

        require_package("transformers", extra="smolvla")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self.reset()

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    def init_rtc_processor(self):
        """Initialize RTC processor if RTC is enabled in config."""
        self.rtc_processor = None

        # Lets create processor if the config provided
        # If RTC is not enabled - we still can track the denoising data
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

            # In case of calling init_rtc_processor after the model is created
            # We need to set the rtc_processor to the model
            # During the normal initialization process the model is not created yet
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _get_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        # TODO: Check if this for loop is needed.
        # Context: In fact, self.queues contains only ACTION field, and in inference, we don't have action in the batch
        # In the case of offline inference, we have the action in the batch
        # that why without the k != ACTION check, it will raise an error because we are trying to stack
        # on an empty container.
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        advantage = self._prepare_advantage(batch, state.shape[0], state.device)

        actions = self.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
            advantage=advantage,
            **kwargs,
        )

        # Unpad actions
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        actions = actions[:, :, : action_feature.shape[0]]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        return batch

    def _prepare_advantage(
        self, batch: dict[str, Tensor], batch_size: int, device: torch.device
    ) -> Tensor | None:
        if not self.config.advantage_conditioning:
            return None
        advantage = batch.get("advantage_conditioned")
        if advantage is None:
            # Demonstrations / default inference are treated as good (positive) behavior.
            return torch.ones(batch_size, device=device, dtype=torch.float32)
        advantage = torch.as_tensor(advantage, device=device, dtype=torch.float32)
        if advantage.numel() != batch_size:
            raise ValueError(
                f"'advantage_conditioned' must contain one scalar per sample; got shape "
                f"{tuple(advantage.shape)} for batch size {batch_size}."
            )
        advantage = advantage.reshape(batch_size)
        if ((advantage < 0.0) | (advantage > 1.0)).any():
            raise ValueError("Continuous advantage condition q must lie in [0, 1].")
        return advantage

    def _prepare_value_inputs(self, batch: dict[str, Tensor], obs_prefix: str = ""):
        if obs_prefix:
            obs_batch = {
                key[len(obs_prefix) :]: value
                for key, value in batch.items()
                if key.startswith(obs_prefix)
            }
            if f"{OBS_LANGUAGE_TOKENS}" not in obs_batch:
                obs_batch[f"{OBS_LANGUAGE_TOKENS}"] = batch[f"{OBS_LANGUAGE_TOKENS}"]
            if f"{OBS_LANGUAGE_ATTENTION_MASK}" not in obs_batch:
                obs_batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"] = batch[
                    f"{OBS_LANGUAGE_ATTENTION_MASK}"
                ]
        else:
            obs_batch = dict(batch)
        if self.config.adapt_to_pi_aloha:
            obs_batch[OBS_STATE] = self._pi_aloha_decode_state(obs_batch[OBS_STATE].clone())
        images, img_masks = self.prepare_images(obs_batch)
        state = self.prepare_state(obs_batch)
        lang_tokens = obs_batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = obs_batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        return images, img_masks, lang_tokens, lang_masks, state

    def value_logits(self, batch: dict[str, Tensor], use_target: bool = False) -> Tensor:
        """Per-sample logits over the discretized value bins for V(state)."""
        images, img_masks, lang_tokens, lang_masks, state = self._prepare_value_inputs(batch)
        return self.model.value_logits(
            images, img_masks, lang_tokens, lang_masks, state, use_target=use_target
        )

    def q_logits(self, batch: dict[str, Tensor]) -> Tensor:
        """Per-sample logits over the discretized value bins for Q(state, action)."""
        images, img_masks, lang_tokens, lang_masks, state = self._prepare_value_inputs(batch)
        actions = self.prepare_action(batch)
        _, q_logits = self.model.value_and_q_logits(
            images, img_masks, lang_tokens, lang_masks, state, actions
        )
        return q_logits

    def value(self, batch: dict[str, Tensor]) -> Tensor:
        """Expected value V(observation) with leading batch dimension."""
        return self.model.expected_value(self.value_logits(batch))

    def q_value(self, batch: dict[str, Tensor]) -> Tensor:
        """Expected Q(observation, action chunk) with leading batch dimension."""
        return self.model.expected_value(self.q_logits(batch))

    def value_loss(self, batch: dict[str, Tensor], reduction: str = "mean") -> Tensor:
        """Distributional TD loss for V(state) and Q(state, action) against next-state V targets."""
        if "rewards" not in batch or "dones" not in batch:
            raise KeyError("Value TD loss requires 'rewards' and 'dones' in the batch.")
        if f"next_{OBS_STATE}" not in batch:
            raise KeyError(
                "Value TD loss requires next-state observations under a 'next_' prefix "
                "(e.g. 'next_observation.state')."
            )
        images, img_masks, lang_tokens, lang_masks, state = self._prepare_value_inputs(batch)
        actions = self.prepare_action(batch)
        v_logits, q_logits = self.model.value_and_q_logits(
            images, img_masks, lang_tokens, lang_masks, state, actions
        )
        with torch.no_grad():
            next_inputs = self._prepare_value_inputs(batch, obs_prefix="next_")
            next_v_logits = self.model.value_logits(*next_inputs, use_target=True)
            next_v = self.model.expected_value(next_v_logits)
        rewards = batch["rewards"].to(device=next_v.device, dtype=torch.float32).reshape(-1)
        dones = batch["dones"].to(device=next_v.device, dtype=torch.float32).reshape(-1)
        td_target = rewards + self.config.td_discount * (1.0 - dones) * next_v
        target_dist = two_hot_encode(
            td_target,
            self.config.value_min,
            self.config.value_max,
            self.config.num_value_bins,
        )
        v_loss = -(target_dist * F.log_softmax(v_logits.to(torch.float32), dim=-1)).sum(dim=-1)
        q_loss = -(target_dist * F.log_softmax(q_logits.to(torch.float32), dim=-1)).sum(dim=-1)
        per_sample = 0.5 * (v_loss + q_loss)
        if reduction == "none":
            return per_sample
        if reduction == "mean":
            return per_sample.mean()
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    def update_value_target(self) -> None:
        """EMA update of the target value/Q expert."""
        self.model.update_value_target()

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        self.eval()

        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        actions = self._get_action_chunk(batch, noise=noise, **kwargs)
        return actions

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """

        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use it with predict_action_chunk"
        )

        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if self._check_get_actions_condition():
            actions = self._get_action_chunk(batch, noise=noise, **kwargs)

            # `self.predict_action_chunk` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])

        return self._queues[ACTION].popleft()

    def action_log_prob(self, batch: dict[str, Tensor]) -> Tensor:
        """Per-sample log probability of ``batch[ACTION]`` under this policy.

        Required by the on-policy RL algorithms in ``lam.rl`` (PPO/GRPO).
        SmolVLA is a continuous flow-matching policy, so there is no
        categorical log-probability out of the box. Implement the likelihood
        definition you train with here (e.g. an ODE/flow-based log-density
        estimate, a Gaussian approximation around the sampled chunk, or a
        tokenized action head) and return a tensor with leading batch
        dimension.
        """
        raise NotImplementedError(
            "Implement SmolVLAPolicy.action_log_prob(batch) with the flow-matching "
            "action likelihood used by your RL algorithm (PPO/GRPO)."
        )

    def _check_get_actions_condition(self) -> bool:
        return len(self._queues[ACTION]) == 0

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict[str, float]]:
        """Do a full training forward pass to compute the loss.

        Args:
            batch: Training batch containing observations and actions.
            noise: Optional noise tensor for flow matching.
            time: Optional time tensor for flow matching.
            reduction: How to reduce the loss. Options:
                - "mean": Return scalar mean loss (default, backward compatible)
                - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
        """
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("pad.time.action")
        advantage = self._prepare_advantage(batch, state.shape[0], state.device)
        loss_dict: dict[str, float] = {}
        losses = self.model.forward(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            noise,
            time,
            advantage=advantage,
        )
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        losses = losses[:, :, : action_feature.shape[0]]
        loss_dict["losses_after_forward"] = losses.clone().mean().item()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone().mean().item()

        if reduction == "none":
            # Return per-sample losses (B,) by averaging over valid (time, action) entries
            if actions_is_pad is None:
                per_sample_loss = losses.mean(dim=(1, 2))
            else:
                num_valid = ((~actions_is_pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
                per_sample_loss = losses.sum(dim=(1, 2)) / num_valid
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            # Default: return scalar mean loss over valid (time, action) entries
            if actions_is_pad is None:
                loss = losses.mean()
            else:
                num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
                loss = losses.sum() / num_valid
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def validate_chunk_input_features(self, features: tuple[FeatureSpec, ...]) -> None:
        """Preserve prepare_images' camera subset, resizing and padding semantics.

        The deployment explicitly selects physical cameras. Missing visual slots
        remain missing; prepare_images applies the checkpoint's empty-camera limit
        and masks exactly as in local inference. Never synthesize unmasked cameras.
        """
        expected = self.config.input_features or {}
        supplied = {feature.name: feature for feature in features}
        required = {name for name, feature in expected.items() if feature.type != FeatureType.VISUAL}
        if not required <= supplied.keys() or not supplied.keys() <= expected.keys():
            raise ValueError("SmolVLA requires all nonvisual inputs and only known camera features.")
        if not any(expected[name].type == FeatureType.VISUAL for name in supplied):
            raise ValueError("SmolVLA requires at least one camera.")
        for name, feature in supplied.items():
            policy_feature = expected[name]
            if policy_feature.type == FeatureType.VISUAL:
                shape = policy_feature.shape
                if len(shape) != 3 or shape[0] != 3 or feature.kind != "rgb":
                    raise ValueError(f"SmolVLA requires RGB camera inputs: {name}.")
                if self.config.resize_imgs_with_padding is None and feature.shape != (
                    shape[1],
                    shape[2],
                    shape[0],
                ):
                    raise ValueError(f"RGB feature shape differs without policy resizing: {name}.")
            elif feature.kind != "tensor" or feature.shape != tuple(policy_feature.shape):
                raise ValueError(f"Tensor feature shape differs from checkpoint: {name}.")

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if img.dtype == torch.uint8:
                img = img.to(torch.float32) / 255.0
            if self.config.resize_imgs_with_padding is not None:
                # SmolVLA stores the target as (width, height); the shared helper expects (height, width).
                img = resize_with_pad(
                    img,
                    self.config.resize_imgs_with_padding[1],
                    self.config.resize_imgs_with_padding[0],
                    pad_value=0,
                )

            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def _pi_aloha_decode_state(self, state):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        """Pad state"""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """Return default PEFT target modules for SmolVLA fine-tuning."""
        common_projections = (
            "state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out"
            "|advantage_proj|value_expert\\.(action_proj|value_head\\.(0|2)|q_head\\.(0|2))"
        )
        target_modules = (
            rf"(model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj"
            rf"|model\.value_expert\.lm_value_expert\..*\.(q|v)_proj"
            rf"|model\.({common_projections}))"
        )
        return {
            "target_modules": target_modules,
            "modules_to_save": [],
        }

    def _validate_peft_config(self, peft_config) -> None:
        """Validate PEFT configuration for SmolVLA."""
        super()._validate_peft_config(peft_config)
        if not self.config.load_vlm_weights:
            import logging

            logging.warning(
                "Training SmolVLA from scratch using PEFT. This is unlikely to yield good results. "
                "Set `load_vlm_weights=True` to fine-tune the existing policy."
            )


def pad_tensor(tensor, max_len, pad_value=0):
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(nn.Module):
    """
    SmolVLA

    [Paper]()

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(self, config: SmolVLAConfig, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            device=self.config.device if self.config.device is not None else "auto",
        )
        self.state_proj = nn.Linear(
            self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )

        hidden_size = self.vlm_with_expert.config.text_config.hidden_size
        # Continuous advantage-conditioning scalar q in [0, 1] added to the state token.
        # Zero-initialized so the pretrained policy is unchanged until RL training moves it.
        self.advantage_proj = nn.Linear(1, hidden_size, bias=False)
        nn.init.zeros_(self.advantage_proj.weight)
        self.value_expert = SmolVLMValueExpert(
            self.vlm_with_expert.config.text_config,
            num_vlm_layers=self.vlm_with_expert.num_vlm_layers,
            num_expert_layers=self.config.num_expert_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            attention_mode=self.config.attention_mode,
            max_action_dim=self.config.max_action_dim,
            num_value_bins=self.config.num_value_bins,
        )
        self.value_target = copy.deepcopy(self.value_expert)
        for params in self.value_target.parameters():
            params.requires_grad = False

        self.set_requires_grad()
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length
        self.rtc_processor = rtc_processor

        # Compile model if requested
        if config.compile_model:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)  # type: ignore[method-assign]
            self.forward = torch.compile(self.forward, mode=config.compile_mode)  # type: ignore[method-assign]

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        return sample_noise(shape, device)

    def sample_time(self, bsize, device):
        return sample_time_beta(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: torch.Tensor = None,
        advantage: torch.Tensor | None = None,
        return_state_index: bool = False,
    ):
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb = img_emb

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        if advantage is not None and self.config.advantage_conditioning:
            advantage = advantage.reshape(state_emb.shape[0], 1).to(
                device=state_emb.device, dtype=self.advantage_proj.weight.dtype
            )
            state_emb = state_emb + self.advantage_proj(advantage).to(dtype=state_emb.dtype)
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        state_index = embs.shape[1] - 1
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        if return_state_index:
            return embs, pad_masks, att_masks, state_index
        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
        advantage=None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        if advantage is not None and self.config.advantage_conditioning:
            if self.training and self.config.advantage_condition_dropout > 0:
                keep = (
                    torch.rand(advantage.shape[0], device=advantage.device)
                    >= self.config.advantage_condition_dropout
                ).to(advantage.dtype)
                advantage = advantage * keep

        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state, advantage=advantage
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def _encode_value_cache(self, images, img_masks, lang_tokens, lang_masks, state):
        """Run the VLM prefix under no_grad and return its read-only KV cache for value experts."""
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state, advantage=None
            )
            att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            _, past_key_values = self.vlm_with_expert.forward(
                attention_mask=att_2d_masks,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
        return prefix_pad_masks, past_key_values

    def value_logits(
        self, images, img_masks, lang_tokens, lang_masks, state, use_target: bool = False
    ) -> Tensor:
        """Predict per-sample logits over the discretized value bins for V(state)."""
        prefix_pad_masks, past_key_values = self._encode_value_cache(
            images, img_masks, lang_tokens, lang_masks, state
        )
        expert = self.value_target if use_target else self.value_expert
        v_logits, _ = expert(past_key_values, prefix_pad_masks, actions=None)
        return v_logits

    def value_and_q_logits(
        self, images, img_masks, lang_tokens, lang_masks, state, actions
    ) -> tuple[Tensor, Tensor]:
        prefix_pad_masks, past_key_values = self._encode_value_cache(
            images, img_masks, lang_tokens, lang_masks, state
        )
        return self.value_expert(past_key_values, prefix_pad_masks, actions=actions)

    def expected_value(self, logits: Tensor) -> Tensor:
        """Expected value from a distribution over evenly spaced bins."""
        num_bins = logits.shape[-1]
        centers = torch.linspace(
            self.config.value_min,
            self.config.value_max,
            num_bins,
            device=logits.device,
            dtype=torch.float32,
        )
        probs = F.softmax(logits.to(torch.float32), dim=-1)
        return (probs * centers).sum(dim=-1)

    def update_value_target(self) -> None:
        """EMA update of the target value/Q expert."""
        decay = self.config.value_target_ema_decay
        with torch.no_grad():
            for target_param, param in zip(
                self.value_target.parameters(), self.value_expert.parameters(), strict=True
            ):
                target_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)
            for target_buffer, buffer in zip(
                self.value_target.buffers(), self.value_expert.buffers(), strict=True
            ):
                target_buffer.copy_(buffer)

    def _prefill_prefix(self, images, img_masks, lang_tokens, lang_masks, state, advantage):
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state, advantage=advantage
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
        )
        return prefix_pad_masks, past_key_values

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        advantage=None,
        use_cfg=None,
        cfg_weight=None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        if use_cfg is None:
            use_cfg = self.config.use_cfg
        if cfg_weight is None:
            cfg_weight = self.config.cfg_weight
        if use_cfg and not self.config.advantage_conditioning:
            raise ValueError("CFG requires `advantage_conditioning=True`.")

        if self.config.advantage_conditioning and advantage is None:
            advantage = torch.ones(bsize, device=device, dtype=torch.float32)
        elif not self.config.advantage_conditioning:
            advantage = None

        prefix_pad_masks, past_key_values = self._prefill_prefix(
            images, img_masks, lang_tokens, lang_masks, state, advantage
        )
        if use_cfg:
            neg_prefix_pad_masks, neg_past_key_values = self._prefill_prefix(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state,
                torch.zeros_like(advantage),
            )

            def denoise(x_t, timestep):
                v_pos = self.denoise_step(
                    x_t=x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    timestep=timestep,
                )
                v_neg = self.denoise_step(
                    x_t=x_t,
                    prefix_pad_masks=neg_prefix_pad_masks,
                    past_key_values=neg_past_key_values,
                    timestep=timestep,
                )
                return v_neg + cfg_weight * (v_pos - v_neg)
        else:

            def denoise(x_t, timestep):
                return self.denoise_step(
                    x_t=x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    timestep=timestep,
                )

        num_steps = self.config.num_steps

        return euler_integrate(
            denoise,
            noise,
            num_steps,
            rtc_processor=self.rtc_processor,
            rtc_enabled=self._rtc_enabled(),
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
        )
        if past_key_values is not None:
            # Self-attention layers append suffix K/V in place; restore the prefix for the next step.
            for layer in past_key_values.layers:
                layer.crop(prefix_len - layer.get_seq_length())
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t
