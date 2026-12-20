"""RoboEval-adapted SmolVLA policy (`smolvla_roboeval`).

This is a separate policy from `smolvla_lam` / SmolVLA: it keeps the SmolVLA backbone
(SmolVLM2 VLM + reduced-width action expert, now with AdaRMS on the action expert) but
replaces the text-prompt / pooled-state / detached-value-head design with the architecture
of Ilia Larchenko's RoboEvalSolution:

* no text prompt; learned task token + task AdaRMS
* advantage token + advantage AdaRMS, neutral-probability schedule, CFG reusing the prefix
  KV cache (the unconditional pass only masks the advantage token and removes its AdaRMS)
* 30-D RoboEval state tokenized as 2 continuous + 30 per-dim bin/sincos tokens
* 30-step 14-D ee-delta chunks
* value heads on a learned query token after the images (success / completion / stage /
  behaviour-to-go), elapsed time fused into the value heads only
* WM-flow Q-residual + future-completion head on a query token at the tail of the action
  suffix, residual to the prefix heads' stop-gradient predictions; exposed for best-of-N
  ranking in `sample_actions(return_preds=True)`.

Batch contract (all keys with leading batch dimension B):
    observation.images.<camera>  (or <camera>)  float [B,3,H,W] or uint8 [B,3,H,W]
    observation.state                           [B,30] (or [B,T,30])
    action                                      [B,30,14]
    task_id                                     int [B] in [0, 7]
    advantage                                   float [B] (normalised, clipped [-2, 2]; optional -> 0)
    episode_step                                float [B] (optional -> 0)
    advantage_conditioned                       optional alias for advantage
Training targets (all optional; missing targets contribute 0 loss):
    success_target, completion_target, completion_weight_scale,
    stage_target [B,5], stage_mask [B,5],
    togo_target [B,11], togo_mask [B,11],
    wm_vector_target [B,17], wm_vector_mask [B,17],
    success_future_target, completion_future_target,
    action_is_pad [B,30]
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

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
    resize_with_pad,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.import_utils import require_package

from .backbone import SmolVLMWithAdaRMSExpert
from .configuration_smolvla_roboeval import SmolVLARoboEvalConfig

_MISSING = object()


def _scalar_field(batch: dict[str, Tensor], key: str) -> Tensor | None:
    value = batch.get(key)
    if value is None:
        return None
    value = torch.as_tensor(value)
    if value.ndim >= 2 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    return value


def aux_time_features(episode_step: Tensor, max_steps: float, num_freqs: int) -> Tensor:
    """[B] env steps -> [B, 1 + 2*num_freqs]: u = step/max_steps and sin/cos at geometric freqs."""
    u = episode_step.to(dtype=torch.float32) / max_steps
    freqs = torch.exp(
        torch.linspace(math.log(0.5), math.log(20.0), num_freqs, dtype=torch.float32, device=u.device)
    )
    ang = 2.0 * math.pi * u[:, None] * freqs[None, :]
    return torch.cat([u[:, None], torch.sin(ang), torch.cos(ang)], dim=-1)


class AuxTimeFusion(nn.Module):
    """h' = h + W2 gelu(W1 [h; phi(t)]), W2 zero-init: identity at initialization."""

    def __init__(self, width: int, time_dim: int, hidden: int):
        super().__init__()
        self.inp = nn.Linear(width + time_dim, hidden)
        self.out = nn.Linear(hidden, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: Tensor, time_feat: Tensor) -> Tensor:
        x = torch.cat([h.float(), time_feat.float().to(h.device)], dim=-1)
        return (h.float() + self.out(F.gelu(self.inp(x)))).to(dtype=h.dtype)


class SmolVLARoboEvalFlowMatching(nn.Module):
    def __init__(self, config: SmolVLARoboEvalConfig):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithAdaRMSExpert(
            model_id=config.vlm_model_name,
            freeze_vision_encoder=config.freeze_vision_encoder,
            train_expert_only=config.train_expert_only,
            load_vlm_weights=config.load_vlm_weights,
            attention_mode=config.attention_mode,
            num_expert_layers=config.num_expert_layers,
            num_vlm_layers=config.num_vlm_layers,
            self_attn_every_n_layers=config.self_attn_every_n_layers,
            expert_width_multiplier=config.expert_width_multiplier,
            vlm_config=config.vlm_config,
        )
        text_config = self.vlm_with_expert.config.text_config
        self.vlm_hidden_size = text_config.hidden_size
        self.expert_hidden_size = self.vlm_with_expert.expert_hidden_size

        # Per-camera identity-initialized projection of the shared vision output.
        self.camera_projs = nn.ModuleList(
            [nn.Linear(self.vlm_hidden_size, self.vlm_hidden_size) for _ in config.image_keys]
        )
        for proj in self.camera_projs:
            nn.init.eye_(proj.weight)
            nn.init.zeros_(proj.bias)

        # Task token + zero-init task AdaRMS channel.
        self.task_input_embedding = nn.Embedding(config.num_tasks, self.vlm_hidden_size)
        self.task_adarms_embedding = nn.Embedding(config.num_tasks, self.expert_hidden_size)
        nn.init.zeros_(self.task_adarms_embedding.weight)

        # Advantage token + zero-init advantage AdaRMS vector (Ilia pi0.6* RECAP style).
        self.advantage_token = nn.Parameter(
            torch.randn(1, self.vlm_hidden_size) * config.token_init_std
        )
        self.advantage_adarms_vec = nn.Parameter(torch.zeros(1, self.expert_hidden_size))

        # 30-D state tokenizer: 256-bin embedding + per-dim embedding + sincos(raw value) per dim,
        # preceded by one continuous token for non-velocity dims and one for velocities.
        self.state_embedding = nn.Embedding(config.state_num_bins, self.vlm_hidden_size)
        self.state_dim_embedding = nn.Parameter(torch.zeros(config.state_dim, self.vlm_hidden_size))
        self.state_value_proj = nn.Linear(config.state_sincos_dim, self.vlm_hidden_size)
        nn.init.zeros_(self.state_value_proj.weight)
        nn.init.zeros_(self.state_value_proj.bias)
        v0, v1 = config.state_velocity_dims
        self.state_velocity_dims = (v0, v1)
        self.state_continuous_proj = nn.Linear(config.state_dim - (v1 - v0), self.vlm_hidden_size)
        self.velocity_continuous_proj = nn.Linear(v1 - v0, self.vlm_hidden_size)

        # Value query token after images, and its heads.
        self.value_query_token = nn.Parameter(
            torch.randn(1, 1, self.vlm_hidden_size) * config.token_init_std
        )
        self.success_head = nn.Linear(self.vlm_hidden_size, 1)
        self.completion_head = nn.Linear(self.vlm_hidden_size, 1)
        self.stage_head = nn.Linear(self.vlm_hidden_size, config.num_stage_outputs)
        self.togo_head = nn.Linear(self.vlm_hidden_size, config.togo_head_width)
        tdim = 1 + 2 * config.aux_time_num_freqs
        self.aux_time_value = AuxTimeFusion(self.vlm_hidden_size, tdim, config.aux_time_hidden)
        self.aux_time_wm_flow = AuxTimeFusion(self.expert_hidden_size, tdim, config.aux_time_hidden)

        # Action expert projections (AdaRMS conditioning replaces SmolVLA's time concat MLP).
        self.action_in_proj = nn.Linear(config.max_action_dim, self.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.expert_hidden_size, config.max_action_dim)
        self.time_mlp_in = nn.Linear(self.expert_hidden_size, self.expert_hidden_size)
        self.time_mlp_out = nn.Linear(self.expert_hidden_size, self.expert_hidden_size)

        # WM-flow Q head at the tail of the action suffix.
        self.wm_flow_query_token = nn.Parameter(
            torch.randn(1, 1, self.expert_hidden_size) * config.token_init_std
        )
        self.wm_flow_vector_head = nn.Linear(self.expert_hidden_size, config.wm_vector_dim)
        self.wm_flow_completion_head = nn.Linear(self.expert_hidden_size, 1)

        if config.compile_model:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)  # type: ignore[method-assign]

    # ------------------------------------------------------------------ embedding
    def _embed_images(self, images: list[Tensor], img_masks: list[Tensor]):
        embs, pad_masks = [], []
        att_masks: list[int] = []
        for idx, (img, mask) in enumerate(zip(images, img_masks, strict=True)):
            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb = self.camera_projs[idx](img_emb.to(dtype=self.camera_projs[idx].weight.dtype))
            img_emb = img_emb * math.sqrt(img_emb.shape[-1])
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs
        return embs, pad_masks, att_masks

    def _embed_state(self, state: Tensor) -> Tensor:
        cfg = self.config
        b, s_dim = state.shape
        if s_dim != cfg.state_dim:
            raise ValueError(f"state has {s_dim} dims, expected {cfg.state_dim}.")
        state = state.to(dtype=torch.float32)
        boundaries = torch.linspace(-1.0, 1.0, cfg.state_num_bins + 1, device=state.device)[:-1]
        bins = torch.bucketize(state, boundaries).clamp(0, cfg.state_num_bins - 1)
        scale = math.sqrt(float(self.vlm_hidden_size))
        state_tokens = self.state_embedding(bins) * scale
        feat = create_sinusoidal_pos_embedding(
            state,
            cfg.state_sincos_dim,
            cfg.state_sincos_min_period,
            cfg.state_sincos_max_period,
            device=state.device,
        )
        state_tokens = state_tokens + self.state_value_proj(feat.float()).to(dtype=state_tokens.dtype)
        state_tokens = state_tokens + self.state_dim_embedding[None].to(dtype=state_tokens.dtype)
        v0, v1 = self.state_velocity_dims
        non_vel = torch.cat([state[:, :v0], state[:, v1:]], dim=-1)
        cont = [
            self.state_continuous_proj(non_vel)[:, None, :],
            self.velocity_continuous_proj(state[:, v0:v1])[:, None, :],
        ]
        return torch.cat([c.to(dtype=state_tokens.dtype) for c in cont] + [state_tokens], dim=1)

    def _compute_advantage_token(
        self, advantage: Tensor | None, batch_size: int, device: torch.device, *, inference: bool
    ) -> tuple[Tensor, Tensor]:
        """Return (token [B,D], active [B] bool).

        Inference: always active. Training: advantage < 0 is always neutral; advantage >= 0 is
        neutral with probability ramping from neutral_prob_at_zero at A=0 to neutral_prob_at_max
        at A >= max_adv_for_neutral. Neutral tokens are zeroed and masked out of attention, and
        their AdaRMS term is off.
        """
        cfg = self.config
        token = self.advantage_token.to(device=device).expand(batch_size, -1)
        if not cfg.advantage_conditioning:
            return torch.zeros_like(token), torch.zeros(batch_size, dtype=torch.bool, device=device)
        if inference:
            return token, torch.ones(batch_size, dtype=torch.bool, device=device)
        if advantage is None:
            advantage = torch.zeros(batch_size, device=device, dtype=torch.float32)
        advantage = advantage.to(device=device, dtype=torch.float32).reshape(batch_size).clamp(-2.0, 2.0)
        is_negative = advantage < 0.0
        t = (advantage / cfg.max_adv_for_neutral).clamp(0.0, 1.0)
        p_neutral = (1.0 - t) * cfg.neutral_prob_at_zero + t * cfg.neutral_prob_at_max
        uniform = torch.rand(batch_size, device=device)
        use_neutral = is_negative | (uniform < p_neutral)
        token = torch.where(use_neutral[:, None], torch.zeros_like(token), token)
        return token, ~use_neutral

    def embed_prefix(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        state: Tensor,
        task_id: Tensor,
        *,
        advantage: Tensor | None = None,
        inference: bool = False,
    ):
        cfg = self.config
        embs, pad_masks, att_masks = self._embed_images(images, img_masks)
        num_image_tokens = sum(t.shape[1] for t in embs)
        bsize = state.shape[0]
        device = state.device

        # Value query token + task token: same group as the images (group 0).
        value_q = self.value_query_token.to(device=device).expand(bsize, -1, -1)
        embs.append(value_q.to(dtype=embs[0].dtype))
        pad_masks.append(torch.ones(bsize, 1, dtype=torch.bool, device=device))
        att_masks += [0]
        value_query_index = num_image_tokens

        task_tok = self.task_input_embedding(task_id.long().to(device=device))[:, None, :]
        embs.append(task_tok.to(dtype=embs[0].dtype))
        pad_masks.append(torch.ones(bsize, 1, dtype=torch.bool, device=device))
        att_masks += [0]
        task_index = value_query_index + 1

        # State tokens: new group (group 1), invisible to images / value query / task.
        state_tokens = self._embed_state(state)
        state_start = sum(t.shape[1] for t in embs)
        state_len = state_tokens.shape[1]
        embs.append(state_tokens)
        pad_masks.append(torch.ones(bsize, state_len, dtype=torch.bool, device=device))
        att_masks += [1] + [0] * (state_len - 1)
        state_range = (state_start, state_start + state_len)

        # Advantage token: own group (group 2), masked out when neutral.
        adv_token, adv_active = self._compute_advantage_token(
            advantage, bsize, device, inference=inference
        )
        advantage_index = sum(t.shape[1] for t in embs)
        embs.append(adv_token[:, None, :].to(dtype=embs[0].dtype))
        pad_masks.append(adv_active[:, None])
        att_masks += [1]

        tokens = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.long, device=device).unsqueeze(0).expand(bsize, -1)
        meta = {
            "value_query_index": value_query_index,
            "task_index": task_index,
            "state_range": state_range,
            "advantage_index": advantage_index,
            "advantage_active": adv_active,
            "num_image_tokens": num_image_tokens,
        }
        return tokens, pad_masks, att_masks, meta

    def embed_suffix(
        self, noisy_actions: Tensor, timestep: Tensor, task_id: Tensor, advantage_active: Tensor
    ):
        cfg = self.config
        device = noisy_actions.device
        bsize = noisy_actions.shape[0]
        action_tokens = self.action_in_proj(noisy_actions)

        time_emb = create_sinusoidal_pos_embedding(
            timestep.float(),
            self.expert_hidden_size,
            cfg.min_period,
            cfg.max_period,
            device=device,
        ).to(dtype=action_tokens.dtype)
        time_emb = self.time_mlp_in(time_emb)
        time_emb = F.silu(time_emb)
        time_emb = self.time_mlp_out(time_emb)
        time_emb = F.silu(time_emb)
        cond = time_emb
        cond = cond + self.task_adarms_embedding(task_id.long().to(device=device)).to(dtype=cond.dtype)
        adv_vec = self.advantage_adarms_vec.to(device=device, dtype=cond.dtype)
        cond = cond + torch.where(advantage_active[:, None], adv_vec, torch.zeros_like(adv_vec))

        wm_q = self.wm_flow_query_token.to(device=device, dtype=action_tokens.dtype).expand(bsize, -1, -1)
        tokens = torch.cat([action_tokens, wm_q], dim=1)
        pad_masks = torch.ones(bsize, tokens.shape[1], dtype=torch.bool, device=device)
        att_masks = torch.zeros(bsize, tokens.shape[1], dtype=torch.long, device=device)
        att_masks[:, 0] = 1  # one bidirectional suffix group starting at the first action
        return tokens, pad_masks, att_masks, cond

    # ------------------------------------------------------------------ value heads
    def _time_features(self, episode_step: Tensor | None, batch_size: int, device: torch.device) -> Tensor:
        if episode_step is None:
            episode_step = torch.zeros(batch_size, device=device, dtype=torch.float32)
        return aux_time_features(
            episode_step.to(device=device, dtype=torch.float32).reshape(batch_size),
            self.config.aux_time_max_steps,
            self.config.aux_time_num_freqs,
        )

    def _prefix_predictions(self, prefix_out: Tensor, meta: dict[str, Any], time_feat: Tensor):
        v_raw = prefix_out[:, meta["value_query_index"], :]
        value_hidden = self.aux_time_value(v_raw, time_feat)
        success_logit = self.success_head(value_hidden).squeeze(-1)
        success_pred = torch.sigmoid(success_logit.float())
        completion_pred = torch.sigmoid(self.completion_head(v_raw).squeeze(-1).float())
        stage_logit = self.stage_head(value_hidden)
        stage_pred = torch.sigmoid(stage_logit.float())
        togo_pred = self.togo_head(value_hidden).float()
        return {
            "value_hidden": value_hidden,
            "success_logit": success_logit,
            "success_pred": success_pred,
            "completion_pred": completion_pred,
            "stage_logit": stage_logit,
            "stage_pred": stage_pred,
            "togo_pred": togo_pred,
        }

    def _head_losses(
        self,
        prefix_out: Tensor,
        meta: dict[str, Any],
        time_feat: Tensor,
        batch: dict[str, Tensor],
        time: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        cfg = self.config
        bsize = prefix_out.shape[0]
        device = prefix_out.device
        zeros = torch.zeros(bsize, device=device, dtype=torch.float32)
        preds = self._prefix_predictions(prefix_out, meta, time_feat)

        success_target = _scalar_field(batch, "success_target")
        if success_target is not None:
            success_target = success_target.to(device=device, dtype=torch.float32).reshape(bsize)
            valid = torch.isfinite(success_target)
            safe = torch.where(valid, success_target, torch.zeros_like(success_target))
            bce = F.binary_cross_entropy_with_logits(preds["success_logit"].float(), safe, reduction="none")
            success_loss = torch.where(valid, bce, torch.zeros_like(bce))
        else:
            success_loss = zeros

        completion_target = _scalar_field(batch, "completion_target")
        completion_pred = preds["completion_pred"]
        if completion_target is not None:
            completion_target = completion_target.to(device=device, dtype=torch.float32).reshape(bsize)
            valid = torch.isfinite(completion_target)
            safe = torch.where(valid, completion_target, torch.zeros_like(completion_target))
            completion_loss = torch.where(valid, (completion_pred - safe) ** 2, torch.zeros_like(safe))
            scale = _scalar_field(batch, "completion_weight_scale")
            if scale is not None:
                completion_loss = completion_loss * scale.to(device=device, dtype=torch.float32).reshape(bsize)
        else:
            completion_loss = zeros

        stage_target = batch.get("stage_target")
        if stage_target is not None:
            stage_target = stage_target.to(device=device, dtype=torch.float32)
            stage_mask = batch.get("stage_mask")
            if stage_mask is None:
                stage_mask = torch.isfinite(stage_target)
            else:
                stage_mask = stage_mask.to(device=device, dtype=torch.bool) & torch.isfinite(stage_target)
            safe = torch.where(stage_mask, stage_target, torch.zeros_like(stage_target))
            bce = F.binary_cross_entropy_with_logits(preds["stage_logit"].float(), safe, reduction="none")
            bce = bce * stage_mask.float()
            stage_loss = bce.sum(dim=-1) / stage_mask.float().sum(dim=-1).clamp_min(1.0)
        else:
            stage_loss = zeros

        togo_target = batch.get("togo_target")
        if togo_target is not None:
            togo_target = togo_target.to(device=device, dtype=torch.float32)
            togo_mask = batch.get("togo_mask")
            if togo_mask is None:
                togo_mask = torch.isfinite(togo_target)
            else:
                togo_mask = togo_mask.to(device=device, dtype=torch.bool) & torch.isfinite(togo_target)
            safe = torch.where(togo_mask, togo_target, torch.zeros_like(togo_target))
            sq = (preds["togo_pred"] - safe) ** 2 * togo_mask.float()
            togo_loss = sq.sum(dim=-1) / togo_mask.float().sum(dim=-1).clamp_min(1.0)
        else:
            togo_loss = zeros

        total = (
            cfg.success_loss_weight * success_loss
            + cfg.completion_loss_weight * completion_loss
            + cfg.stage_loss_weight * stage_loss
            + cfg.togo_loss_weight * togo_loss
        )
        components = {
            "success_loss": success_loss,
            "completion_loss": completion_loss,
            "stage_loss": stage_loss,
            "togo_loss": togo_loss,
        }
        return total, preds, components

    def _wm_flow_losses(
        self,
        suffix_out: Tensor,
        preds: dict[str, Tensor],
        time_feat: Tensor,
        time: Tensor,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.config
        bsize = suffix_out.shape[0]
        device = suffix_out.device
        zeros = torch.zeros(bsize, device=device, dtype=torch.float32)
        wm_raw = suffix_out[:, -1, :]
        wm_hidden = self.aux_time_wm_flow(wm_raw, time_feat)
        wm_vec_pred = self.wm_flow_vector_head(wm_hidden).float()
        wm_comp_pred = torch.sigmoid(self.wm_flow_completion_head(wm_raw).squeeze(-1).float())
        t_valid = time <= cfg.wm_flow_t_max
        w = torch.where(t_valid, 1.0 - time.float(), torch.zeros_like(time.float()))

        wm_target = batch.get("wm_vector_target")
        if wm_target is not None:
            wm_target = wm_target.to(device=device, dtype=torch.float32)
            wm_mask = batch.get("wm_vector_mask")
            if wm_mask is None:
                wm_mask = torch.isfinite(wm_target)
            else:
                wm_mask = wm_mask.to(device=device, dtype=torch.bool) & torch.isfinite(wm_target)
            psi_hat = torch.cat(
                [
                    preds["success_pred"].detach().reshape(bsize, 1),
                    preds["stage_pred"].detach().reshape(bsize, -1),
                    preds["togo_pred"].detach().reshape(bsize, -1),
                ],
                dim=-1,
            )
            resid_target = torch.where(wm_mask, wm_target - psi_hat, torch.zeros_like(wm_target))
            sq = (wm_vec_pred - resid_target) ** 2
            valid = wm_mask & t_valid[:, None]
            weighted = sq * valid.float() * w[:, None]
            vec_loss = weighted.sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)
            success_loss = sq[:, 0] * valid[:, 0].float() * w
        else:
            vec_loss = zeros
            success_loss = zeros

        future_completion = _scalar_field(batch, "completion_future_target")
        if future_completion is not None:
            future_completion = future_completion.to(device=device, dtype=torch.float32).reshape(bsize)
            valid = torch.isfinite(future_completion) & t_valid
            safe = torch.where(valid, future_completion, torch.zeros_like(future_completion))
            comp_loss = torch.where(valid, (wm_comp_pred - safe) ** 2, torch.zeros_like(safe)) * w
        else:
            comp_loss = zeros

        stem = "wm_flow"
        total = (
            cfg.wm_flow_vector_loss_weight * vec_loss
            + cfg.wm_flow_success_loss_weight * success_loss
            + cfg.wm_flow_completion_loss_weight * comp_loss
        )
        return total, {
            "wm_flow_vector_loss": vec_loss,
            "wm_flow_success_loss": success_loss,
            "wm_flow_completion_loss": comp_loss,
            "wm_flow_residual": wm_vec_pred,
        }

    # ------------------------------------------------------------------ training
    def forward(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        state: Tensor,
        actions: Tensor,
        *,
        task_id: Tensor,
        advantage: Tensor | None = None,
        episode_step: Tensor | None = None,
        targets: dict[str, Tensor] | None = None,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Return (per-sample total loss [B], mean metrics dict)."""
        cfg = self.config
        targets = targets or {}
        bsize = actions.shape[0]
        device = actions.device
        if noise is None:
            noise = sample_noise(actions.shape, device)
        if time is None:
            time = sample_time_beta(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)
        time = time.to(device=device, dtype=torch.float32)

        x_t, u_t, _ = make_flow_matching_inputs(
            actions, noise, time, convention=FlowConvention.NOISE_AT_ONE
        )
        prefix_embs, prefix_pad, prefix_att, meta = self.embed_prefix(
            images, img_masks, state, task_id, advantage=advantage, inference=False
        )
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(
            x_t, time, task_id, meta["advantage_active"]
        )

        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks.long(), dim=1) - 1
        outputs, _ = self.vlm_with_expert.forward(
            attention_mask=att_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, cond],
        )
        prefix_out, suffix_out = outputs

        time_feat = self._time_features(episode_step, bsize, device)
        head_total, preds, head_components = self._head_losses(
            prefix_out, meta, time_feat, targets, time
        )
        wm_total, wm_components = self._wm_flow_losses(
            suffix_out, preds, time_feat, time, targets
        )

        v_t = self.action_out_proj(suffix_out[:, : cfg.chunk_size].float())
        action_losses = F.mse_loss(u_t.float(), v_t.float(), reduction="none")
        action_is_pad = targets.get("action_is_pad")
        if action_is_pad is not None:
            valid = (~action_is_pad.bool())[:, :, None].to(dtype=action_losses.dtype)
            action_loss = (action_losses * valid).sum(dim=(1, 2)) / (
                valid.sum(dim=(1, 2)).clamp_min(1.0)
            )
        else:
            action_loss = action_losses.mean(dim=(1, 2))

        per_sample_loss = action_loss + head_total + wm_total
        metrics = {
            "loss": float(per_sample_loss.detach().mean()),
            "action_loss": float(action_loss.detach().mean()),
            "success_loss": float(head_components["success_loss"].detach().mean()),
            "completion_loss": float(head_components["completion_loss"].detach().mean()),
            "stage_loss": float(head_components["stage_loss"].detach().mean()),
            "togo_loss": float(head_components["togo_loss"].detach().mean()),
            "wm_flow_vector_loss": float(wm_components["wm_flow_vector_loss"].detach().mean()),
            "wm_flow_completion_loss": float(
                wm_components["wm_flow_completion_loss"].detach().mean()
            ),
            "advantage_active_frac": float(meta["advantage_active"].float().mean().detach()),
        }
        return per_sample_loss, metrics

    # ------------------------------------------------------------------ inference
    def _prefill_prefix(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        state: Tensor,
        task_id: Tensor,
        *,
        inference: bool,
        use_cache: bool,
    ):
        prefix_embs, prefix_pad, prefix_att, meta = self.embed_prefix(
            images, img_masks, state, task_id, advantage=None, inference=inference
        )
        att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        position_ids = torch.cumsum(prefix_pad.long(), dim=1) - 1
        outputs, past_key_values = self.vlm_with_expert.forward(
            attention_mask=att_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=use_cache,
            adarms_cond=[None, None],
        )
        return outputs[0], prefix_pad, past_key_values, meta

    def _denoise_step(
        self,
        *,
        x_t: Tensor,
        timestep: Tensor,
        prefix_pad_masks: Tensor,
        past_key_values,
        task_id: Tensor,
        advantage_active: Tensor,
        adarms_override: Tensor | None,
        time_feat: Tensor,
        prefix_offsets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.config
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(
            x_t, timestep, task_id, advantage_active
        )
        if adarms_override is not None:
            cond = adarms_override
        suffix_len = suffix_pad.shape[1]
        bsize = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
        suffix_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_attn = torch.cat([prefix_2d, suffix_2d], dim=2)
        if prefix_offsets is None:
            prefix_offsets = prefix_pad_masks.long().sum(dim=-1, keepdim=True)
        position_ids = prefix_offsets + torch.cumsum(suffix_pad.long(), dim=1) - 1
        outputs, _ = self.vlm_with_expert.forward(
            attention_mask=full_attn,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
            adarms_cond=[None, cond],
        )
        if past_key_values is not None:
            for layer in past_key_values.layers:
                layer.crop(prefix_len - layer.get_seq_length())
        suffix_out = outputs[1]
        v_t = self.action_out_proj(suffix_out[:, : cfg.chunk_size].float())
        wm_raw = suffix_out[:, -1, :]
        wm_hidden = self.aux_time_wm_flow(wm_raw, time_feat)
        wm_resid = self.wm_flow_vector_head(wm_hidden).float()
        return v_t, wm_resid

    @torch.no_grad()
    def sample_actions(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        state: Tensor,
        task_id: Tensor,
        *,
        noise: Tensor | None = None,
        use_cfg: bool | None = None,
        cfg_weight: float | None = None,
        episode_step: Tensor | None = None,
        return_preds: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        cfg = self.config
        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = sample_noise((bsize, cfg.chunk_size, cfg.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)
        if use_cfg is None:
            use_cfg = cfg.use_cfg
        if cfg_weight is None:
            cfg_weight = cfg.cfg_weight
        if use_cfg and not cfg.advantage_conditioning:
            raise ValueError("CFG requires `advantage_conditioning=True`.")

        prefix_out, prefix_pad, past_key_values, meta = self._prefill_prefix(
            images, img_masks, state, task_id, inference=True, use_cache=True
        )
        time_feat = self._time_features(episode_step, bsize, device)
        preds = self._prefix_predictions(prefix_out, meta, time_feat)
        out_preds: dict[str, Tensor] = {
            "success_pred": preds["success_pred"],
            "completion_pred": preds["completion_pred"],
            "stage_pred": preds["stage_pred"],
            "togo_pred": preds["togo_pred"],
        }
        advantage_active = meta["advantage_active"]
        adv_index = meta["advantage_index"]
        prefix_pad_uncond = prefix_pad.clone()
        prefix_pad_uncond[:, adv_index] = False
        # Both CFG passes use the same suffix positions: the unconditional pass only hides the
        # advantage token from the suffix's attention; it still occupies its prefix slot.
        prefix_offsets = prefix_pad.long().sum(dim=-1, keepdim=True)
        last_wm_resid: list[Tensor] = []

        def denoise(x_t: Tensor, timestep: Tensor) -> Tensor:
            v_pos, wm_resid = self._denoise_step(
                x_t=x_t,
                timestep=timestep,
                prefix_pad_masks=prefix_pad,
                past_key_values=past_key_values,
                task_id=task_id,
                advantage_active=advantage_active,
                adarms_override=None,
                time_feat=time_feat,
                prefix_offsets=prefix_offsets,
            )
            last_wm_resid[:] = [wm_resid]
            if not use_cfg:
                return v_pos
            # Unconditional pass: reuse the prefix KV cache, hide the advantage token from the
            # suffix attention and remove its AdaRMS vector from the conditioning.
            _, _, suffix_pad, cond = self.embed_suffix(x_t, timestep, task_id, advantage_active)
            cond_uncond = cond - self.advantage_adarms_vec.to(dtype=cond.dtype) * advantage_active[:, None].to(
                dtype=cond.dtype
            )
            v_neg, _ = self._denoise_step(
                x_t=x_t,
                timestep=timestep,
                prefix_pad_masks=prefix_pad_uncond,
                past_key_values=past_key_values,
                task_id=task_id,
                advantage_active=advantage_active,
                adarms_override=cond_uncond,
                time_feat=time_feat,
                prefix_offsets=prefix_offsets,
            )
            return v_neg + cfg_weight * (v_pos - v_neg)

        actions = euler_integrate(
            denoise, noise, cfg.num_steps, convention=FlowConvention.NOISE_AT_ONE
        )
        if return_preds:
            if last_wm_resid:
                out_preds["wm_flow_resid"] = last_wm_resid[0]
            return actions, out_preds
        return actions


class SmolVLARoboEvalPolicy(PreTrainedPolicy):
    """LeRobot policy wrapper for the RoboEval-adapted SmolVLA model."""

    config_class = SmolVLARoboEvalConfig
    name = "smolvla_roboeval"

    def __init__(self, config: SmolVLARoboEvalConfig, **kwargs):
        require_package("transformers", extra="smolvla")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = SmolVLARoboEvalFlowMatching(config)
        self.reset()

    def supports_rtc(self) -> bool:
        return False

    def reset(self):
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def get_optim_params(self):
        return self.parameters()

    # ------------------------------------------------------------------ batch prep
    def _resolve_image_key(self, batch: dict[str, Tensor], key: str) -> str | None:
        for candidate in (f"{OBS_IMAGES}.{key}", key):
            if candidate in batch:
                return candidate
        return None

    def prepare_images(self, batch: dict[str, Tensor]):
        cfg = self.config
        processed: dict[int, tuple[Tensor, Tensor]] = {}
        for idx, key in enumerate(cfg.image_keys):
            actual = self._resolve_image_key(batch, key)
            if actual is None:
                continue
            img = batch[actual]
            if img.ndim == 5:
                img = img[:, -1]
            if img.dtype == torch.uint8:
                img = img.to(torch.float32) / 255.0
            img = img.to(torch.float32)
            if cfg.resize_imgs_with_padding is not None:
                img = resize_with_pad(
                    img,
                    cfg.resize_imgs_with_padding[1],
                    cfg.resize_imgs_with_padding[0],
                    pad_value=0,
                )
            img = img * 2.0 - 1.0
            mask_key = f"{actual}_padding_mask"
            if mask_key in batch:
                mask = batch[mask_key].to(device=img.device, dtype=torch.bool).reshape(img.shape[0])
            else:
                mask = torch.ones(img.shape[0], dtype=torch.bool, device=img.device)
            processed[idx] = (img, mask)
        if not processed:
            raise ValueError(
                f"No RoboEval camera found in the batch. Expected one of {list(cfg.image_keys)} "
                f"as observation.images.<name> or <name>."
            )
        template_img = next(iter(processed.values()))[0]
        images, masks = [], []
        for idx in range(len(cfg.image_keys)):
            if idx in processed:
                img, mask = processed[idx]
            else:
                img = torch.full_like(template_img, -1.0)
                mask = torch.zeros(img.shape[0], dtype=torch.bool, device=img.device)
            images.append(img)
            masks.append(mask)
        return images, masks

    def prepare_state(self, batch: dict[str, Tensor]) -> Tensor:
        state = batch[OBS_STATE]
        if state.ndim > 2:
            state = state[:, -1]
        state = state.to(dtype=torch.float32)
        if state.shape[-1] != self.config.state_dim:
            raise ValueError(
                f"RoboEval SmolVLA expects state dim {self.config.state_dim}, got {state.shape[-1]}."
            )
        return state

    def prepare_action(self, batch: dict[str, Tensor]) -> Tensor:
        actions = batch[ACTION]
        if actions.ndim == 4:
            actions = actions[:, 0]
        actions = actions.to(dtype=torch.float32)
        if actions.shape[-1] != self.config.action_dim:
            raise ValueError(
                f"RoboEval SmolVLA expects action dim {self.config.action_dim}, got {actions.shape[-1]}."
            )
        if actions.shape[-2] != self.config.chunk_size:
            raise ValueError(
                f"RoboEval SmolVLA expects {self.config.chunk_size}-step chunks, got {actions.shape[-2]}."
            )
        return actions

    def _prepare_task_id(self, batch: dict[str, Tensor], batch_size: int, device: torch.device) -> Tensor:
        task_id = _scalar_field(batch, "task_id")
        if task_id is None:
            raise KeyError("RoboEval SmolVLA batches must contain `task_id`.")
        task_id = task_id.to(device=device, dtype=torch.long).reshape(batch_size)
        return task_id.clamp(0, self.config.num_tasks - 1)

    def _prepare_advantage(
        self, batch: dict[str, Tensor], batch_size: int, device: torch.device
    ) -> Tensor:
        advantage = _scalar_field(batch, "advantage")
        if advantage is None:
            advantage = _scalar_field(batch, "advantage_conditioned")
        if advantage is None:
            return torch.zeros(batch_size, device=device, dtype=torch.float32)
        return advantage.to(device=device, dtype=torch.float32).reshape(batch_size).clamp(-2.0, 2.0)

    def _prepare_episode_step(
        self, batch: dict[str, Tensor], batch_size: int, device: torch.device
    ) -> Tensor:
        episode_step = _scalar_field(batch, "episode_step")
        if episode_step is None:
            return torch.zeros(batch_size, device=device, dtype=torch.float32)
        return episode_step.to(device=device, dtype=torch.float32).reshape(batch_size)

    @staticmethod
    def _targets(batch: dict[str, Tensor]) -> dict[str, Tensor]:
        keys = (
            "success_target",
            "completion_target",
            "completion_weight_scale",
            "stage_target",
            "stage_mask",
            "togo_target",
            "togo_mask",
            "wm_vector_target",
            "wm_vector_mask",
            "success_future_target",
            "completion_future_target",
            "action_is_pad",
        )
        targets = {}
        for key in keys:
            if key in batch and batch[key] is not None:
                value = torch.as_tensor(batch[key])
                if key not in {"stage_target", "stage_mask", "togo_target", "togo_mask", "wm_vector_target", "wm_vector_mask", "action_is_pad"}:
                    if value.ndim >= 2 and value.shape[-1] == 1:
                        value = value.squeeze(-1)
                targets[key] = value
        return targets

    # ------------------------------------------------------------------ policy API
    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ):
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)
        bsize = state.shape[0]
        device = state.device
        task_id = self._prepare_task_id(batch, bsize, device)
        advantage = self._prepare_advantage(batch, bsize, device)
        episode_step = self._prepare_episode_step(batch, bsize, device)
        targets = self._targets(batch)
        per_sample_loss, metrics = self.model.forward(
            images,
            img_masks,
            state,
            actions,
            task_id=task_id,
            advantage=advantage,
            episode_step=episode_step,
            targets=targets,
            noise=noise,
            time=time,
        )
        if reduction == "none":
            return per_sample_loss, metrics
        if reduction == "mean":
            return per_sample_loss.mean(), metrics
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    def _get_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        use_cfg: bool | None = None,
        cfg_weight: float | None = None,
        return_preds: bool = False,
        **kwargs: Any,
    ):
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        bsize = state.shape[0]
        device = state.device
        task_id = self._prepare_task_id(batch, bsize, device)
        episode_step = self._prepare_episode_step(batch, bsize, device)
        result = self.model.sample_actions(
            images,
            img_masks,
            state,
            task_id,
            noise=noise,
            use_cfg=use_cfg,
            cfg_weight=cfg_weight,
            episode_step=episode_step,
            return_preds=return_preds,
        )
        if return_preds:
            actions, preds = result
        else:
            actions, preds = result, None
        actions = actions[:, :, : self.config.action_dim]
        if return_preds:
            return actions, preds
        return actions

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        self.eval()
        batch = dict(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        return self._get_action_chunk(batch, **kwargs)

    @torch.no_grad()
    def predict_action_chunk_with_preds(self, batch: dict[str, Tensor], **kwargs: Any):
        self.eval()
        batch = dict(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        return self._get_action_chunk(batch, return_preds=True, **kwargs)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        self.eval()
        batch = dict(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        if len(self._queues[ACTION]) == 0:
            actions = self._get_action_chunk(batch, **kwargs)
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])
        return self._queues[ACTION].popleft()

    @torch.no_grad()
    def predict_heads(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return prefix value-head predictions (and no action sampling)."""
        self.eval()
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        bsize = state.shape[0]
        device = state.device
        task_id = self._prepare_task_id(batch, bsize, device)
        episode_step = self._prepare_episode_step(batch, bsize, device)
        prefix_out, _, _, meta = self.model._prefill_prefix(
            images, img_masks, state, task_id, inference=True, use_cache=False
        )
        time_feat = self.model._time_features(episode_step, bsize, device)
        preds = self.model._prefix_predictions(prefix_out, meta, time_feat)
        return {
            "success_pred": preds["success_pred"],
            "completion_pred": preds["completion_pred"],
            "stage_pred": preds["stage_pred"],
            "togo_pred": preds["togo_pred"],
        }

    def action_log_prob(self, batch: dict[str, Tensor]) -> Tensor:
        raise NotImplementedError(
            "RoboEval SmolVLA is a continuous flow-matching policy; action_log_prob is not implemented."
        )
