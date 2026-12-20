"""CPU smoke/unit tests for the RoboEval-adapted SmolVLA policy."""

from __future__ import annotations

import copy

import torch
from transformers import SmolVLMConfig

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

import lam.policies  # noqa: F401  (registers the policy config)
from lam.policies.smolvla_roboeval import SmolVLARoboEvalConfig, SmolVLARoboEvalPolicy


def _tiny_vlm_config() -> dict:
    text_cfg = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
    )
    vision_cfg = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
    )
    return SmolVLMConfig(
        text_config=text_cfg, vision_config=vision_cfg, scale_factor=2
    ).to_dict()


def _tiny_policy(**overrides) -> SmolVLARoboEvalPolicy:
    inp = {
        f"{OBS_IMAGES}.head_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(30,)),
    }
    out = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(14,))}
    kwargs = dict(
        input_features=inp,
        output_features=out,
        vlm_config=_tiny_vlm_config(),
        image_keys=("head_rgb",),
        resize_imgs_with_padding=(64, 64),
        num_vlm_layers=4,
        expert_width_multiplier=0.5,
        aux_time_hidden=32,
        state_sincos_dim=32,
        device="cpu",
        neutral_prob_at_zero=0.0,
        neutral_prob_at_max=0.0,
    )
    kwargs.update(overrides)
    return SmolVLARoboEvalPolicy(SmolVLARoboEvalConfig(**kwargs))


def _batch(b: int = 2, with_targets: bool = True) -> dict[str, torch.Tensor]:
    batch = {
        f"{OBS_IMAGES}.head_rgb": torch.randn(b, 3, 64, 64),
        OBS_STATE: torch.randn(b, 30),
        ACTION: torch.randn(b, 30, 14),
        "task_id": torch.tensor([0, 3][:b]),
        "advantage": torch.tensor([2.0, -1.0][:b]),
        "episode_step": torch.tensor([10.0, 20.0][:b]),
    }
    if with_targets:
        batch.update(
            {
                "success_target": torch.tensor([1.0, 0.0][:b]),
                "completion_target": torch.tensor([0.5, 0.0][:b]),
                "completion_weight_scale": torch.ones(b),
                "stage_target": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]] * b),
                "stage_mask": torch.tensor([[1, 1, 0, 0, 0]] * b, dtype=torch.bool),
                "togo_target": torch.linspace(0.2, 0.8, 11).repeat(b, 1),
                "togo_mask": torch.ones(b, 11, dtype=torch.bool),
                "wm_vector_target": torch.zeros(b, 17),
                "wm_vector_mask": torch.ones(b, 17, dtype=torch.bool),
                "completion_future_target": torch.tensor([0.6, 0.2][:b]),
                "action_is_pad": torch.zeros(b, 30, dtype=torch.bool),
            }
        )
    return batch


def test_config_registration():
    cls = PreTrainedConfig.get_choice_class("smolvla_roboeval")
    assert cls is SmolVLARoboEvalConfig


def test_roboval_wrapper_is_separate_policy():
    # The RoboEval policy registers separately and leaves the vanilla SmolVLA policy registration intact.
    assert SmolVLARoboEvalPolicy.name == "smolvla_roboeval"
    assert PreTrainedConfig.get_choice_class("smolvla_lam").__name__ == "SmolVLAConfig"


def test_prefix_token_groups_and_leakage():
    policy = _tiny_policy()
    model = policy.model.eval()
    batch = _batch(with_targets=False)
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    task_id = policy._prepare_task_id(batch, state.shape[0], state.device)
    tokens, pad, att, meta = model.embed_prefix(images, img_masks, state, task_id, inference=True)

    # images + V query + task + 30 state dims + 2 continuous + advantage = num_images + 35
    assert meta["value_query_index"] == meta["num_image_tokens"]
    assert meta["task_index"] == meta["num_image_tokens"] + 1
    assert meta["state_range"] == (meta["num_image_tokens"] + 2, meta["num_image_tokens"] + 34)
    assert meta["advantage_index"] == meta["num_image_tokens"] + 34
    assert tokens.shape[1] == meta["num_image_tokens"] + 35
    assert pad.shape == tokens.shape[:2]
    assert att.shape == tokens.shape[:2]

    att_2d = make_att_2d_masks(pad, att)
    v_idx = meta["value_query_index"]
    task_idx = meta["task_index"]
    state_start, state_end = meta["state_range"]
    adv_idx = meta["advantage_index"]

    # Group 0: images + value query + task see each other; they cannot see state or advantage.
    assert att_2d[:, v_idx, task_idx].all()
    assert not att_2d[:, v_idx, state_start:state_end].any()
    assert not att_2d[:, v_idx, adv_idx].any()
    assert not att_2d[:, task_idx, state_start:state_end].any()
    assert not att_2d[:, task_idx, adv_idx].any()
    # State sees group 0 + itself, not the advantage token.
    assert att_2d[:, state_start, v_idx].all()
    assert att_2d[:, state_start, state_end - 1].all()
    assert not att_2d[:, state_start, adv_idx].any()
    # Advantage sees everything before it.
    assert att_2d[:, adv_idx, : adv_idx + 1].all()


def test_advantage_token_neutral_schedule(monkeypatch):
    policy = _tiny_policy(
        neutral_prob_at_zero=0.5,
        neutral_prob_at_max=0.1,
        max_adv_for_neutral=2.0,
    )
    model = policy.model.eval()
    adv = torch.tensor([-1.0, 0.0, 2.0])
    # Uniform draw = 0: every non-negative advantage is neutral because p_neutral > 0.
    monkeypatch.setattr(torch, "rand", lambda *shape, **kw: torch.zeros(shape, **kw))
    token0, active0 = model._compute_advantage_token(adv, 3, torch.device("cpu"), inference=False)
    assert not active0.any()
    assert torch.count_nonzero(token0) == 0
    # Uniform draw = 1: negative is neutral, non-negative is active.
    monkeypatch.setattr(torch, "rand", lambda *shape, **kw: torch.ones(shape, **kw))
    token1, active1 = model._compute_advantage_token(adv, 3, torch.device("cpu"), inference=False)
    assert active1.tolist() == [False, True, True]
    assert torch.count_nonzero(token1[0]) == 0
    assert torch.count_nonzero(token1[1]) > 0
    # Inference is always conditioned.
    _, active_inf = model._compute_advantage_token(adv, 3, torch.device("cpu"), inference=True)
    assert active_inf.all()


def test_forward_losses_and_gradients():
    policy = _tiny_policy(train_expert_only=False)
    batch = _batch(with_targets=True)
    loss, info = policy(batch)
    assert torch.isfinite(loss)
    for key in (
        "action_loss",
        "success_loss",
        "completion_loss",
        "stage_loss",
        "togo_loss",
        "wm_flow_vector_loss",
        "wm_flow_completion_loss",
    ):
        assert key in info and torch.isfinite(torch.tensor(info[key]))
    assert info["success_loss"] > 0
    assert info["completion_loss"] > 0
    assert info["stage_loss"] > 0
    assert info["togo_loss"] > 0
    assert info["wm_flow_vector_loss"] > 0
    loss.backward()

    model = policy.model
    for name, param in (
        ("task token", model.task_input_embedding.weight),
        ("task AdaRMS", model.task_adarms_embedding.weight),
        ("advantage token", model.advantage_token),
        ("advantage AdaRMS", model.advantage_adarms_vec),
        ("value query", model.value_query_token),
        ("success head", model.success_head.weight),
        ("wm-flow query", model.wm_flow_query_token),
        ("wm-flow head", model.wm_flow_vector_head.weight),
        ("state embedding", model.state_embedding.weight),
        ("action input projection", model.action_in_proj.weight),
    ):
        assert param.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has a non-finite gradient"

    # The behavioural targets are absent in plain demonstrations: loss stays finite (aux heads 0).
    demo_batch = _batch(with_targets=False)
    demo_loss, demo_info = policy(demo_batch)
    assert torch.isfinite(demo_loss)
    assert demo_info["success_loss"] == 0.0
    assert demo_info["wm_flow_vector_loss"] == 0.0


def test_value_heads_do_not_leak_state_or_advantage():
    policy = _tiny_policy()
    policy.eval()
    batch = _batch(with_targets=False)
    base = policy.predict_heads(batch)
    changed = copy.deepcopy(batch)
    changed[OBS_STATE] = changed[OBS_STATE] + 3.0
    changed["advantage"] = -changed["advantage"]
    preds = policy.predict_heads(changed)
    for key in base:
        assert torch.allclose(base[key], preds[key], atol=1e-5), f"{key} depends on state/advantage"

    changed_task = copy.deepcopy(batch)
    changed_task["task_id"] = (changed_task["task_id"] + 1) % 8
    preds_task = policy.predict_heads(changed_task)
    # The task token is in the V query's attention group, so changing it must change the heads.
    assert not torch.allclose(base["success_pred"], preds_task["success_pred"])


def test_sampling_shapes_preds_and_cfg_single_prefix(monkeypatch):
    policy = _tiny_policy()
    policy.eval()
    batch = _batch(with_targets=False)
    infer_batch = {k: v for k, v in batch.items() if k != ACTION}

    actions, preds = policy.predict_action_chunk_with_preds(batch, use_cfg=False)
    assert actions.shape == (2, 30, 14)
    for key in ("success_pred", "completion_pred", "stage_pred", "togo_pred", "wm_flow_resid"):
        assert key in preds
    assert preds["success_pred"].shape == (2,)
    assert preds["stage_pred"].shape == (2, 5)
    assert preds["togo_pred"].shape == (2, 11)
    assert preds["wm_flow_resid"].shape == (2, 17)

    # CFG must run the prefix only once and reuse its KV cache for the unconditional suffix pass.
    calls = {"n": 0}
    original = policy.model._prefill_prefix

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(policy.model, "_prefill_prefix", counted)
    actions_cfg = policy.predict_action_chunk(infer_batch, use_cfg=True, cfg_weight=2.0)
    assert calls["n"] == 1
    assert actions_cfg.shape == (2, 30, 14)
    assert torch.isfinite(actions_cfg).all()
    policy.reset()
    actions_no_cfg = policy.predict_action_chunk(infer_batch, use_cfg=False)
    assert not torch.allclose(actions_cfg, actions_no_cfg)

    # select_action uses the chunk queue.
    policy.reset()
    a0 = policy.select_action(infer_batch)
    assert a0.shape == (2, 14)
    assert torch.isfinite(a0).all()


def test_action_pad_mask_excludes_padded_flow_steps():
    policy = _tiny_policy()
    batch = _batch(with_targets=True)
    batch["action_is_pad"] = torch.ones(2, 30, dtype=torch.bool)
    # All steps padded: action loss is 0, head losses still present.
    loss, info = policy(batch)
    assert torch.isfinite(loss)
    assert info["action_loss"] == 0.0
