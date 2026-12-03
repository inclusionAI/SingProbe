from __future__ import annotations

import os
from typing import Any

from sglang.srt.arg_groups.overrides import model_config_of, resolving_view


def validate_token_probe(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.probe_ckpt is None:
        return

    architectures = model_config_of(server_args).hf_config.architectures or []
    # DeepseekV41Config rewrites V4.1 to this shared architecture.
    decoder_architectures = {
        "LlamaForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Gemma4ForConditionalGeneration",
        "GptOssForCausalLM",
        "GlmMoeDsaForCausalLM",
        "HYV3ForCausalLM",
        "MiniMaxM2ForCausalLM",
        "Step3p7ForConditionalGeneration",
    }
    supported_architectures = {
        *decoder_architectures,
        "DeepseekV4ForCausalLM",
        "BailingMoeV3ForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Glm5NextForConditionalGeneration",
    }
    if not supported_architectures.intersection(architectures):
        raise ValueError(
            "--probe-ckpt is not wired for this architecture; supported "
            f"architectures are {sorted(supported_architectures)}; got "
            f"architectures={architectures!r}."
        )
    if cfg.pp_size != 1:
        raise ValueError("--probe-ckpt does not support pipeline parallelism")
    if cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
        raise ValueError("--probe-ckpt does not support context parallelism")

    for field, option in (
        ("enable_encoder_swa_bounded_replay", "encoder SWA bounded replay"),
        ("enable_mixed_chunk", "mixed chunk prefill"),
        ("enable_layernorm_sp", "layernorm sequence parallelism"),
        ("enable_attn_tp_input_scattered", "attention TP input scattering"),
        (
            "enable_hierarchical_cache",
            "hierarchical cache (probe KV is not transferred)",
        ),
    ):
        if getattr(cfg, field, False):
            raise ValueError(f"--probe-ckpt does not support {option}")
    if cfg.disaggregation_mode != "null":
        raise ValueError("--probe-ckpt does not support disaggregated serving")

    if decoder_architectures.intersection(architectures) and getattr(
        cfg, "enable_pdmux", False
    ):
        raise ValueError(f"Token probes for {architectures} do not support PD multiplexing")

    if cfg.speculative_algorithm is None:
        return

    if {
        *decoder_architectures,
        "Qwen4ExpForConditionalGeneration",
        "Glm5NextForConditionalGeneration",
    }.intersection(architectures):
        raise ValueError(
            f"--probe-ckpt for {architectures} currently requires "
            "non-speculative decoding"
        )

    draft_path = cfg.speculative_draft_model_path
    same_checkpoint = draft_path is None
    if draft_path is not None:
        if os.path.exists(draft_path) or os.path.exists(cfg.model_path):
            same_checkpoint = os.path.realpath(draft_path) == os.path.realpath(
                cfg.model_path
            )
        else:
            same_checkpoint = draft_path.rstrip("/") == cfg.model_path.rstrip("/")

    if (
        cfg.speculative_algorithm != "EAGLE"
        or cfg.speculative_eagle_topk != 1
        or not same_checkpoint
    ):
        raise ValueError(
            "--probe-ckpt supports speculative decoding only with bundled "
            "MTP/NEXTN from the target checkpoint; got "
            f"algorithm={cfg.speculative_algorithm!r}, "
            f"topk={cfg.speculative_eagle_topk!r}, "
            f"draft_model={draft_path!r}."
        )
