# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025]. 
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5,
"""
import sys
from pathlib import Path

# Add workspace root to Python path if not already there
_workspace_root = Path(__file__).parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image



from starVLA.training.trainer_utils import initialize_overwatch
from deployment.model_server.tools.image_tools import to_pil_preserve

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader_dynamic_v0 import get_action_model, FlowmatchingActionHead, GatedMLP, MultiStepGatedMLP, PerLayerHeadGating
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY

import torch

@FRAMEWORK_REGISTRY.register("QwenGR00TDynamic35")
class Qwen_GR00T(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        # align dims --> we should put them to config or no?
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size
        print(config)

        if not isinstance(config.datasets.vla_data.future_offset, int):
            raise NotImplementedError("QwenGR00TDynamic35 fixed layout currently supports one future_offset.")

        hidden_dim = config.framework.qwenvl.vl_hidden_dim
        fixed_layout_cfg = config.datasets.vla_data.get("fixed_layout", {})
        self.use_input_query_tokens = bool(fixed_layout_cfg.get("learnable_query_tokens", True))
        self.num_input_query_tokens = int(fixed_layout_cfg.get("num_query_tokens", 32))
        self.short_future_head = GatedMLP(hidden_dim)
        self.long_event_head = GatedMLP(hidden_dim)
        if self.use_input_query_tokens:
            self.input_query_embeddings = nn.Parameter(torch.empty(self.num_input_query_tokens, hidden_dim))
            nn.init.normal_(self.input_query_embeddings, mean=0.0, std=0.02)
        else:
            self.input_query_embeddings = None

        short_params = sum(p.numel() for p in self.short_future_head.parameters())
        long_params = sum(p.numel() for p in self.long_event_head.parameters())
        query_params = self.input_query_embeddings.numel() if self.input_query_embeddings is not None else 0
        print(f"Initialized short future head | Params: {short_params/1e6:.2f}M")
        print(f"Initialized shared long event head | Params: {long_params/1e6:.2f}M")
        print(f"Initialized input-level query embeddings | Params: {query_params/1e6:.4f}M")
        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)  # 修复后续引用

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size
    

    def nfp_loss(self, nfp_outputs, nfp_targets):
        if nfp_outputs.numel() == 0 or nfp_targets.numel() == 0:
            device = nfp_outputs.device
            return torch.tensor(0.0, device=device, requires_grad=True), \
                torch.tensor(0.0, device=device, requires_grad=True)
        mse_loss = torch.nn.functional.mse_loss(nfp_outputs, nfp_targets, reduction='none').mean(-1)
        mse_loss = mse_loss.sum() / (nfp_outputs.shape[0] + 1e-12)

        cosine_loss = torch.nn.functional.cosine_embedding_loss(nfp_outputs, nfp_targets, torch.ones(nfp_outputs.size(0)).to(nfp_outputs.device), reduction='none')
        cosine_loss = cosine_loss.sum() / (nfp_outputs.shape[0] + 1e-12)

        return mse_loss, cosine_loss

    def _zero_loss(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(0.0, device=device, requires_grad=True)

    def _reshape_image_embeddings(self, image_embeddings: torch.Tensor, batch_size: int) -> torch.Tensor:
        hidden_dim = image_embeddings.shape[-1]
        return image_embeddings.reshape(batch_size, -1, hidden_dim)

    def _match_token_count(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        token_count = min(predictions.shape[1], targets.shape[1])
        return predictions[:, :token_count], targets[:, :token_count]

    def _masked_nfp_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: Optional[List[bool]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if sample_mask is None:
            return self.nfp_loss(
                predictions.reshape(-1, predictions.shape[-1]),
                targets.reshape(-1, targets.shape[-1]),
            )
        if not any(bool(flag) for flag in sample_mask):
            return self._zero_loss(predictions.device), self._zero_loss(predictions.device)
        mask = torch.as_tensor(sample_mask, device=predictions.device, dtype=torch.bool)
        predictions = predictions[mask].reshape(-1, predictions.shape[-1])
        targets = targets[mask].reshape(-1, targets.shape[-1])
        return self.nfp_loss(predictions, targets)

    def _pool_event_hidden(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states.mean(dim=1)

        if attention_mask.ndim != 2:
            raise ValueError(f"Expected 2D attention_mask for event pooling, got {attention_mask.shape}.")
        if attention_mask.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                f"attention_mask length {attention_mask.shape[1]} does not match "
                f"hidden state length {hidden_states.shape[1]}."
            )

        mask = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom

    def _run_qwen_hidden(
        self,
        qwen_inputs: dict,
        feature_layer_idx: int,
        fixed_positions: Optional[dict] = None,
    ) -> torch.Tensor:
        if fixed_positions is not None:
            qwen_inputs = self._prepare_qwen_inputs_with_query_embeddings(qwen_inputs, fixed_positions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            return outputs.hidden_states[1:][feature_layer_idx]

    def _prepare_qwen_inputs_with_query_embeddings(
        self,
        qwen_inputs: dict,
        fixed_positions: dict,
    ) -> dict:
        if not self.use_input_query_tokens:
            return qwen_inputs
        if self.input_query_embeddings is None:
            return qwen_inputs

        input_ids = qwen_inputs["input_ids"]
        query_start = int(fixed_positions["query_start"])
        query_end = int(fixed_positions["query_end"])
        query_len = query_end - query_start + 1
        if query_len != self.input_query_embeddings.shape[0]:
            raise ValueError(
                f"Fixed-layout query length {query_len} does not match "
                f"num_query_tokens={self.input_query_embeddings.shape[0]}."
            )

        input_embedding = self.qwen_vl_interface.model.get_input_embeddings()
        inputs_embeds = input_embedding(input_ids).clone()
        query_embeds = self.input_query_embeddings.to(
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        ).unsqueeze(0).expand(inputs_embeds.shape[0], -1, -1)
        inputs_embeds[:, query_start:query_end + 1, :] = query_embeds

        prepared_inputs = {k: v for k, v in qwen_inputs.items() if k != "input_ids"}
        prepared_inputs["inputs_embeds"] = inputs_embeds
        prepared_inputs["position_ids"] = self.qwen_vl_interface.prepare_multimodal_position_ids(
            input_ids=input_ids,
            attention_mask_2d=qwen_inputs["attention_mask"],
            image_grid_thw=qwen_inputs.get("image_grid_thw", None),
            video_grid_thw=qwen_inputs.get("video_grid_thw", None),
            mm_token_type_ids=qwen_inputs.get("mm_token_type_ids", None),
        )
        return prepared_inputs

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """

        """
        if isinstance(examples, dict) and "qwen_inputs" in examples:
            batch = examples
            device = next(self.parameters()).device

            qwen_inputs_cpu = batch["qwen_inputs"]
            qwen_future_inputs_cpu = batch["qwen_future_inputs"]
            qwen_prev_inputs_cpu = batch.get("qwen_prev_inputs", None)
            qwen_next_inputs_cpu = batch.get("qwen_next_inputs", None)
            qwen_prev_target_inputs_cpu = batch.get("qwen_prev_target_inputs", None)
            qwen_next_target_inputs_cpu = batch.get("qwen_next_target_inputs", None)
            qwen_fixed_positions = batch.get("qwen_fixed_positions", None)
            qwen_prev_fixed_positions = batch.get("qwen_prev_fixed_positions", None)
            qwen_next_fixed_positions = batch.get("qwen_next_fixed_positions", None)
            qwen_inputs = {k: v.to(device, non_blocking=True) for k, v in qwen_inputs_cpu.items()}
            qwen_future_image_inputs = {k: v.to(device, non_blocking=True) for k, v in qwen_future_inputs_cpu.items()}
            qwen_prev_image_inputs = (
                {k: v.to(device, non_blocking=True) for k, v in qwen_prev_inputs_cpu.items()}
                if qwen_prev_inputs_cpu is not None else None
            )
            qwen_next_image_inputs = (
                {k: v.to(device, non_blocking=True) for k, v in qwen_next_inputs_cpu.items()}
                if qwen_next_inputs_cpu is not None else None
            )
            qwen_prev_target_inputs = (
                {k: v.to(device, non_blocking=True) for k, v in qwen_prev_target_inputs_cpu.items()}
                if qwen_prev_target_inputs_cpu is not None else None
            )
            qwen_next_target_inputs = (
                {k: v.to(device, non_blocking=True) for k, v in qwen_next_target_inputs_cpu.items()}
                if qwen_next_target_inputs_cpu is not None else None
            )

            instructions = batch.get("instructions", None)
            actions = batch["actions"]
            state = batch.get("state", None)
            has_rnd_prev = batch.get("has_rnd_prev", None)
            has_rnd_next = batch.get("has_rnd_next", None)

        else:
            batch_images = [example["image"] for example in examples]
            batch_future_images = [example["all_future_images"] for example in examples]
            instructions = [example["lang"] for example in examples]
            actions = [example["action"] for example in examples]
            state = [example["state"] for example in examples] if "state" in examples[0] else None

            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
            qwen_future_image_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_future_images, instructions=instructions)
            qwen_prev_image_inputs = None
            qwen_next_image_inputs = None
            qwen_prev_target_inputs = None
            qwen_next_target_inputs = None
            qwen_fixed_positions = None
            qwen_prev_fixed_positions = None
            qwen_next_fixed_positions = None
            has_rnd_prev = None
            has_rnd_next = None

        if qwen_fixed_positions is None:
            raise ValueError("QwenGR00TDynamic35 requires fixed-layout qwen_fixed_positions from the dataloader.")

        future_image_embeddings = self.qwen_vl_interface.build_image_embeddings(**qwen_future_image_inputs)
        if future_image_embeddings is None:
            raise ValueError("Future image embeddings are required for short future prediction.")

        feature_layer_idx = getattr(
            getattr(self.config.framework, "next_frame_predict_model", None),
            "vlm_feature_layer",
            -1
        )
        last_hidden = self._run_qwen_hidden(qwen_inputs, feature_layer_idx, qwen_fixed_positions)

        query_start = int(qwen_fixed_positions["query_start"])
        query_end = int(qwen_fixed_positions["query_end"])
        short_features = last_hidden[:, query_start:query_end + 1, :]

        head_dtype = next(self.short_future_head.parameters()).dtype
        short_features = short_features.to(dtype=head_dtype)
        future_targets = self._reshape_image_embeddings(future_image_embeddings.to(dtype=head_dtype), last_hidden.shape[0])

        short_outputs = self.short_future_head(short_features.reshape(-1, short_features.shape[-1]))
        short_outputs = short_outputs.reshape(short_features.shape[0], short_features.shape[1], -1)
        short_outputs, future_targets = self._match_token_count(short_outputs, future_targets)
        nfp_mse_loss, nfp_cosine_loss = self.nfp_loss(
            short_outputs.reshape(-1, short_outputs.shape[-1]),
            future_targets.reshape(-1, future_targets.shape[-1]),
        )
        nfp_mse_loss, nfp_cosine_loss = [nfp_mse_loss], [nfp_cosine_loss]
        nfp_feature = short_outputs.detach().clone()

        def compute_event_loss(qwen_event_inputs, qwen_event_positions, qwen_target_inputs, sample_mask):
            zero_loss = self._zero_loss(last_hidden.device)
            if qwen_event_inputs is None or qwen_event_positions is None or qwen_target_inputs is None:
                return zero_loss, zero_loss
            if sample_mask is not None and not any(bool(flag) for flag in sample_mask):
                return zero_loss, zero_loss

            event_hidden = self._run_qwen_hidden(qwen_event_inputs, feature_layer_idx, qwen_event_positions)
            event_context = self._pool_event_hidden(
                event_hidden,
                qwen_event_inputs.get("attention_mask", None),
            ).to(dtype=head_dtype)

            target_embeddings = self.qwen_vl_interface.build_image_embeddings(**qwen_target_inputs)
            if target_embeddings is None:
                return zero_loss, zero_loss
            event_targets = self._reshape_image_embeddings(target_embeddings.to(dtype=head_dtype), event_hidden.shape[0])
            event_targets = event_targets.mean(dim=1)

            event_outputs = self.long_event_head(event_context)
            return self._masked_nfp_loss(event_outputs, event_targets, sample_mask)

        prev_nfp_mse_loss, prev_nfp_cosine_loss = compute_event_loss(
            qwen_prev_image_inputs,
            qwen_prev_fixed_positions,
            qwen_prev_target_inputs,
            has_rnd_prev,
        )
        next_nfp_mse_loss, next_nfp_cosine_loss = compute_event_loss(
            qwen_next_image_inputs,
            qwen_next_fixed_positions,
            qwen_next_target_inputs,
            has_rnd_next,
        )

        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )  # [B, T_full, action_dim]
            actions_target = actions[:, -(self.future_action_window_size+1):, :]  # (B, chunk_len, action_dim)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
            if nfp_feature.ndim == 4:
                nfp_feature_repeated = nfp_feature.repeat(1, repeated_diffusion_steps, 1, 1)
            else:
                nfp_feature_repeated = nfp_feature.repeat(repeated_diffusion_steps, 1, 1)
            
            state_repeated = None
            if state is not None:
                state = torch.tensor(
                    np.array(state), device=last_hidden.device, dtype=last_hidden.dtype
                )
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)
            
            action_loss = self.action_model(last_hidden_repeated, actions_target_repeated, nfp_feature_repeated, state_repeated)  # (B, chunk_len, action_dim)

        loss_dict = {"raw_action_loss": action_loss}
        if getattr(self.config.framework, "use_action_policy_loss", True):
            loss = action_loss
        else:
            loss = 0.0

        next_frame_cfg = getattr(self.config.framework, "next_frame_predict_model", None)
        short_future_loss_weight = float(getattr(next_frame_cfg, "short_future_loss_weight", 1.0))
        for i, (mse_loss, cosine_loss) in enumerate(zip(nfp_mse_loss, nfp_cosine_loss)):
            short_future_loss = 0.1 * mse_loss + cosine_loss
            loss += short_future_loss_weight * short_future_loss
            loss_dict[f"nfp_mse_loss_{i}"] = mse_loss
            loss_dict[f"nfp_cosine_loss_{i}"] = cosine_loss
            loss_dict[f"short_future_loss_{i}"] = short_future_loss
        prev_event_loss_weight = float(getattr(next_frame_cfg, "prev_event_loss_weight", 1.0))
        next_event_loss_weight = float(getattr(next_frame_cfg, "next_event_loss_weight", 1.0))
        prev_event_loss = 0.1 * prev_nfp_mse_loss + prev_nfp_cosine_loss
        next_event_loss = 0.1 * next_nfp_mse_loss + next_nfp_cosine_loss
        loss += prev_event_loss_weight * prev_event_loss
        loss += next_event_loss_weight * next_event_loss
        loss_dict["prev_nfp_mse_loss"] = prev_nfp_mse_loss
        loss_dict["prev_nfp_cosine_loss"] = prev_nfp_cosine_loss
        loss_dict["next_nfp_mse_loss"] = next_nfp_mse_loss
        loss_dict["next_nfp_cosine_loss"] = next_nfp_cosine_loss
        loss_dict["prev_event_loss"] = prev_event_loss
        loss_dict["next_event_loss"] = next_event_loss
        loss_dict["action_loss"] = loss
        return loss_dict

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory
        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        
        if type(examples) is not list and "qwen_inputs" not in examples:
            examples = [examples]
        if isinstance(examples, dict):
            batch = examples
            device = next(self.parameters()).device
            state = batch.get("state", None)
            qwen_inputs_cpu = batch["qwen_inputs"]
            qwen_fixed_positions = batch.get("qwen_fixed_positions", None)
            qwen_inputs = {k: v.to(device, non_blocking=True) for k, v in qwen_inputs_cpu.items()}
        else:
            raise ValueError("QwenGR00TDynamic35.predict_action requires fixed-layout preprocessed batch inputs.")
        if qwen_fixed_positions is None:
            raise ValueError("QwenGR00TDynamic35.predict_action requires qwen_fixed_positions.")
        
        feature_layer_idx = getattr(
            getattr(self.config.framework, "next_frame_predict_model", None),
            "vlm_feature_layer",
            -1
        )
        last_hidden = self._run_qwen_hidden(qwen_inputs, feature_layer_idx, qwen_fixed_positions)
        query_start = int(qwen_fixed_positions["query_start"])
        query_end = int(qwen_fixed_positions["query_end"])
        short_features = last_hidden[:, query_start:query_end + 1, :]
        head_dtype = next(self.short_future_head.parameters()).dtype
        short_features = short_features.to(dtype=head_dtype)
        nfp_outputs = self.short_future_head(short_features.reshape(-1, short_features.shape[-1]))
        nfp_feature = nfp_outputs.reshape(short_features.shape[0], short_features.shape[1], -1)

        state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype) if state is not None else None
        
        # Step 4: Action Expert Forward
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(last_hidden, nfp_feature, state)  # (B, chunk_len, action_dim)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}



if __name__ == "__main__":
    from omegaconf import OmegaConf
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./examples/Robotwin/train_files/starvla_cotrain_robotwin.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    args.config_yaml = "examples/MultiRobot/train_files/starvla_cotrain_multiRobot.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    # cfg.framework.action_model.action_hidden_dim = 2048

    # cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Florence-2-large"
    

    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)



    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }
    sample2 = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample2]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(examples=[sample]) #, state=[batch[0]["state"]]
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")

    # # Advance: try forward model with dataloader
    # # can be fake sample， but here get from dataloader for simpler
    vla_dataset_cfg = cfg.datasets.vla_data
    from torch.utils.data import DataLoader
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
    cfg.datasets.vla_data.include_state = "False"
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1,  # For Debug
        collate_fn=collate_fn,
    )
    # forward model with dataloader
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        # try get model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model(batch)
        # break

    action = model.predict_action(examples=batch)
    print("Finished")
