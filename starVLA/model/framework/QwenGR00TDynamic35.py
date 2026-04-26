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

        if isinstance(config.datasets.vla_data.future_offset, int):
            self.nfp_head_num = 1
            self.nfp_head = GatedMLP(config.framework.qwenvl.vl_hidden_dim)
            total_params = sum(p.numel() for p in self.nfp_head.parameters())
            print(f"Initialized GatedMLP for NFP head (1 step) | Params: {total_params/1e6:.2f}M")
        else:
            self.nfp_head_num = len(config.datasets.vla_data.future_offset)
            self.nfp_head = nn.ModuleList([
                GatedMLP(config.framework.qwenvl.vl_hidden_dim)
                for _ in range(self.nfp_head_num)
            ])
            # self.nfp_head = MultiStepGatedMLP(config.framework.qwenvl.vl_hidden_dim, self.nfp_head_num)
            if self.config.framework.next_frame_predict_model.action_condition_mode == "gate":
                self.nfp_head_gating = PerLayerHeadGating(self.config.framework.action_model.diffusion_model_cfg.num_layers // 4, self.nfp_head_num)
            total_params = sum(p.numel() for p in self.nfp_head.parameters())
            print(f"Initialized MultiStepGatedMLP for NFP head with {self.nfp_head_num} future steps. | Total Params: {total_params/1e6:.2f}M")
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

    def _get_aux_nfp_head(self):
        if isinstance(self.nfp_head, nn.ModuleList):
            return self.nfp_head[0]
        return self.nfp_head

    def _compute_directional_nfp_loss(
        self,
        qwen_pred_inputs: Optional[dict],
        qwen_target_inputs: Optional[dict],
        sample_mask: Optional[List[bool]],
        feature_layer_idx: int,
        image_token_id: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero_loss = self._zero_loss(device)
        if qwen_pred_inputs is None or qwen_target_inputs is None or sample_mask is None:
            return zero_loss, zero_loss
        if not any(bool(flag) for flag in sample_mask):
            return zero_loss, zero_loss

        pred_image_mask = qwen_pred_inputs["input_ids"] == image_token_id
        target_embeddings = self.qwen_vl_interface.build_image_embeddings(**qwen_target_inputs)
        if target_embeddings is None:
            return zero_loss, zero_loss

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred_outputs = self.qwen_vl_interface(
                **qwen_pred_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            pred_hidden = pred_outputs.hidden_states[1:][feature_layer_idx]

        pred_tokens = pred_hidden[pred_image_mask]
        aux_head = self._get_aux_nfp_head()
        aux_dtype = next(aux_head.parameters()).dtype
        if pred_tokens.dtype != aux_dtype:
            pred_tokens = pred_tokens.to(dtype=aux_dtype)
        if target_embeddings.dtype != aux_dtype:
            target_embeddings = target_embeddings.to(dtype=aux_dtype)

        pred_outputs = aux_head(pred_tokens)
        batch_size = qwen_pred_inputs["input_ids"].shape[0]
        hidden_dim = pred_outputs.shape[-1]
        pred_outputs = pred_outputs.reshape(batch_size, -1, hidden_dim)
        target_embeddings = target_embeddings.reshape(batch_size, -1, hidden_dim)

        mask = torch.as_tensor(sample_mask, device=pred_outputs.device, dtype=torch.bool)
        pred_outputs = pred_outputs[mask].reshape(-1, hidden_dim)
        target_embeddings = target_embeddings[mask].reshape(-1, hidden_dim)
        return self.nfp_loss(pred_outputs, target_embeddings)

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
            has_rnd_prev = None
            has_rnd_next = None

        image_token_id = 248056
        image_mask = qwen_inputs["input_ids"] == image_token_id
        future_image_embeddings = self.qwen_vl_interface.build_image_embeddings(**qwen_future_image_inputs)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            feature_layer_idx = getattr(
                getattr(self.config.framework, "next_frame_predict_model", None),
                "vlm_feature_layer",
                -1
            )
            last_hidden = qwenvl_outputs.hidden_states[1:][feature_layer_idx]   # [B, L, H]

        nfp_input = last_hidden[image_mask]
        nfp_head_dtype = next(self.nfp_head.parameters()).dtype
        if nfp_input.dtype != nfp_head_dtype:
            nfp_input = nfp_input.to(dtype=nfp_head_dtype)
        if future_image_embeddings.dtype != nfp_head_dtype:
            future_image_embeddings = future_image_embeddings.to(dtype=nfp_head_dtype)

        if nfp_input.shape[0] == 0:
            device = last_hidden.device
            zero_loss = torch.tensor(0.0, device=device, requires_grad=True)
            nfp_mse_loss = [zero_loss] * (self.nfp_head_num if self.nfp_head_num > 1 else 1)
            nfp_cosine_loss = [zero_loss] * (self.nfp_head_num if self.nfp_head_num > 1 else 1)
            B = last_hidden.shape[0]
            D = last_hidden.shape[-1]
            nfp_feature = torch.zeros(B, 1, D, device=device, dtype=last_hidden.dtype)
        
        elif self.nfp_head_num > 1:
            nfp_feature, nfp_mse_loss, nfp_cosine_loss = [], [], []
            B, T, V, P, D = last_hidden.shape[0], self.nfp_head_num, qwen_inputs['image_grid_thw'].shape[0] // last_hidden.shape[0], qwen_inputs['image_grid_thw'][0].prod().item() // 4, last_hidden.shape[-1]

            future_image_embeddings = future_image_embeddings.view(B, V, T, P, D)

            for i, head in enumerate(self.nfp_head):
                nfp_outputs = head(nfp_input)
                mse_loss, cosine_loss = self.nfp_loss(nfp_outputs, future_image_embeddings[:, :, i].reshape(-1, D))
                nfp_mse_loss.append(mse_loss)
                nfp_cosine_loss.append(cosine_loss)
                nfp_feature.append(nfp_outputs.reshape(B, -1, nfp_outputs.shape[-1]).detach().clone())

            if self.config.framework.next_frame_predict_model.action_condition_mode == "gate":
                nfp_feature = self.nfp_head_gating(nfp_feature)
            else:
                nfp_feature = torch.cat(nfp_feature, dim=1)

        else:
            nfp_outputs = self.nfp_head(nfp_input)
            nfp_mse_loss, nfp_cosine_loss = self.nfp_loss(nfp_outputs, future_image_embeddings)
            nfp_mse_loss, nfp_cosine_loss = [nfp_mse_loss], [nfp_cosine_loss]
            nfp_feature = nfp_outputs.reshape(last_hidden.shape[0], -1, nfp_outputs.shape[-1]).detach().clone()  # [B, num_future_image_tokens, H]

        prev_nfp_mse_loss, prev_nfp_cosine_loss = self._compute_directional_nfp_loss(
            qwen_prev_image_inputs,
            qwen_prev_target_inputs,
            has_rnd_prev,
            feature_layer_idx,
            image_token_id,
            last_hidden.device,
        )
        next_nfp_mse_loss, next_nfp_cosine_loss = self._compute_directional_nfp_loss(
            qwen_next_image_inputs,
            qwen_next_target_inputs,
            has_rnd_next,
            feature_layer_idx,
            image_token_id,
            last_hidden.device,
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

        for i, (mse_loss, cosine_loss) in enumerate(zip(nfp_mse_loss, nfp_cosine_loss)):
            loss += 0.1 * mse_loss + cosine_loss
            loss_dict[f"nfp_mse_loss_{i}"] = mse_loss
            loss_dict[f"nfp_cosine_loss_{i}"] = cosine_loss
        next_frame_cfg = getattr(self.config.framework, "next_frame_predict_model", None)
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
            qwen_inputs = {k: v.to(device, non_blocking=True) for k, v in qwen_inputs_cpu.items()}
        else:
            batch_images = [to_pil_preserve(example["image"]) for example in examples]  #  [B，[PLT]]
            instructions = [example["lang"] for example in examples]  # [B, str]
        
            state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]
            
            train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
            if train_obs_image_size:
                print(f"Resizing input images to training resolution: {train_obs_image_size}")
                batch_images = resize_images(batch_images, target_size=train_obs_image_size)
        
            # Step 1: QWenVL input format
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions, text_first=getattr(self.config.datasets.vla_data, "text_first", False))

        image_mask = qwen_inputs["input_ids"] == 248056
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            # last_hidden_state: [B, seq_len, H]
            feature_layer_idx = getattr(
                getattr(self.config.framework, "next_frame_predict_model", None),
                "vlm_feature_layer",
                -1
            )
            last_hidden = qwenvl_outputs.hidden_states[1:][feature_layer_idx]   # [B, L, H]

        nfp_input = last_hidden[image_mask]
            
        if self.nfp_head_num > 1:
            nfp_feature = []
            for i, head in enumerate(self.nfp_head):
                nfp_outputs = head(nfp_input)
                nfp_feature.append(nfp_outputs.reshape(last_hidden.shape[0], -1, nfp_outputs.shape[-1]))

            if self.config.framework.next_frame_predict_model.action_condition_mode == "gate":
                nfp_feature = self.nfp_head_gating(nfp_feature)
            else:
                nfp_feature = torch.cat(nfp_feature, dim=1)

        else:
            nfp_outputs = self.nfp_head(nfp_input)
            nfp_feature = nfp_outputs.reshape(last_hidden.shape[0], -1, nfp_outputs.shape[-1])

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
