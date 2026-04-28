# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Shijie LIAN/ Huazhong University of Science & Technology] in [2026].
# Design and Merged by [Jinhui YE / HKUST University] in [2026].

import torch
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, Optional, List

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import AutoProcessor, BatchFeature

from qwen_vl_utils import process_vision_info
from accelerate.logging import get_logger

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError as import_error:
    raise ImportError(
        "Qwen3.5 model class is unavailable. Please install transformers >= 5.2.0 or check your transformers version."
    ) from import_error

logger = get_logger(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 248056
VIDEO_TOKEN_INDEX = 248057
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_ACTION_TOKEN_MIN = 248077 # how can we know this range? check how you add fast tokens into VLM
_ACTION_TOKEN_MAX = 248077 + 2047 # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md

def _query_token_strings(num_query_tokens: int) -> List[str]:
    return [f"<|vla_query_{idx}|>" for idx in range(num_query_tokens)]


import torch.nn as nn


class _QWen3_5_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3.5-VL (Qwen3_5ForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3.5-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3.5-VL-4B-Instruct

        """
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3.5-VL-4B-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        fixed_layout_cfg = config.datasets.vla_data.get("fixed_layout", {})
        if fixed_layout_cfg.get("enabled", False) and fixed_layout_cfg.get("learnable_query_tokens", True):
            query_tokens = _query_token_strings(int(fixed_layout_cfg.get("num_query_tokens", 32)))
            processor.tokenizer.add_special_tokens({"additional_special_tokens": query_tokens})
            model.resize_token_embeddings(len(processor.tokenizer))

        self.model = model
        self.processor = processor
        self.config = config

        # alin qwen3.5 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # only for fast base model
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

    def prepare_multimodal_position_ids(
        self,
        input_ids: torch.LongTensor,
        attention_mask_2d: torch.Tensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.LongTensor] = None, 
    ) -> torch.LongTensor:
        position_ids, rope_deltas = self.model.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids, 
            attention_mask=attention_mask_2d,
        )
        self.model.model.rope_deltas = rope_deltas
        return position_ids

    @staticmethod
    def build_bidirectional_4d_attention_mask(
        attention_mask_2d: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Build additive 4D mask [B, 1, L, L] for full attention over non-padding tokens.
        """
        if attention_mask_2d.dim() != 2:
            raise ValueError(f"attention_mask_2d must be [B, L], got shape {attention_mask_2d.shape}")
        valid = attention_mask_2d > 0
        can_attend = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, L, L]
        b, l, _ = can_attend.shape
        out = torch.zeros((b, l, l), dtype=dtype, device=attention_mask_2d.device)
        out = out.masked_fill(~can_attend, torch.finfo(dtype).min)
        return out.unsqueeze(1)

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen3.5-VL backbone.
        """

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(self, images, instructions, solutions=None, text_first=False, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follow Oficial Qwen3.5-VL Instruct format: https://huggingface.co/Qwen/Qwen3.5-VL-4B-Instruct
        """

        # Create messages: one message per sample
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions):
            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            image_content = [{"type": "image", "image": img} for img in imgs]
            text_content = {"type": "text", "text": prompt}

            content = [text_content] + image_content if text_first else image_content + [text_content]
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # Preparation for inference

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            max_length=4096,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt"
        )

        # if solutions, mask out the solution tokens in labels
        if solutions is not None: #  here only for fast_tokenizer now. 
            action_token_min = _ACTION_TOKEN_MIN # how can we know this range? --> we has other way for this, but is slower see qwenhelix branch
            action_token_max = _ACTION_TOKEN_MAX # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
            labels = batch_inputs['input_ids'].clone()
            # For each sequence in the batch, find the first occurrence of an action token.
            for i in range(labels.size(0)):
                seq = labels[i]
                # Create a mask for tokens within the action token range.
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # Mask out all tokens before the first action token.
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # If no action token is found, mask the entire sequence.
                    seq[:] = IGNORE_INDEX
                    logger.warning(
                        "No action token found in sequence; please check action-tokenized tokenizer in "
                        "starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md"
                    )
            
            labels[labels == self.processor.tokenizer.pad_token_id] = -100 ## mask out pad tokens as well
            batch_inputs['labels'] = labels

        return batch_inputs.to(self.model.device)

    def build_image_embeddings(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        video_grid_thw: Optional[torch.FloatTensor] = None,
        **kwargs,
    ):
        """
        Build image embeddings from raw image tensors (Projected to LLM dimension).
        """
        embeds = []
        
        hf_model = self.model.model  
        
        if hasattr(hf_model, "visual"):
            if pixel_values is not None:
                img_out = hf_model.visual(hidden_states=pixel_values, grid_thw=image_grid_thw)
                # pooler_output = merger后的输出 (2560维, 已spatial merge)
                # last_hidden_state = merger前的输出 (1024维, 未merge)
                img_tensor = img_out.pooler_output if hasattr(img_out, "pooler_output") else (img_out.last_hidden_state if hasattr(img_out, "last_hidden_state") else (img_out[0] if isinstance(img_out, tuple) else img_out))
                embeds.append(img_tensor)
            
            if pixel_values_videos is not None:
                vid_out = hf_model.visual(hidden_states=pixel_values_videos, grid_thw=video_grid_thw)
                vid_tensor = vid_out.pooler_output if hasattr(vid_out, "pooler_output") else (vid_out.last_hidden_state if hasattr(vid_out, "last_hidden_state") else (vid_out[0] if isinstance(vid_out, tuple) else vid_out))
                embeds.append(vid_tensor)
                
            if len(embeds) > 0:
                return torch.cat(embeds, dim=0)
            else:
                return None
                
        else:
            raw_embeds = hf_model.get_image_features(pixel_values, image_grid_thw)
            if hasattr(raw_embeds, "last_hidden_state"):
                raw_embeds = raw_embeds.last_hidden_state
            elif isinstance(raw_embeds, tuple):
                raw_embeds = raw_embeds[0]
                
            projector = getattr(hf_model, "multi_modal_projector", getattr(hf_model, "vision_language_adapter", None))
            if projector is not None:
                try:
                    raw_embeds = projector(raw_embeds)
                except TypeError:
                    raw_embeds = projector(raw_embeds, grid_thw=image_grid_thw)
                    
            if isinstance(raw_embeds, list):
                raw_embeds = torch.cat(raw_embeds, dim=0)
                
            return raw_embeds


if __name__ == "__main__":
    from omegaconf import OmegaConf
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="/share/project/wangyihao/starVLA/examples/CoTrainVLM/train_files/starvla_cotrain_libero.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()
    cfg = OmegaConf.load(args.config_yaml)
    cfg.framework.qwenvl.base_vlm = "/share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B"
    qwen_vl = _QWen3_5_VL_Interface(cfg)
    pass
