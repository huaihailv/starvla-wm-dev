# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].

from pathlib import Path
from typing import Sequence
from omegaconf import OmegaConf
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import os
import torch

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from starVLA.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
PROCESSOR = None
COT_PROMPT = None
PREV_EVENT_PROMPT = None
NEXT_EVENT_PROMPT = None
HALF_EVENT_PROMPT = None
FIXED_LAYOUT_CONFIG = None
MODEL_ID = None

VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
IMAGE_TOKEN_ID = 248056

def _get_fixed_layout_cfg():
    cfg = dict(FIXED_LAYOUT_CONFIG or {})
    cfg.setdefault("enabled", True)
    cfg.setdefault("num_query_tokens", 32)
    cfg.setdefault("learnable_query_tokens", True)
    return cfg

def worker_init_fn(worker_id):
    """
    每个 worker 进程只初始化一次 processor
    """
    global PROCESSOR, COT_PROMPT, MODEL_ID

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if PROCESSOR is None:
        PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        PROCESSOR.tokenizer.padding_side = "left"

def identify_collate_fn(examples):
    return examples

def collate_fn(examples, text_first: bool = False):
    global PROCESSOR, COT_PROMPT, PREV_EVENT_PROMPT, NEXT_EVENT_PROMPT, HALF_EVENT_PROMPT, FIXED_LAYOUT_CONFIG

    batch_images = [e["image"] for e in examples]
    batch_future_images = [e["all_future_images"] for e in examples]
    instructions = [e["lang"] for e in examples]
    actions = [e["action"] for e in examples]
    state = [e["state"] for e in examples] if "state" in examples[0] else None
    rnd_prev_images = [e.get("rnd_prev_images", []) for e in examples]
    rnd_next_images = [e.get("rnd_next_images", []) for e in examples]
    rnd_prev_lang = [e.get("rnd_prev_lang", "") for e in examples]
    rnd_next_lang = [e.get("rnd_next_lang", "") for e in examples]
    has_rnd_prev = [e.get("has_rnd_prev", False) for e in examples]
    has_rnd_next = [e.get("has_rnd_next", False) for e in examples]
    long_event_supervisions = [e.get("long_event_supervisions", []) for e in examples]
    half_event_images = [e.get("half_event_images", []) for e in examples]
    half_event_direction = [e.get("half_event_direction", "") for e in examples]
    has_half_event = [e.get("has_half_event", False) for e in examples]

    def get_fixed_layout_cfg():
        cfg = _get_fixed_layout_cfg()
        cfg.setdefault("image_block_max_tokens", None)
        cfg.setdefault("instruction_max_tokens", 192)
        return cfg

    def render_prompt(instruction, prompt_template=None, extra_replacements=None):
        if prompt_template:
            out = (
                prompt_template
                .replace("{instruction}", str(instruction))
                .replace("{inst}", str(instruction))
            )
            if extra_replacements:
                for key, value in extra_replacements.items():
                    out = out.replace("{" + key + "}", str(value))
            return out
        if COT_PROMPT:
            return COT_PROMPT.replace("{instruction}", str(instruction))
        return str(instruction)

    def build_messages(images, instructions, prompt_template=None, extra_replacements_per_sample=None):
        messages = []
        replacements_iter = (
            extra_replacements_per_sample
            if extra_replacements_per_sample is not None
            else [None] * len(images)
        )
        for imgs, instruction, extra in zip(images, instructions, replacements_iter):
            if not isinstance(instruction, str):
                print(f"Warning: Instruction is not a string: {instruction}")
                instruction = "do the tsak"

            prompt = render_prompt(instruction, prompt_template=prompt_template, extra_replacements=extra)

            image_content = [{"type": "image", "image": img} for img in imgs]
            text_content = {"type": "text", "text": prompt}

            if text_first:
                content = [text_content] + image_content
            else:
                content = image_content + [text_content]

            messages.append([{"role": "user", "content": content}])
        return messages

    def build_inputs(images, instructions, prompt_template=None, extra_replacements_per_sample=None):
        messages = build_messages(
            images,
            instructions,
            prompt_template=prompt_template,
            extra_replacements_per_sample=extra_replacements_per_sample,
        )
        texts = [
            PROCESSOR.apply_chat_template(m, tokenize=False, add_generation_prompt=True,enable_thinking=False)
            for m in messages
        ]

        image_inputs, video_inputs = process_vision_info(messages)

        batch_input = PROCESSOR(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        return batch_input

    def build_single_inputs(imgs, instruction, prompt_template=None, extra_replacements=None):
        messages = build_messages(
            [imgs],
            [instruction],
            prompt_template=prompt_template,
            extra_replacements_per_sample=[extra_replacements] if extra_replacements is not None else None,
        )
        text = PROCESSOR.apply_chat_template(
            messages[0],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        return PROCESSOR(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=False,
            return_tensors="pt",
        )

    def extract_fixed_layout_parts(single_inputs):
        ids = single_inputs["input_ids"][0]
        attention_mask = single_inputs["attention_mask"][0]
        mm_token_type_ids = single_inputs.get("mm_token_type_ids", torch.zeros_like(ids))[0]

        valid = attention_mask.to(torch.bool)
        ids = ids[valid]
        mm_token_type_ids = mm_token_type_ids[valid]

        vision_starts = torch.nonzero(ids == VISION_START_TOKEN_ID, as_tuple=False).flatten()
        vision_ends = torch.nonzero(ids == VISION_END_TOKEN_ID, as_tuple=False).flatten()
        if vision_starts.numel() == 0 or vision_ends.numel() == 0:
            raise ValueError("Fixed layout requires at least one image block in each VLA sample.")

        image_start = int(vision_starts[0].item())
        image_end = int(vision_ends[-1].item())
        image_ids = ids[image_start:image_end + 1]
        image_mm = mm_token_type_ids[image_start:image_end + 1]
        instruction_ids = ids[image_end + 1:]
        instruction_mm = mm_token_type_ids[image_end + 1:]
        return image_ids, image_mm, instruction_ids, instruction_mm

    def build_fixed_layout_inputs(images, instructions, prompt_template=None, extra_replacements_per_sample=None):
        cfg = get_fixed_layout_cfg()
        if not cfg.get("enabled", True):
            raise ValueError("QwenGR00TDynamic35 requires datasets.vla_data.fixed_layout.enabled=true.")

        num_query_tokens = int(cfg["num_query_tokens"])
        instruction_max_tokens = int(cfg["instruction_max_tokens"])
        pad_token_id = PROCESSOR.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = PROCESSOR.tokenizer.eos_token_id

        # Query patch slots are represented by pad ids in input_ids. The framework
        # replaces only these patch-slot embeddings with learnable query embeddings.
        # Vision start/end wrapper tokens are kept in the sequence and retain their
        # original token embeddings.
        query_token_ids = [pad_token_id] * num_query_tokens

        def build_query_wrapped_like_image(image_ids, image_mm):
            starts = torch.nonzero(image_ids == VISION_START_TOKEN_ID, as_tuple=False).flatten()
            ends = torch.nonzero(image_ids == VISION_END_TOKEN_ID, as_tuple=False).flatten()
            if starts.numel() != ends.numel() or starts.numel() == 0:
                raise ValueError("Cannot mirror query wrappers because image start/end tokens are malformed.")

            first_start = int(starts[0].item())
            first_end = int(ends[0].item())
            per_image_query_tokens = first_end - first_start - 1
            if per_image_query_tokens <= 0:
                raise ValueError("Cannot infer per-image query token count from image wrapper.")
            if num_query_tokens % per_image_query_tokens != 0:
                raise ValueError(
                    f"num_query_tokens={num_query_tokens} must be divisible by per_image_query_tokens={per_image_query_tokens}."
                )
            query_image_count = num_query_tokens // per_image_query_tokens

            start_token = image_ids[first_start:first_start + 1]
            start_mm = image_mm[first_start:first_start + 1]
            end_token = image_ids[first_end:first_end + 1]
            end_mm = image_mm[first_end:first_end + 1]
            wrapped_ids, wrapped_mm, patch_mask = [], [], []
            for image_idx in range(query_image_count):
                patch_ids = torch.tensor(
                    query_token_ids[image_idx * per_image_query_tokens:(image_idx + 1) * per_image_query_tokens],
                    dtype=torch.long,
                )
                patch_mm = torch.zeros((per_image_query_tokens,), dtype=torch.long)
                wrapped_ids.extend([start_token, patch_ids, end_token])
                wrapped_mm.extend([start_mm, patch_mm, end_mm])
                patch_mask.extend([
                    torch.zeros((1,), dtype=torch.bool),
                    torch.ones((per_image_query_tokens,), dtype=torch.bool),
                    torch.zeros((1,), dtype=torch.bool),
                ])
            return torch.cat(wrapped_ids), torch.cat(wrapped_mm), torch.cat(patch_mask)

        per_sample = []
        replacements_iter = (
            extra_replacements_per_sample
            if extra_replacements_per_sample is not None
            else [None] * len(images)
        )
        for imgs, instruction, extra in zip(images, instructions, replacements_iter):
            single_inputs = build_single_inputs(
                imgs, instruction, prompt_template=prompt_template, extra_replacements=extra
            )
            image_ids, image_mm, instruction_ids, instruction_mm = extract_fixed_layout_parts(single_inputs)
            per_sample.append((single_inputs, image_ids, image_mm, instruction_ids, instruction_mm))

        input_ids, mm_token_type_ids = [], []
        image_lengths, query_block_lengths, instruction_lengths = [], [], []
        all_pixel_values, all_image_grid_thw = [], []
        for single_inputs, image_ids, image_mm, instruction_ids, instruction_mm in per_sample:
            if instruction_ids.numel() > instruction_max_tokens:
                instruction_ids = instruction_ids[-instruction_max_tokens:]
                instruction_mm = instruction_mm[-instruction_max_tokens:]

            short_query_ids, short_query_mm, short_query_patch_mask = build_query_wrapped_like_image(image_ids, image_mm)
            long_query_ids, long_query_mm, long_query_patch_mask = build_query_wrapped_like_image(image_ids, image_mm)

            sample_input_ids = torch.cat([
                image_ids,
                short_query_ids,
                instruction_ids,
                long_query_ids,
            ])
            sample_mm = torch.cat([
                image_mm,
                short_query_mm,
                instruction_mm,
                long_query_mm,
            ])

            input_ids.append(sample_input_ids)
            mm_token_type_ids.append(sample_mm)
            image_lengths.append(int(image_ids.numel()))
            query_block_lengths.append(int(short_query_ids.numel()))
            instruction_lengths.append(int(instruction_ids.numel()))

            if "pixel_values" in single_inputs:
                all_pixel_values.append(single_inputs["pixel_values"])
            if "image_grid_thw" in single_inputs:
                all_image_grid_thw.append(single_inputs["image_grid_thw"])

        batch_seq_len = max(int(ids.numel()) for ids in input_ids)
        padded_input_ids, attention_masks, padded_mm_token_type_ids = [], [], []
        image_ends = []
        short_query_starts, short_query_ends = [], []
        instruction_starts, instruction_ends = [], []
        long_query_starts, long_query_ends = [], []
        for ids, mm, image_len, query_block_len, instruction_len in zip(
            input_ids, mm_token_type_ids, image_lengths, query_block_lengths, instruction_lengths
        ):
            left_pad_len = batch_seq_len - ids.numel()
            left_pad_ids = torch.full((left_pad_len,), pad_token_id, dtype=torch.long)
            left_pad_mm = torch.zeros((left_pad_len,), dtype=torch.long)
            padded_input_ids.append(torch.cat([left_pad_ids, ids]))
            padded_mm_token_type_ids.append(torch.cat([left_pad_mm, mm]))
            attention_masks.append(torch.cat([
                torch.zeros((left_pad_len,), dtype=torch.long),
                torch.ones_like(ids, dtype=torch.long),
            ]))

            image_end = left_pad_len + image_len - 1
            short_query_start = left_pad_len + image_len
            short_query_end = short_query_start + query_block_len - 1
            instruction_start = short_query_end + 1
            instruction_end = instruction_start + instruction_len - 1
            long_query_start = batch_seq_len - query_block_len
            long_query_end = batch_seq_len - 1

            image_ends.append(image_end)
            short_query_starts.append(short_query_start)
            short_query_ends.append(short_query_end)
            instruction_starts.append(instruction_start)
            instruction_ends.append(instruction_end)
            long_query_starts.append(long_query_start)
            long_query_ends.append(long_query_end)

        query_block_max_tokens = max(query_block_lengths)
        fixed_positions = {
            "image_end": torch.tensor(image_ends, dtype=torch.long),
            "query_start": torch.tensor(short_query_starts, dtype=torch.long),
            "query_end": torch.tensor(short_query_ends, dtype=torch.long),
            "short_query_start": torch.tensor(short_query_starts, dtype=torch.long),
            "short_query_end": torch.tensor(short_query_ends, dtype=torch.long),
            "instruction_start": torch.tensor(instruction_starts, dtype=torch.long),
            "instruction_end": torch.tensor(instruction_ends, dtype=torch.long),
            "long_query_start": torch.tensor(long_query_starts, dtype=torch.long),
            "long_query_end": torch.tensor(long_query_ends, dtype=torch.long),
            "query_patch_tokens": num_query_tokens,
            "query_block_tokens": query_block_max_tokens,
        }

        batch_input = {
            "input_ids": torch.stack(padded_input_ids, dim=0),
            "attention_mask": torch.stack(attention_masks, dim=0),
            "mm_token_type_ids": torch.stack(padded_mm_token_type_ids, dim=0),
        }
        if all_pixel_values:
            batch_input["pixel_values"] = torch.cat(all_pixel_values, dim=0)
        if all_image_grid_thw:
            batch_input["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0)
        return batch_input, fixed_positions

    qwen_inputs, qwen_fixed_positions = build_fixed_layout_inputs(batch_images, instructions)
    qwen_future_inputs = build_inputs(batch_future_images, instructions)

    qwen_prev_inputs = qwen_prev_fixed_positions = None
    qwen_next_inputs = qwen_next_fixed_positions = None
    qwen_prev_target_inputs = qwen_next_target_inputs = None
    qwen_long_event_groups = []

    has_joint_event_fields = any(len(groups) > 0 for groups in long_event_supervisions)
    if has_joint_event_fields:
        event_modes = []
        for groups in long_event_supervisions:
            for group in groups:
                mode = group.get("mode", "event")
                if mode not in event_modes:
                    event_modes.append(mode)

        for mode in event_modes:
            per_sample_groups = []
            for groups in long_event_supervisions:
                matched = next((g for g in groups if g.get("mode", "event") == mode), None)
                per_sample_groups.append(matched)

            prev_target_images = [
                group["prev_images"] if group and group.get("has_prev", False) else examples[i]["image"]
                for i, group in enumerate(per_sample_groups)
            ]
            next_target_images = [
                group["next_images"] if group and group.get("has_next", False) else examples[i]["image"]
                for i, group in enumerate(per_sample_groups)
            ]
            prev_event_langs = [
                group.get("prev_lang", "") if group and group.get("has_prev", False) else instructions[i]
                for i, group in enumerate(per_sample_groups)
            ]
            next_event_langs = [
                group.get("next_lang", "") if group and group.get("has_next", False) else instructions[i]
                for i, group in enumerate(per_sample_groups)
            ]
            has_prev = [bool(group and group.get("has_prev", False)) for group in per_sample_groups]
            has_next = [bool(group and group.get("has_next", False)) for group in per_sample_groups]
            event_type = mode.replace("_", " ")
            qwen_group_prev_inputs, qwen_group_prev_positions = build_fixed_layout_inputs(
                batch_images,
                instructions,
                prompt_template=PREV_EVENT_PROMPT,
                extra_replacements_per_sample=[
                    {"prev_instruction": s, "event_type": event_type, "event_mode": mode}
                    for s in prev_event_langs
                ],
            )
            qwen_group_next_inputs, qwen_group_next_positions = build_fixed_layout_inputs(
                batch_images,
                instructions,
                prompt_template=NEXT_EVENT_PROMPT,
                extra_replacements_per_sample=[
                    {"next_instruction": s, "event_type": event_type, "event_mode": mode}
                    for s in next_event_langs
                ],
            )
            qwen_long_event_groups.append({
                "mode": mode,
                "qwen_prev_inputs": qwen_group_prev_inputs,
                "qwen_prev_fixed_positions": qwen_group_prev_positions,
                "qwen_next_inputs": qwen_group_next_inputs,
                "qwen_next_fixed_positions": qwen_group_next_positions,
                "qwen_prev_target_inputs": build_inputs(prev_target_images, instructions),
                "qwen_next_target_inputs": build_inputs(next_target_images, instructions),
                "has_rnd_prev": has_prev,
                "has_rnd_next": has_next,
            })
    else:
        prev_target_images = [
            e["rnd_prev_images"] if e.get("has_rnd_prev", False) and len(e.get("rnd_prev_images", [])) > 0 else e["image"]
            for e in examples
        ]
        next_target_images = [
            e["rnd_next_images"] if e.get("has_rnd_next", False) and len(e.get("rnd_next_images", [])) > 0 else e["image"]
            for e in examples
        ]
        prev_event_langs = [
            rnd_prev_lang[i] if has_rnd_prev[i] and rnd_prev_lang[i] else instructions[i]
            for i in range(len(examples))
        ]
        next_event_langs = [
            rnd_next_lang[i] if has_rnd_next[i] and rnd_next_lang[i] else instructions[i]
            for i in range(len(examples))
        ]
        qwen_prev_inputs, qwen_prev_fixed_positions = build_fixed_layout_inputs(
            batch_images,
            instructions,
            prompt_template=PREV_EVENT_PROMPT,
            extra_replacements_per_sample=[{"prev_instruction": s, "event_type": "event", "event_mode": "event"} for s in prev_event_langs],
        )
        qwen_next_inputs, qwen_next_fixed_positions = build_fixed_layout_inputs(
            batch_images,
            instructions,
            prompt_template=NEXT_EVENT_PROMPT,
            extra_replacements_per_sample=[{"next_instruction": s, "event_type": "event", "event_mode": "event"} for s in next_event_langs],
        )
        qwen_prev_target_inputs = build_inputs(prev_target_images, instructions)
        qwen_next_target_inputs = build_inputs(next_target_images, instructions)

    qwen_half_event_inputs = qwen_half_event_fixed_positions = qwen_half_event_target_inputs = None
    if any(has_half_event):
        half_prompt = HALF_EVENT_PROMPT or (
            "The current task is: {instruction}. Given the current observation, "
            "predict what the observation should look like in the {half_direction} half of this episode."
        )
        half_target_images = [
            half_event_images[i] if has_half_event[i] and len(half_event_images[i]) > 0 else examples[i]["image"]
            for i in range(len(examples))
        ]
        qwen_half_event_inputs, qwen_half_event_fixed_positions = build_fixed_layout_inputs(
            batch_images,
            instructions,
            prompt_template=half_prompt,
            extra_replacements_per_sample=[
                {"half_direction": half_event_direction[i] or "opposite"}
                for i in range(len(examples))
            ],
        )
        qwen_half_event_target_inputs = build_inputs(half_target_images, instructions)

    return {
        "qwen_inputs": qwen_inputs,
        "qwen_fixed_positions": qwen_fixed_positions,
        "qwen_future_inputs": qwen_future_inputs,
        "qwen_prev_inputs": qwen_prev_inputs,
        "qwen_prev_fixed_positions": qwen_prev_fixed_positions,
        "qwen_next_inputs": qwen_next_inputs,
        "qwen_next_fixed_positions": qwen_next_fixed_positions,
        "qwen_prev_target_inputs": qwen_prev_target_inputs,
        "qwen_next_target_inputs": qwen_next_target_inputs,
        "qwen_long_event_groups": qwen_long_event_groups,
        "qwen_half_event_inputs": qwen_half_event_inputs,
        "qwen_half_event_fixed_positions": qwen_half_event_fixed_positions,
        "qwen_half_event_target_inputs": qwen_half_event_target_inputs,
        "has_half_event": has_half_event,
        "actions": actions,
        "state": state,
        "instructions": instructions,
        "rnd_prev_images": rnd_prev_images,
        "rnd_next_images": rnd_next_images,
        "rnd_prev_lang": rnd_prev_lang,
        "rnd_next_lang": rnd_next_lang,
        "has_rnd_prev": has_rnd_prev,
        "has_rnd_next": has_rnd_next,
    }

def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    
    video_backend = data_cfg.get("video_backend", "decord") if data_cfg else "decord"
    
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        dataset_mixture.append((make_LeRobotSingleDataset(Path(data_root_dir), d_name, robot_type, delete_pause_frame=delete_pause_frame, data_cfg=data_cfg), d_weight))

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )



if __name__ == "__main__":

    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./starVLA/config/training/starvla_cotrain_behavior.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()
    args.config_yaml = "./examples/MultiRobot/train_files/starvla_cotrain_multiRobot.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    # cfg.datasets.vla_data.data_mix = "robotwin"
    vla_dataset_cfg = cfg.datasets.vla_data
    # cfg.datasets.vla_data.include_state = True
    vla_dataset_cfg.task_id = 1
    for task_id in ["all"]:
        vla_dataset_cfg.task_id = task_id
        print(f"Testing Task ID: {task_id}")
        dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)
        # dataset
    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1, # For Debug
        collate_fn=collate_fn,
    )

    cfg.output_dir = "./results/debug"
    output_dir = Path(cfg.output_dir)
    dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")

    from tqdm import tqdm
    count = 0
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        # print(batch)
        # print(1)
        if count > 100:
            break
        count += 1
        pass
