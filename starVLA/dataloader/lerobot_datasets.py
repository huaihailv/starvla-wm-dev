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

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from starVLA.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
PROCESSOR = None
COT_PROMPT = None
PREV_EVENT_PROMPT = None
NEXT_EVENT_PROMPT = None
MODEL_ID = None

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
    global PROCESSOR, COT_PROMPT, PREV_EVENT_PROMPT, NEXT_EVENT_PROMPT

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

    def render_prompt(instruction, prompt_template=None):
        if prompt_template:
            return (
                prompt_template
                .replace("{instruction}", str(instruction))
                .replace("{inst}", str(instruction))
            )
        if COT_PROMPT:
            return COT_PROMPT.replace("{instruction}", str(instruction))
        return str(instruction)

    def build_inputs(images, instructions, prompt_template=None):
        messages = []
        for imgs, instruction in zip(images, instructions):
            if not isinstance(instruction, str):
                print(f"Warning: Instruction is not a string: {instruction}")
                instruction = "do the tsak"

            prompt = render_prompt(instruction, prompt_template=prompt_template)

            image_content = [{"type": "image", "image": img} for img in imgs]
            text_content = {"type": "text", "text": prompt}

            if text_first:
                content = [text_content] + image_content
            else:
                content = image_content + [text_content]
                
            messages.append([{"role": "user", "content": content}])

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

    qwen_inputs = build_inputs(batch_images, instructions)
    qwen_future_inputs = build_inputs(batch_future_images, instructions)
    prev_target_images = [
        e["rnd_prev_images"] if e.get("has_rnd_prev", False) and len(e.get("rnd_prev_images", [])) > 0 else e["image"]
        for e in examples
    ]
    next_target_images = [
        e["rnd_next_images"] if e.get("has_rnd_next", False) and len(e.get("rnd_next_images", [])) > 0 else e["image"]
        for e in examples
    ]
    qwen_prev_inputs = build_inputs(batch_images, instructions, prompt_template=PREV_EVENT_PROMPT)
    qwen_next_inputs = build_inputs(batch_images, instructions, prompt_template=NEXT_EVENT_PROMPT)
    qwen_prev_target_inputs = build_inputs(prev_target_images, instructions)
    qwen_next_target_inputs = build_inputs(next_target_images, instructions)

    return {
        "qwen_inputs": qwen_inputs,
        "qwen_future_inputs": qwen_future_inputs,
        "qwen_prev_inputs": qwen_prev_inputs,
        "qwen_next_inputs": qwen_next_inputs,
        "qwen_prev_target_inputs": qwen_prev_target_inputs,
        "qwen_next_target_inputs": qwen_next_target_inputs,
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
