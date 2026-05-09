from typing import Any
from functools import partial
import json
import os
from accelerate.logging import get_logger
import numpy as np
from torch.utils.data import DataLoader
import numpy as np
import torch.distributed as dist
from pathlib import Path
from starVLA.dataloader.vlm_datasets import make_vlm_dataloader

logger = get_logger(__name__)

def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")



def build_dataloader(cfg, dataset_py="lerobot_datasets_oxe"): # TODO now here only is get dataset, we need mv dataloader to here

    if dataset_py == "lerobot_datasets":
        # from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
        from starVLA.dataloader import lerobot_datasets
        vla_dataset_cfg = cfg.datasets.vla_data

        vla_dataset = lerobot_datasets.get_vla_dataset(data_cfg=vla_dataset_cfg)

        lerobot_datasets.MODEL_ID = cfg.framework.qwenvl.base_vlm

        if "CoT_prompt" in cfg.datasets.vla_data:
            lerobot_datasets.COT_PROMPT = cfg.datasets.vla_data.get("CoT_prompt", None)
        else:
            lerobot_datasets.COT_PROMPT = None
        if "prev_event_prompt" in cfg.datasets.vla_data:
            lerobot_datasets.PREV_EVENT_PROMPT = cfg.datasets.vla_data.get("prev_event_prompt", None)
        else:
            lerobot_datasets.PREV_EVENT_PROMPT = None
        if "next_event_prompt" in cfg.datasets.vla_data:
            lerobot_datasets.NEXT_EVENT_PROMPT = cfg.datasets.vla_data.get("next_event_prompt", None)
        else:
            lerobot_datasets.NEXT_EVENT_PROMPT = None
        lerobot_datasets.FIXED_LAYOUT_CONFIG = cfg.datasets.vla_data.get("fixed_layout", {})
        vla_num_workers = int(cfg.datasets.vla_data.get("num_workers", 16))
        vla_persistent_workers = vla_num_workers > 0
        
        if cfg.datasets.vla_data.process_data_before_model:
            vla_train_dataloader = DataLoader(
                vla_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                collate_fn=partial(lerobot_datasets.collate_fn, text_first=cfg.datasets.vla_data.text_first),
                num_workers=vla_num_workers,
                pin_memory=True,
                persistent_workers=vla_persistent_workers,
                worker_init_fn=lerobot_datasets.worker_init_fn,
                shuffle=True
            )
        else:
            vla_train_dataloader = DataLoader(
                vla_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                collate_fn=lerobot_datasets.identify_collate_fn,
                num_workers=vla_num_workers,
                pin_memory=True,
                persistent_workers=vla_persistent_workers,
            )
        if dist.get_rank() == 0: 
            
            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader
    elif dataset_py == "lerobot_dataset_multiimage":
        from starVLA.dataloader import lerobot_dataset_multiimage
        from starVLA.dataloader import lerobot_datasets  # shared module-level prompt globals

        vla_dataset_cfg = cfg.datasets.vla_data

        vla_dataset = lerobot_dataset_multiimage.get_vla_dataset_multiimage(
            data_cfg=vla_dataset_cfg
        )

        # The collate_fn is shared with lerobot_datasets and reads its module-level
        # globals for processor / prompts / fixed_layout config.
        lerobot_datasets.MODEL_ID = cfg.framework.qwenvl.base_vlm
        lerobot_datasets.COT_PROMPT = cfg.datasets.vla_data.get("CoT_prompt", None)
        lerobot_datasets.PREV_EVENT_PROMPT = cfg.datasets.vla_data.get("prev_event_prompt", None)
        lerobot_datasets.NEXT_EVENT_PROMPT = cfg.datasets.vla_data.get("next_event_prompt", None)
        lerobot_datasets.HALF_EVENT_PROMPT = cfg.datasets.vla_data.get("half_event_prompt", None)
        lerobot_datasets.FIXED_LAYOUT_CONFIG = cfg.datasets.vla_data.get("fixed_layout", {})

        vla_num_workers = int(cfg.datasets.vla_data.get("num_workers", 16))
        vla_persistent_workers = vla_num_workers > 0

        if cfg.datasets.vla_data.process_data_before_model:
            vla_train_dataloader = DataLoader(
                vla_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                collate_fn=partial(
                    lerobot_dataset_multiimage.collate_fn,
                    text_first=cfg.datasets.vla_data.text_first,
                ),
                num_workers=vla_num_workers,
                pin_memory=True,
                persistent_workers=vla_persistent_workers,
                worker_init_fn=lerobot_dataset_multiimage.worker_init_fn,
                shuffle=True,
            )
        else:
            vla_train_dataloader = DataLoader(
                vla_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                collate_fn=lerobot_dataset_multiimage.identify_collate_fn,
                num_workers=vla_num_workers,
                pin_memory=True,
                persistent_workers=vla_persistent_workers,
            )
        if dist.get_rank() == 0:
            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader
    elif dataset_py == "vlm_datasets":
        vlm_data_module = make_vlm_dataloader(cfg)
        vlm_train_dataloader = vlm_data_module["train_dataloader"]

        return vlm_train_dataloader
    elif dataset_py == "vlm_datasets_qwen35":
        from starVLA.dataloader.vlm_datasets_qwen35 import make_vlm_dataloader as make_vlm_dataloader_qwen35
        vlm_data_module = make_vlm_dataloader_qwen35(cfg)
        vlm_train_dataloader = vlm_data_module["train_dataloader"]
        return vlm_train_dataloader
