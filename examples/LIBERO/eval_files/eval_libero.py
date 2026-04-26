import concurrent.futures
import dataclasses
import datetime as dt
import json
import logging
import math
import os
import pathlib
from pathlib import Path
import re
import requests
import threading
import time

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from examples.LIBERO.eval_files.model2libero_interface import ModelClient


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data
def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)

def get_existing_rollout_stats(video_out_path):
    """Scan video_out_path and return a set of (task_id, episode_idx) already evaluated."""
    video_dir = pathlib.Path(video_out_path)
    video_dir.mkdir(parents=True, exist_ok=True)
    completed = set()
    for p in video_dir.glob("*.mp4"):
        m = re.search(r'task(\d+)_episode(\d+)', p.name)
        if m:
            completed.add((int(m.group(1)), int(m.group(2))))
    return completed

@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size = [224,224]

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    num_steps_wait: int = 30  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "experiments/libero/logs"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)

    pretrained_path: str = ""

    post_process_action: bool = True

    job_name: str = "test"

    num_servers: int = 1   # Model servers on consecutive ports: port, port+1, ...
    num_workers: int = 1   # Eval threads (recommend num_servers * 2~4)


def _run_single_episode(args, task_suite, task_id, episode_idx, max_steps,
                        port_list, port_counter, shared_stats, thread_local):
    """Worker function: run one (task_id, episode_idx) and save video. Returns True on success."""
    if not hasattr(thread_local, 'client'):
        with port_counter[1]:
            port = port_list[port_counter[0] % len(port_list)]
            port_counter[0] += 1
        thread_local.client = ModelClient(
            policy_ckpt_path=args.pretrained_path,
            host=args.host,
            port=port,
            image_size=args.resize_size,
            action_norm_stats=shared_stats[0],
            action_chunk_size=shared_stats[1],
        )
    client_model = thread_local.client
    if args.num_trials_per_task == 1:
        all_data = json.load(open("/share/project/wangyihao/starVLA/examples/LIBERO/eval_files/category_id_stats.json", "r"))
        task_suite_data = all_data[args.task_suite_name]
        for g_type, g_list in task_suite_data.items():
            if task_id in g_list:
                idx = g_list.index(task_id)
                if idx % 5 !=0:
                    return False

    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

    try:
        client_model.reset(task_description=task_description)
        env.reset()
        obs = env.set_init_state(initial_states[episode_idx])

        t, step = 0, 0
        replay_images = []
        done = False

        while t < max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            replay_images.append(img)

            example_dict = {
                "image": [img, wrist_img],
                "lang": str(task_description),
            }

            response = client_model.step(example=example_dict, step=step)
            raw_action = response["raw_action"]

            world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
            rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
            open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
            gripper = _binarize_gripper_open(open_gripper)

            if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                raise ValueError(
                    f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
                    f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                )

            delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)
            obs, reward, done, info = env.step(delta_action.tolist())
            if done:
                break
            t += 1
            step += 1

        suffix = "success" if done else "failure"
        imageio.mimwrite(
            pathlib.Path(args.video_out_path)
            / f"rollout_{args.task_suite_name}_task{task_id}_episode{episode_idx}_{suffix}.mp4",
            [np.asarray(x) for x in replay_images],
            fps=10,
        )
        logging.info(f"task{task_id}_episode{episode_idx}: {suffix}")
        return done
    finally:
        env.close()


def eval_libero(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220
    elif args.task_suite_name == "libero_object":
        max_steps = 280
    elif args.task_suite_name == "libero_goal":
        max_steps = 300
    elif args.task_suite_name == "libero_10":
        max_steps = 520
    elif args.task_suite_name == "libero_90":
        max_steps = 400
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    # Determine which (task_id, episode_idx) pairs are already done
    completed = get_existing_rollout_stats(args.video_out_path)
    work_items = [
        (task_id, episode_idx)
        for task_id in range(num_tasks_in_suite)
        for episode_idx in range(args.num_trials_per_task)
        if (task_id, episode_idx) not in completed
    ]
    total_expected = num_tasks_in_suite * args.num_trials_per_task
    logging.info(f"Skipping {len(completed)} completed episodes, {len(work_items)}/{total_expected} remaining")

    if not work_items:
        logging.info("All episodes already evaluated, nothing to do.")
    else:
        port_list = list(range(args.port, args.port + args.num_servers))
        logging.info(f"Using {args.num_servers} server(s) on ports {port_list}, {args.num_workers} worker threads")

        # Pre-load checkpoint data ONCE (avoid repeated disk I/O in workers)
        action_norm_stats = ModelClient.get_action_stats(None, policy_ckpt_path=args.pretrained_path)
        action_chunk_size = ModelClient.get_action_chunk_size(policy_ckpt_path=args.pretrained_path)
        shared_stats = (action_norm_stats, action_chunk_size)
        logging.info(f"Pre-loaded action stats (chunk_size={action_chunk_size})")

        port_counter = [0, threading.Lock()]  # [counter, lock]
        thread_local = threading.local()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {
                executor.submit(
                    _run_single_episode, args, task_suite,
                    tid, eid, max_steps, port_list, port_counter, shared_stats, thread_local,
                ): (tid, eid)
                for tid, eid in work_items
            }

            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
                tid, eid = futures[future]
                try:
                    future.result()
                except Exception:
                    logging.exception(f"Error in task{tid}_episode{eid}")

    # Final stats from saved videos
    final_completed = get_existing_rollout_stats(args.video_out_path)
    total_episodes = len(final_completed)
    total_successes = sum(
        1 for p in pathlib.Path(args.video_out_path).glob("*_success.mp4")
    )
    if total_episodes > 0:
        logging.info(f"Total episodes: {total_episodes}")
        logging.info(f"Total successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
    else:
        logging.info("No episodes evaluated.")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def start_debugpy_once():
    import debugpy
    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10092 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True

if __name__ == "__main__":
    if os.getenv("DEBUG", False):
        start_debugpy_once()
    tyro.cli(eval_libero)