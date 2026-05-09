#!/usr/bin/env python3
"""Small NCCL preflight for multi-node jobs.

Run this with the same launcher, nodes, GPU visibility, and NCCL environment
as training. It intentionally avoids importing project training code.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import sys
import time

import torch
import torch.distributed as dist


def _env_int(name: str, default: int = 0) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {value!r}") from exc


def _cuda_device_name(local_rank: int) -> str:
    try:
        return torch.cuda.get_device_name(local_rank)
    except Exception:
        return "unknown"


def _tensor_numel(megabytes: int, dtype: torch.dtype) -> int:
    element_size = torch.tensor([], dtype=dtype).element_size()
    return max(1, megabytes * 1024 * 1024 // element_size)


def _print_rank(message: str) -> None:
    rank = _env_int("RANK", -1)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}][rank={rank}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NCCL distributed preflight")
    parser.add_argument("--backend", default="nccl", choices=["nccl", "gloo"])
    parser.add_argument("--timeout-sec", type=int, default=600)
    parser.add_argument("--all-reduce-mb", type=int, default=256)
    parser.add_argument("--broadcast-mb", type=int, default=16)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument(
        "--broadcast-src",
        default="all",
        help="all, local, or comma-separated global ranks to use as broadcast sources",
    )
    parser.add_argument(
        "--sleep-after-init-sec",
        type=float,
        default=0.0,
        help="Optional delay after init so logs from all ranks settle.",
    )
    return parser.parse_args()


def select_broadcast_sources(spec: str, rank: int, local_rank: int, world_size: int) -> list[int]:
    if spec == "all":
        return list(range(world_size))
    if spec == "local":
        return sorted({rank - local_rank + i for i in range(torch.cuda.device_count()) if 0 <= rank - local_rank + i < world_size})

    sources: list[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        src = int(item)
        if src < 0 or src >= world_size:
            raise ValueError(f"broadcast source {src} is outside world_size={world_size}")
        sources.append(src)
    if not sources:
        raise ValueError("--broadcast-src did not contain any ranks")
    return sources


def main() -> int:
    args = parse_args()

    rank = _env_int("RANK", 0)
    world_size = _env_int("WORLD_SIZE", 1)
    local_rank = _env_int("LOCAL_RANK", 0)
    node_rank = os.environ.get("NODE_RANK", os.environ.get("GROUP_RANK", "?"))
    host = socket.gethostname()

    if args.backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but --backend=nccl was requested")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    timeout = dt.timedelta(seconds=args.timeout_sec)
    dist.init_process_group(backend=args.backend, timeout=timeout)

    if args.sleep_after_init_sec > 0:
        time.sleep(args.sleep_after_init_sec)

    nccl_env_keys = [
        "MASTER_ADDR",
        "MASTER_PORT",
        "CUDA_VISIBLE_DEVICES",
        "NCCL_SOCKET_IFNAME",
        "NCCL_IB_HCA",
        "NCCL_IB_GID_INDEX",
        "NCCL_IB_DISABLE",
        "NCCL_DEBUG",
        "NCCL_DEBUG_SUBSYS",
        "TORCH_NCCL_DUMP_ON_TIMEOUT",
        "TORCH_NCCL_TRACE_BUFFER_SIZE",
    ]
    env_summary = " ".join(f"{key}={os.environ.get(key, '<unset>')}" for key in nccl_env_keys)
    _print_rank(
        "init OK "
        f"host={host} node_rank={node_rank} local_rank={local_rank} "
        f"world_size={world_size} device={device} gpu={_cuda_device_name(local_rank)} "
        f"{env_summary}"
    )

    dtype = torch.float32
    all_reduce_numel = _tensor_numel(args.all_reduce_mb, dtype)
    broadcast_numel = _tensor_numel(args.broadcast_mb, dtype)
    broadcast_sources = select_broadcast_sources(args.broadcast_src, rank, local_rank, world_size)

    dist.barrier()
    _print_rank("barrier 0 OK")

    for i in range(args.iters):
        x = torch.full((all_reduce_numel,), float(rank + i), dtype=dtype, device=device)
        start = time.monotonic()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - start
        expected = world_size * (world_size - 1) / 2 + i * world_size
        actual = float(x[0].item())
        if abs(actual - expected) > 1e-3:
            raise RuntimeError(f"all_reduce mismatch iter={i}: actual={actual} expected={expected}")
        _print_rank(f"all_reduce iter={i} OK mb={args.all_reduce_mb} elapsed={elapsed:.3f}s")

    for i in range(args.iters):
        for src in broadcast_sources:
            y = torch.full((broadcast_numel,), float(rank), dtype=dtype, device=device)
            if rank == src:
                y.fill_(float(100000 + src + i))
            start = time.monotonic()
            dist.broadcast(y, src=src)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - start
            expected = float(100000 + src + i)
            actual = float(y[0].item())
            if abs(actual - expected) > 1e-3:
                raise RuntimeError(f"broadcast mismatch iter={i} src={src}: actual={actual} expected={expected}")
            _print_rank(f"broadcast iter={i} src={src} OK mb={args.broadcast_mb} elapsed={elapsed:.3f}s")

    dist.barrier()
    _print_rank("NCCL preflight OK")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[nccl_preflight][pid={os.getpid()}] FAILED: {exc}", file=sys.stderr, flush=True)
        raise
