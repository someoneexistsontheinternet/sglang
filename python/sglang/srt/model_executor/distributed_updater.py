import torch
import os
import socket
from typing import Optional, Any
from datetime import timedelta
import torch.distributed as dist


def init_process_group(
    backend=None,
    init_method: Optional[str] = None,
    timeout: Optional[timedelta] = None,
    world_size: int = -1,
    rank: int = -1,
    store: Optional = None,
    group_name: str = None,
    pg_options: Optional[Any] = None,
):
    from torch.distributed.distributed_c10d import (
        _new_process_group_helper,
        _world,
        Backend,
        default_pg_timeout,
        PrefixStore,
        rendezvous,
    )

    assert (store is None) or (
        init_method is None
    ), "Cannot specify both init_method and store."

    if store is not None:
        assert world_size > 0, "world_size must be positive if using store"
        assert rank >= 0, "rank must be non-negative if using store"
    elif init_method is None:
        init_method = "env://"

    if backend:
        backend = Backend(backend)
    else:
        backend = Backend("undefined")

    if timeout is None:
        timeout = default_pg_timeout

    # backward compatible API
    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)

        # Use a PrefixStore to avoid accidental overrides of keys used by
        # different systems (e.g. RPC) in case the store is multi-tenant.
        store = PrefixStore(group_name, store)

    # NOTE: The pg_options parameter was renamed into backend_options in PyTorch 2.6.0
    # https://github.com/pytorch/pytorch/commit/a0c7029a75628cd5fa8df83c0de0ea98ee7fd844
    # We need to determine the appropriate parameter name based on PyTorch version
    pg_options_param_name = (
        "backend_options" if str(torch.__version__) >= "2.6" else "pg_options"
    )
    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        backend,
        store,
        group_name=group_name,
        **{pg_options_param_name: pg_options},
        timeout=timeout,
    )

    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}

    return pg


def get_sglang_urls(tp_size):
    sglang_slurm_num_nodes = int(os.environ.get("NUM_INFERENCE_NODES", -1))
    if sglang_slurm_num_nodes > 0:
        # parse SLURM_JOB_NODELIST
        nodelist = (
            os.popen(f'scontrol show hostnames {os.environ["SLURM_JOB_NODELIST"]}')
            .read()
            .split("\n")
        )
        urls = []
        master_server = nodelist[0] + ":26756"
        nodelist = [node for node in nodelist if node != ""][
            -sglang_slurm_num_nodes :
        ]
        return master_server, nodelist
    elif sglang_slurm_num_nodes == 0:
        # parse SLURM_JOB_NODELIST
        nodelist = (
            os.popen(f'scontrol show hostnames {os.environ["SLURM_JOB_NODELIST"]}')
            .read()
            .split("\n")
        )
        urls = []
        master_server = "localhost" + ":26756"
        nodelist = ["localhost"]
        return master_server, nodelist
    else:
        return None, None
    

def get_hostnames():
    my_ip = socket.gethostbyname(socket.gethostname())
    my_hostname = socket.gethostname()
    with open('/etc/hosts', 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.split()
                if len(parts) >= 2 and ((parts[0] == my_ip) or (my_hostname in parts)):
                    ip = parts[0]
                    if ip.startswith("127."):
                        continue
                    hostnames = parts[1:]  # ['hgx-1', 'dell-h100-nj4-1']
                    print(f"IP: {ip}")
                    print(f"Hostnames: {hostnames}")
                    return parts
    return None


def weight_updater_process(state_dict, q_heads, kv_heads, tp_rank, tp_size, gpu_id):
    NUM_SGLANG_NODES = int(os.environ.get("NUM_INFERENCE_NODES", -1))
    CUDA_VISIBLE_DEVICES = str(os.environ.get("CUDA_VISIBLE_DEVICES", -1)).split(",")
    # if NUM_SGLANG_NODES == -1:
    #     print(f"NUM_SGLANG_NODES is not set, exiting weight updater process", flush=True)
    #     return
    world_size = ((NUM_SGLANG_NODES * 8)// tp_size) + 1 if NUM_SGLANG_NODES != 0 else 5
    hostnames = get_hostnames()
    # process for together cluster...
    for key, val in state_dict.items():
        print(f"{key}: {val.shape}", flush=True)
    master_addr, urls = get_sglang_urls(tp_size)
    torch.cuda.set_device(tp_rank)
    print(f"Beginning weight updater process on TP rank {tp_rank} of {tp_size} with q heads: {q_heads} and "
          f"kv heads: {kv_heads} and gpu_id {gpu_id} with CUDA_VISIBLE_DEVICES={CUDA_VISIBLE_DEVICES}"
          f" with hostname: {hostnames[1]}, master {master_addr}, and world size: {world_size}", flush=True)
    if master_addr is None:
        print(f"Master address is None, exiting weight updater process", flush=True)
        return
    rank = -1
    # Probably always 4 in single node? But just in case someone needs tp for whatever reason
    ranks_per_node = 8 // tp_size if NUM_SGLANG_NODES != 0 else 4 // tp_size
    if NUM_SGLANG_NODES == 0:
        rank = int(CUDA_VISIBLE_DEVICES[gpu_id]) + 1 - 4  # Skip the first 4 ranks for single node
    else:
        for i, url in enumerate(urls):
            print(f"Worker {i} url: {url}", flush=True)
            if url in hostnames:
                rank = (ranks_per_node * i + int(CUDA_VISIBLE_DEVICES[gpu_id])) + 1
    if rank == -1:
        print(f"Rank is -1, exiting weight updater process", flush=True)
        return
    print(f"Creating process group with rank {rank} of {world_size}", flush=True)
    sglang_group = dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{master_addr}",
        world_size=world_size,
        rank=rank,
        group_name="weight_update_group",
    )
    print("Initialized process group", flush=True)
    torch.cuda.synchronize()
    gloo_group = dist.new_group(backend="gloo")
    print("Created Gloo group", flush=True)

    with torch.no_grad():
        while True:
            object_list = [None]
            torch.distributed.broadcast_object_list(object_list, 0, group=gloo_group)
            name = object_list[0]["name"]
            if name.lower() == "none":
                continue
            shape = object_list[0]["shape"]
            dtype = object_list[0]["dtype"]
            target_dtype = (
                dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
            )
            print(f"Received object list: {object_list}, Orig: {state_dict[name].shape}, {state_dict[name].dtype}", flush=True)
            weights = torch.empty(shape, dtype=target_dtype, device=state_dict[name].device)
            torch.distributed.broadcast(weights, src=0, group=sglang_group)
            print(f"Broadcasted weight {name}", flush=True)
            weights = weights.data.to(state_dict[name].dtype)
            state_dict[name].data.copy_(weights)
            torch.cuda.synchronize()
            del weights

