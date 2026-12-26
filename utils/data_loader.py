import torch
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np

# Import the dynamic router
from workloads import load_workload
from utils.config import scenario_schedule
from utils.seeding import derive_seed
from workloads.corruptions import CorruptedDataset

def get_labels(dataset):
    """Recursively extracts labels, handling PyTorch Subsets safely."""
    if isinstance(dataset, Subset):
        parent_labels = get_labels(dataset.dataset)
        return parent_labels[dataset.indices]
    if hasattr(dataset, 'targets'):
        return np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        return np.array(dataset.labels)
    else:
        return np.array([dataset[i][1] for i in range(len(dataset))])

def class_groups(num_groups: int, num_classes: int, order=None):
    """Classes of each group: consecutive chunks of `order` (default 0..num_classes-1), the last
    group taking any remainder."""
    order = list(range(num_classes)) if order is None else [int(c) for c in order]
    per = max(1, num_classes // num_groups)
    return [order[g * per:(g + 1) * per] if g < num_groups - 1 else order[g * per:] for g in range(num_groups)]


def split_dataset_by_phase(dataset, num_phases: int, num_classes: int, order=None):
    """Splits a dataset into subsets of disjoint class groups (one per phase / true context)."""
    if num_phases == 1:
        return [dataset], [list(range(num_classes))]
    labels = get_labels(dataset)
    phase_datasets, phase_classes_list = [], []
    for allowed_classes in class_groups(num_phases, num_classes, order):
        mask = np.isin(labels, allowed_classes)
        phase_datasets.append(Subset(dataset, np.where(mask)[0]))
        phase_classes_list.append(sorted(allowed_classes))
    return phase_datasets, phase_classes_list


def split_dataset_into_shards(dataset, num_shards: int, seed: int):
    """Disjoint, seeded, near-equal shards of the images (domain_il: one shard per true context)."""
    perm = np.random.default_rng(seed).permutation(len(dataset))
    return [Subset(dataset, np.sort(idx)) for idx in np.array_split(perm, num_shards)]


def partition_niid(dataset, num_clients: int, phase_classes: list, alpha: float, seed: int):
    """Distributes dataset indices to clients using a Dirichlet Distribution (Non-IID)."""
    rng = np.random.default_rng(seed)
    labels = get_labels(dataset)
    client_indices = {i : [] for i in range(num_clients)}

    for k in phase_classes:
        idx_k = np.where(labels == k)[0]
        if len(idx_k) == 0: continue
        
        rng.shuffle(idx_k)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        proportions = np.cumsum(proportions) * len(idx_k)
        splits = proportions.astype(int)[:-1]

        idx_k_split = np.split(idx_k, splits)
        for i in range(num_clients):
            client_indices[i].extend(idx_k_split[i].tolist())

    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return [Subset(dataset, client_indices[i]) for i in range(num_clients)]

def partition_iid(dataset, num_clients: int, seed: int):
    """Standard IID Partitioning"""
    total_size = len(dataset)
    base_size = total_size // num_clients
    remainder = total_size % num_clients
    lengths = [base_size + 1 if i < remainder else base_size for i in range(num_clients)]
    return random_split(dataset, lengths, generator=torch.Generator().manual_seed(seed))

def partition_dataset(dataset, num_clients: int, phase_classes: list, partition_type: str, alpha: float, seed: int):
    """Split the global dataset into smaller chunks for each vehicle/client."""
    if partition_type == "iid":
        print(f"[Dataset] Partitioning IID..")
        return partition_iid(dataset, num_clients, seed)
    elif partition_type == "niid":
        print(f"[Dataset] Partitioning NIID (Dirichlet alpha = {alpha})")
        return partition_niid(dataset, num_clients, phase_classes, alpha, seed)
    else:
        raise ValueError(f"Partition type '{partition_type}' is not supported.")

def get_data_loaders(cfg):
    """Main entry point. Handles fetching, temporal splitting, and partitioning.

    Seeding: the IID split of every phase uses `seed` itself (identical to the old fixed 42 when
    seed=42); the NIID Dirichlet split uses an independent stream per (phase, train/test).
    """
    workload_name = cfg.scenario.workload
    data_dir = cfg.scenario.data_dir
    batch_size = cfg.client.batch_size
    partition_type = cfg.scenario.split
    alpha = cfg.scenario.alpha
    num_clients = cfg.scenario.num_vehicles
    num_phases = cfg.scenario.num_phases
    seed = int(cfg.seed)
    eval_batch_size = cfg.eval.batch_size

    global_train_dataset, global_test_dataset, metadata = load_workload(workload_name, data_dir)
    num_classes = metadata["num_classes"]
    schedule = scenario_schedule(cfg)
    n_true = max(schedule) + 1
    scen = cfg.scenario

    # 1. The true contexts: disjoint class groups (class_il) or disjoint image shards (domain_il)
    if scen.type == "class_il":
        if n_true > num_classes:
            raise ValueError(f"scenario: {n_true} class-incremental contexts but only {num_classes} classes")
        order = None
        if scen.class_order == "shuffled":
            order = np.random.default_rng(derive_seed(seed, 6000)).permutation(num_classes).tolist()
            print(f"[Dataset] Class order (seeded): {order}")
        train_ctx, ctx_classes = split_dataset_by_phase(global_train_dataset, n_true, num_classes, order)
        test_ctx, _ = split_dataset_by_phase(global_test_dataset, n_true, num_classes, order)
        domains = None
    else:
        train_ctx = split_dataset_into_shards(global_train_dataset, n_true, derive_seed(seed, 7000))
        test_ctx = split_dataset_into_shards(global_test_dataset, n_true, derive_seed(seed, 7001))
        ctx_classes = [list(range(num_classes))] * n_true
        domains = list(scen.domains)[:n_true]

    def with_domain(ds, k):
        if domains is None:
            return ds
        return CorruptedDataset(ds, domains[k], scen.severity, derive_seed(seed, 7100, k))

    print(f"[Dataset] {scen.type}: {n_true} true contexts"
          + (f" (domains {domains}, severity {scen.severity})" if domains else "")
          + f"; schedule over {num_phases} phases: {schedule}")

    client_train_loaders = [[] for _ in range(num_clients)]
    client_test_loaders = [[] for _ in range(num_clients)]
    # One global test set per TRUE context (a recurring context is evaluated on the same test data)
    global_test_loaders = [DataLoader(with_domain(test_ctx[k], k), batch_size=eval_batch_size, shuffle=False)
                           for k in range(n_true)]

    # 2. Each phase: its true context's data, partitioned over the vehicles. A recurring context
    #    is re-partitioned with a new seed, so each vehicle brings other samples of it.
    for phase_idx, k in enumerate(schedule):
        phase_classes = ctx_classes[k]
        recurring = k in schedule[:phase_idx]
        if partition_type == "iid":
            train_seed = test_seed = derive_seed(seed, phase_idx, 2) if recurring else seed
        else:
            train_seed, test_seed = derive_seed(seed, phase_idx, 0), derive_seed(seed, phase_idx, 1)
        c_train_subsets = partition_dataset(train_ctx[k], num_clients, phase_classes, partition_type, alpha, train_seed)
        c_test_subsets = partition_dataset(test_ctx[k], num_clients, phase_classes, partition_type, alpha, test_seed)

        for cid in range(num_clients):
            # A vehicle can hold no data of a phase (niid with a small alpha and many vehicles):
            # its loader is None and the runners treat it as a vehicle with nothing to contribute.
            # Fewer than 2 images counts as none (BatchNorm cannot train on a batch of 1).
            train_sub = with_domain(c_train_subsets[cid], k)
            if len(train_sub) < 2:
                client_train_loaders[cid].append(None)
            else:
                drop_last = len(train_sub) > batch_size
                client_train_loaders[cid].append(
                    DataLoader(train_sub, batch_size=batch_size, shuffle=True, drop_last=drop_last)
                )
            test_sub = with_domain(c_test_subsets[cid], k)
            client_test_loaders[cid].append(
                DataLoader(test_sub, batch_size=batch_size, shuffle=False) if len(test_sub) else None
            )

    return client_train_loaders, client_test_loaders, global_test_loaders, metadata
