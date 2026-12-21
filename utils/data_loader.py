import torch
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np

# Import the dynamic router
from workloads import load_workload
from utils.seeding import derive_seed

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

def split_dataset_by_phase(dataset, num_phases: int, num_classes: int):
    """Splits a dataset into phase-specific subsets based on disjoint class labels."""
    if num_phases == 1:
        return [dataset], [list(range(num_classes))]
        
    labels = get_labels(dataset)
    classes_per_phase = max(1, num_classes // num_phases)
    
    phase_datasets = []
    phase_classes_list = []
    
    for p in range(num_phases):
        start_class = p * classes_per_phase
        # Ensure the last phase picks up any remaining classes
        end_class = (p + 1) * classes_per_phase if p < num_phases - 1 else num_classes
        allowed_classes = list(range(start_class, end_class))
        
        mask = np.isin(labels, allowed_classes)
        phase_indices = np.where(mask)[0]
        
        phase_datasets.append(Subset(dataset, phase_indices))
        phase_classes_list.append(allowed_classes)
        
    return phase_datasets, phase_classes_list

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

    # 1. Split temporally into phases
    train_phases, phase_classes_list = split_dataset_by_phase(global_train_dataset, num_phases, num_classes)
    test_phases, _ = split_dataset_by_phase(global_test_dataset, num_phases, num_classes)
    print(f"[Dataset] successfully split Dataset into Phases: {num_phases}")

    client_train_loaders = [[] for _ in range(num_clients)]
    client_test_loaders = [[] for _ in range(num_clients)]
    global_test_loaders = []
    
    # 2. Process each phase independently
    for phase_idx in range(num_phases):
        phase_classes = phase_classes_list[phase_idx]
        
        if partition_type == "iid":
            train_seed = test_seed = seed
        else:
            train_seed, test_seed = derive_seed(seed, phase_idx, 0), derive_seed(seed, phase_idx, 1)
        c_train_subsets = partition_dataset(train_phases[phase_idx], num_clients, phase_classes, partition_type, alpha, train_seed)
        c_test_subsets = partition_dataset(test_phases[phase_idx], num_clients, phase_classes, partition_type, alpha, test_seed)

        global_test_loaders.append(
            DataLoader(test_phases[phase_idx], batch_size=eval_batch_size, shuffle=False)
        )
        
        for cid in range(num_clients):
            drop_last = len(c_train_subsets[cid]) > batch_size
            client_train_loaders[cid].append(
                DataLoader(c_train_subsets[cid], batch_size=batch_size, shuffle=True, drop_last=drop_last)
            )
            client_test_loaders[cid].append(
                DataLoader(c_test_subsets[cid], batch_size=batch_size, shuffle=False)
            )

    return client_train_loaders, client_test_loaders, global_test_loaders, metadata
