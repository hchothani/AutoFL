# legacy/

Code that is not on the active execution path (`main.py` -> `runners/{async,sync}_runner.py`)
but may be worth mining later. Nothing here is imported by the active code; imports inside
these files are left as they were and may be broken.

| Folder | Contents | Why kept |
|---|---|---|
| `baselines/` | FedWeIT, FedRep, FedProto, STAMP, PLoRA, FedCPrompt, FedET, FedGEM, FedMA, FedRCIL, SACFL stubs | Starting point for SOTA baselines |
| `workloads/` | BDD100K / KITTI / CIFAR domain-incremental, Split/Permuted/Rotated MNIST, CORe50 (+ `config_utils.py`) | Domain-incremental scenarios to port into `workloads/` |
| `runners/`, `clients/` | Earlier async runner variants (thread pool, Ray w/o persistent workers, no-LoRA/no-proto, chatgptray snapshot) | Reference for no-LoRA / no-prototype ablations |
| `algorithms/` | Flower AsyncServer / AsyncClientManager, LatencyAwareFedAvg | Latency-aware sync strategy reference |
| `scripts/`, `configs/` | Cosine-threshold sweeper + its 18 configs, threshold regression script | To be replaced by the new sweep runner |
