import time
import random
import json

import flwr as fl
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import numpy as np

from core.training import compute_prototype, local_train, recalibrate_bn
from utils.config import to_plain_dict
from utils.seeding import derive_seed, seed_everything

class SyncSimulatedClient(fl.client.NumPyClient):
    """A clean, standard synchronous Flower client."""
    
    def __init__(self, cid: str, model_fn, train_loaders: list, test_loaders: list, device, cfg):
        self.cid = cid
        self.model = model_fn().to(device)
        self.train_loaders = train_loaders
        self.test_loaders = test_loaders
        self.device = device
        self.cfg = cfg

        # Extracting network simulation params
        self.simulate_delay = cfg.client.delay.enabled
        self.min_delay = cfg.client.delay.min
        self.max_delay = cfg.client.delay.max
        self.optimizer_cfg = to_plain_dict(cfg.client.optimizer)
        self.compression_cfg = to_plain_dict(cfg.context.prototype.compression)

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[np.ndarray]):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        # Dynamically select phase loader
        current_phase = config.get("current_phase", 0)
        active_train_loader = self.train_loaders[current_phase]
        # Per (vehicle, round) RNG stream: reproducible, and not the same shuffle every round
        seed_everything(derive_seed(self.cfg.seed, 2000 + int(self.cid), int(config.get("server_round", 0))),
                        self.cfg.deterministic)
        
        if self.simulate_delay:
            download_delay = random.uniform(self.min_delay/2.0, self.max_delay/2.0)
            time.sleep(download_delay)
            
        self.set_parameters(parameters)
        if self.cfg.client.bn_recalibration == "arrival":
            recalibrate_bn(self.model, active_train_loader, self.device, self.cfg.client.bn_recalibration_batches)
        num_examples = len(active_train_loader.dataset)
        avg_loss = local_train(self.model, active_train_loader, self.cfg.client.local_epochs,
                               self.optimizer_cfg, self.device, self.cfg.client.norm_mode)
        prototype = compute_prototype(self.model, active_train_loader, self.device, self.compression_cfg)
        client_prototype = prototype.tolist() if prototype is not None else None

        if self.simulate_delay:
            upload_delay = random.uniform(self.min_delay/2.0, self.max_delay /2.0)
            time.sleep(upload_delay)

        metrics = {
            "loss": avg_loss,
            "client_id": self.cid
        }

        if client_prototype is not None:
            metrics["prototype"] = json.dumps(client_prototype)
        
        return self.get_parameters(config={}), num_examples, metrics

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        current_phase = config.get("current_phase", 0)
        active_test_loader = self.test_loaders[current_phase]
        
        self.set_parameters(parameters)
        if self.cfg.client.bn_recalibration == "arrival":
            # re-estimate on the vehicle's own (unlabeled) training data, as in fit()
            recalibrate_bn(self.model, self.train_loaders[current_phase], self.device,
                           self.cfg.client.bn_recalibration_batches)
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        
        num_examples = len(active_test_loader.dataset)
        total_loss, correct = 0.0, 0
        
        with torch.no_grad():
            for batch in active_test_loader:
                if isinstance(batch, dict):
                    images, labels = batch.get("img", batch.get("x")).to(self.device), batch.get("label", batch.get("y")).to(self.device)
                else:
                    images, labels = batch[0].to(self.device), batch[1].to(self.device)
                    
                outputs = self.model(images)
                total_loss += criterion(outputs, labels).item() * labels.size(0)
                correct += outputs.max(1)[1].eq(labels).sum().item()

        avg_loss = float(total_loss / max(1, num_examples))
        accuracy = float(correct / max(1, num_examples))
        
        return avg_loss, num_examples, {"accuracy": accuracy}
