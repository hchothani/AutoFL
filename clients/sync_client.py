import time
import random
import json

import flwr as fl
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import numpy as np

from utils.compression_utils import find_classifier_module
from utils.config import to_plain_dict
from utils.optim import build_optimizer
from utils.prototypes import client_transform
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
        self.model.train()
        optimizer = build_optimizer(self.model.parameters(), self.optimizer_cfg)
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        num_examples = len(active_train_loader.dataset)
        
        for _ in range(self.cfg.client.local_epochs):
            for batch in active_train_loader:
                if isinstance(batch, dict):
                    images = batch.get("img", batch.get("x")).to(self.device)
                    labels = batch.get("label", batch.get("y")).to(self.device)
                else:
                    images, labels = batch[0].to(self.device), batch[1].to(self.device)

                optimizer.zero_grad()
                loss = criterion(self.model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        avg_loss = total_loss / max(1, len(active_train_loader) * self.cfg.client.local_epochs)

        self.model.eval() # Lock weights and batch norm
        
        feature_sum = None
        feature_count = 0
        
        def feature_hook(module, input, output):
            nonlocal feature_sum, feature_count
            # input[0] shape: (batch_size, feature_dim)
            batch_features = input[0].detach().cpu().numpy()
            if batch_features.ndim > 2:
                batch_features = batch_features.reshape(batch_features.shape[0], -1)
            
            if feature_sum is None:
                feature_sum = np.sum(batch_features, axis=0)
            else:
                feature_sum += np.sum(batch_features, axis=0)
            feature_count += batch_features.shape[0]

        # Attach Hook to outermost classifier (guarantees receiving full backbone feature vector)
        classifier_layer = find_classifier_module(self.model)
        hook_handle = classifier_layer.register_forward_hook(feature_hook)

        # Single rapid forward pass without gradients
        try:
            with torch.no_grad():
                for batch in active_train_loader:
                    if isinstance(batch, dict):
                        images = batch.get("img", batch.get("x")).to(self.device)
                    elif isinstance(batch, (tuple, list)):
                        images = batch[0].to(self.device)
                    else: continue
                    _ = self.model(images)
        finally:
            hook_handle.remove() # Always clean up

        # Calculate perfect centroid with external prototype compression
        if feature_count > 0:
            raw_proto = feature_sum / feature_count
            client_prototype = client_transform(raw_proto, self.compression_cfg).tolist()
        else:
            client_prototype = None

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
