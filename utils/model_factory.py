# utils/model_factory.py

import inspect
from omegaconf import DictConfig
from models import get_model_class

from utils.config import resolve_pretrained
from utils.peft_utils import wrap_with_lora

def create_model(cfg: DictConfig):
    """
    Reads the config, dynamically inspects the requested model's signature, 
    and instantiates it with perfect precision.
    """
    model_name = cfg.model.name
    
    # 1. Dimensions come from the workload metadata (filled into cfg.runtime by main.py)
    if cfg.runtime.num_classes is None:
        raise RuntimeError("cfg.runtime.* is not filled yet: load the workload before building models")
    num_classes = cfg.runtime.num_classes
    in_channels = cfg.runtime.in_channels
    input_size = cfg.runtime.input_size
    lora_enabled = cfg.adapters.lora.enabled
    
    # 2. Get the blueprint function/class from our registry
    ModelConstructor = get_model_class(model_name)
    
    # 3. Build a dictionary of ALL our available dataset traits
    available_kwargs = {
        "num_classes": num_classes,
        "in_channels": in_channels,
        "input_size": input_size,
        "pretrained": resolve_pretrained(cfg),
    }
    
    # 4. DYNAMIC INSPECTION: 
    # Scan the model's __init__ to see which arguments it actually accepts.
    # If the model doesn't want 'input_size' (like ResNet), we simply don't pass it!
    sig = inspect.signature(ModelConstructor)
    valid_kwargs = {
        key: value for key, value in available_kwargs.items() 
        if key in sig.parameters
    }
    
    # 5. Build and return the model safely
    try:
        base_model = ModelConstructor(**valid_kwargs)
        if lora_enabled:
            final_model = wrap_with_lora(base_model, cfg)
            return final_model
        else:
            return base_model
    except Exception as e:
        raise RuntimeError(f"Failed to instantiate model '{model_name}': {e}")


def get_model_fn(cfg: DictConfig):
    """
    Creates a closure that returns a fresh model instance.
    This guarantees Ray Actors and Flower Clients can build identical 
    copies of the model in their own isolated memory spaces.
    """
    def model_fn():
        return create_model(cfg)
    return model_fn
