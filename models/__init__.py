# models/__init__.py

SUPPORTED_MODELS = (
    "simple_cnn", "resnet18", "resnet34", "wide_resnet",
    "mobilenet_v2", "mobilenet_v3_small",
)

# Architectures with ImageNet weights (model.init=auto uses them; model.init=imagenet requires them).
PRETRAINED_MODELS = ("resnet18", "resnet34", "mobilenet_v2", "mobilenet_v3_small")

def get_model_class(model_name: str):
    """
    The Plugin Registry: Lazy-loads and returns the uninstantiated PyTorch model class/function.
    """
    model_name = model_name.lower()
    
    if model_name == "simple_cnn":
        from .simple_cnn import SimpleCNN
        return SimpleCNN
        
    elif model_name == "resnet18":
        from .resnet import resnet18
        return resnet18
        
    elif model_name == "resnet34":
        from .resnet import resnet34
        return resnet34
        
    elif model_name == "wide_resnet":
        from .wide_resnet import WideResNet
        return WideResNet
        
    # --- MobileNet Wrappers ---
    elif model_name == "mobilenet_v2":
        from .mobilenet import MobileNet
        def build_mobilenet_v2(num_classes=10, in_channels=3, pretrained=False):
            return MobileNet(num_classes=num_classes, in_channels=in_channels, pretrained=pretrained, version="v2")
        return build_mobilenet_v2
        
    elif model_name == "mobilenet_v3_small":
        from .mobilenet import MobileNet
        def build_mobilenet_v3_small(num_classes=10, in_channels=3, pretrained=False):
            return MobileNet(num_classes=num_classes, in_channels=in_channels, pretrained=pretrained, version="v3_small")
        return build_mobilenet_v3_small

        
    else:
        raise ValueError(f"Model '{model_name}' not found. Supported options: {list(SUPPORTED_MODELS)}")
