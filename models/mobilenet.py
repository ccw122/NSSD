import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

def mobilenetv2(args, num_classes=1000, **kwargs):
    """
    Constructs a MobileNetV2 architecture from torchvision.
    """
    try:
        model = mobilenet_v2(pretrained=False, **kwargs)
    except:
        # Fallback for older torchvision versions or different usages
        model = mobilenet_v2(**kwargs)

    # Some versions return model with classifier head
    if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
        in_features = model.classifier[1].in_features
        if num_classes != 1000:
             model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model
