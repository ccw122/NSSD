import torch
import torch.nn as nn
try:
    from torchvision.models import efficientnet_b0
except ImportError:
    # Older torchvision versions might not have efficientnet
    raise ImportError("EfficientNet requires a newer version of torchvision.")

def efficientnetb0(args, num_classes=1000, **kwargs):
    """
    Constructs an EfficientNet-B0 architecture from torchvision.
    """
    try:
        model = efficientnet_b0(pretrained=False, **kwargs)
    except:
        model = efficientnet_b0(**kwargs)

    # Replace the classifier head
    if num_classes != 1000:
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, num_classes)
        
    return model
