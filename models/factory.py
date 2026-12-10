from .resnet import resnet18, resnet50, resnet101
from .convnet import convnet6
from .resnet_ap import resnetap10
from .mobilenet import mobilenetv2
from .efficientnet import efficientnetb0

class ModelFactory:
    _model_zoo = {
        "resnet18": resnet18,
        "resnet50": resnet50,
        "resnet101": resnet101,
        "convnet6": convnet6,
        "resnetap10": resnetap10,
        "vit": "vit_tiny_patch16_224",  # Vision Transformer Tiny
        "vits": "vit_small_patch16_224",
        "vitb": "vit_base_patch16_224",
        # EfficientNet-B0 and MobileNet-V2
        "efficientnet_b0": efficientnetb0,
        "mobilenetv2": mobilenetv2,
    }

    @classmethod
    def create(cls, model: str, args, num_classes: int, **kwargs):
        if model not in cls._model_zoo:
            raise ValueError(f"Model {model} not found in our model zoo.")

        tool = cls._model_zoo[model]
        if isinstance(tool, str):
            import timm
            model_instance = timm.create_model(tool, pretrained=False, num_classes=num_classes, **kwargs)
        else:
            # Use the function from the model zoo to create an instance.
            model_instance = tool(args, num_classes=num_classes, **kwargs)

        return model_instance