import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

def get_model(num_classes=6):
    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    for p in model.parameters():
        p.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model

# Constructs torchvision ResNet-50 with a frozen backbone and a 6-class linear classification head.
