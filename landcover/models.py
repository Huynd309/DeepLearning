"""CNN tự viết và các backbone ImageNet dùng để đối chiếu."""
import torch
from torch import nn
from torchvision import models

MODEL_NAMES = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "densenet121": "DenseNet121",
    "resnet50_random": "ResNet50 (ngẫu nhiên)",
}


class LandcoverCNN(nn.Module):
    """CNN tự định nghĩa; mọi trọng số đều được khởi tạo ngẫu nhiên.

    RGB -> 4 khối Conv/BatchNorm/ReLU/MaxPool -> pooling 2x2
    -> Linear 128 -> Dropout -> logits của các lớp.
    Không gọi kiến trúc torchvision hay nạp trọng số bên ngoài.
    """

    def __init__(self, num_classes=5):
        super().__init__()
        blocks = []
        channels = 3
        for width in (16, 32, 64, 128):
            blocks.extend([
                nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, images):
        return self.classifier(self.features(images))


def build_backbone(name):
    weights_name = "IMAGENET1K_V1"
    if name in {"resnet50", "resnet50_random"}:
        weights = None if name.endswith("_random") else models.ResNet50_Weights.IMAGENET1K_V1
        network = models.resnet50(weights=weights)
        width = network.fc.in_features
        network.fc = nn.Identity()
        if weights is None:
            weights_name = "RANDOM"
    elif name == "densenet121":
        base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        width = base.classifier.in_features
        network = nn.Sequential(base.features, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    elif name == "vgg16":
        base = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        width = 512
        network = nn.Sequential(base.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    else:
        raise ValueError(f"Mô hình không hợp lệ: {name}")
    network.requires_grad_(False)
    return network.eval(), width, weights_name


def seed_torch(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA chưa sẵn sàng. Dùng --device cpu hoặc cài PyTorch có hỗ trợ CUDA.")
    return torch.device(name)


def normalize_features(features):
    return torch.nn.functional.normalize(features, dim=1) * 10.0
