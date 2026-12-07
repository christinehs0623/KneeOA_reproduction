import timm
import torch.nn as nn
from termcolor import colored

class ViewerFC(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

def backbone_name(layers, se, dw):
    if layers == 18:
        bb_name = 'resnet18'
    elif layers == 34:
        bb_name = 'resnet34'
    elif layers == 50:
        if not se and not dw:
            bb_name = 'resnet50'
        elif se and not dw:
            bb_name = 'seresnet50'        # timm name
        else:
            bb_name = 'seresnext50_32x4d' # timm name
    elif layers == 101:
        if not se and not dw:
            bb_name = 'resnet101'
        elif se and not dw:
            bb_name = 'seresnet101'
        else:
            bb_name = 'seresnext101_32x4d'
    else:
        raise NotImplementedError
    return bb_name

class ResNet(nn.Module):
    def __init__(self, se, dw, layers, drop, ncls, pretrained=True):
        super(ResNet, self).__init__()
        bb_name = backbone_name(layers, se, dw)
        if pretrained:
            print(colored('====> ', 'green') + f'Pre-trained {bb_name} is used as backbone')
            model = timm.create_model(bb_name, pretrained=True)
        else:
            print(colored('====> ', 'green') + f'Non-pretrained {bb_name} is used!')
            model = timm.create_model(bb_name, pretrained=False)

        # Strip classifier head, keep feature encoder
        self.encoder = nn.Sequential(
            model.conv1, model.bn1, model.act1, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
            nn.AdaptiveAvgPool2d(1)
        )
        in_features = model.fc.in_features if hasattr(model, 'fc') else model.last_linear.in_features

        if drop > 0:
            self.classifier = nn.Sequential(ViewerFC(), nn.Dropout(drop), nn.Linear(in_features, ncls))
        else:
            self.classifier = nn.Sequential(ViewerFC(), nn.Linear(in_features, ncls))

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x