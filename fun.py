import torch
import torch.nn as nn


class CosineLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, feature1, feature2):
        cos = nn.functional.cosine_similarity(feature1, feature2, dim=1)
        ano_map = torch.ones_like(cos) - cos
        loss = (ano_map.view(ano_map.shape[0], -1).mean(-1)).mean()
        return loss
