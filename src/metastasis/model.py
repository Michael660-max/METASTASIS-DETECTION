"""Slide classifier operating on cached features and normalized coordinates."""

import torch
from torch import nn


class SlideTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        model = config["model"]
        width = model["embedding_dim"]
        self.project = nn.Linear(config["encoder"]["feature_dim"], width)
        self.spatial = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        block = nn.TransformerEncoderLayer(
            width, model["heads"], model["feedforward_dim"], model["dropout"], batch_first=True
        )
        self.blocks = nn.TransformerEncoder(block, model["blocks"])
        # TransformerEncoder clones the initial block. Give each clone independent weights.
        for layer in self.blocks.layers:
            for param in layer.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
        self.head = nn.Sequential(
            nn.Linear(width, model["classification_hidden_dim"]),
            nn.ReLU(),
            nn.Linear(model["classification_hidden_dim"], 1),
        )

    def forward(self, features, coords, padding_mask=None):
        """Return one logit per slide. True mask entries mark padded patches."""
        patches = self.project(features) + self.spatial(coords)
        tokens = torch.cat([self.cls.expand(len(patches), -1, -1), patches], dim=1)
        if padding_mask is not None:
            padding_mask = nn.functional.pad(padding_mask, (1, 0), value=False)
        encoded = self.blocks(tokens, src_key_padding_mask=padding_mask)
        return self.head(encoded[:, 0]).squeeze(-1)
