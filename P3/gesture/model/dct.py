import torch.nn as nn

class DCT(nn.Module):
    def __init__(self, in_features, spatial_resolution):
        super().__init__()

        self.intention_head = nn.Sequential(
            nn.Linear(
                in_features=in_features, 
                out_features=1,
                bias=True
            ),
            nn.Sigmoid()
        )
        self.spatial_head = nn.Linear(
            in_features=in_features, 
            out_features=spatial_resolution**2,
            bias=True
        )

    def forward(self, x):
        intent = self.intention_head(x)
        logits = self.spatial_head(x)

        return intent, logits


    