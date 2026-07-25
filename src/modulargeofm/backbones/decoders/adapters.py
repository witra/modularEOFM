import torch 
import torch.nn as nn
import torch.nn.functional as F

class LoSAAdepter(nn.Module):
    """
    ref: https://doi.org/10.48550/arXiv.2402.02887
    """
    def __init__(self, dim, r=8):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.down = nn.Linear(dim, r, bias=False)
        self.up = nn.Linear(r, dim, bias=False)

        nn.init.kaiming_uniform_(self.down.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        x = self.down(x)
        x = F.gelu(x)
        x = self.up(x)
        return self.alpha * x 
