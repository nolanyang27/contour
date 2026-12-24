"""The network that reads a mouth shape from 48 bands of sound."""
import torch
from torch import nn

from frontend import BANDS, level
from mouth import HIGHEST, LOWEST, PARAMETERS, SECTIONS, gaps

HIDDEN = 320
OUTPUTS = SECTIONS + len(PARAMETERS)


class TongueNet(nn.Module):
    """Predicts the gap in each section and the seven mouth parameters.

    Each output comes with a log variance, so the network can say how unsure it
    is. Several mouths can make the same sound.
    """

    def __init__(self):
        super().__init__()
        # The saved weights use the short names b (body) and o (output).
        self.b = nn.Sequential(
            nn.Linear(BANDS, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
        )
        self.o = nn.Linear(HIDDEN, 2 * OUTPUTS)

    def forward(self, bands):
        mean, log_variance = self.o(self.b(bands)).chunk(2, -1)
        return mean, log_variance.clamp(-7, 3)


def load_network(path):
    net = TongueNet()
    net.load_state_dict(torch.load(path))
    return net.eval()


def targets(mouths):
    """What the network should answer: gaps in cm, then parameters scaled to 0..1."""
    return torch.cat([gaps(mouths), (mouths - LOWEST) / (HIGHEST - LOWEST)], 1)


def gaussian_loss(mean, log_variance, target):
    return (0.5 * log_variance + 0.5 * (target - mean) ** 2 * torch.exp(-log_variance)).mean()


@torch.no_grad()
def read_clips(net, clips):
    """One mouth shape per clip: the median over its frames.

    `clips` is an array of unlevelled bands, [clips, frames, BANDS].
    """
    bands = level(torch.as_tensor(clips))
    shapes = net(bands.reshape(-1, BANDS))[0][:, :SECTIONS]
    return shapes.reshape(len(bands), -1, SECTIONS).median(1).values
