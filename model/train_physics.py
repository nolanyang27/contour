"""Trains the network to undo the simulator: sound in, mouth shape out.

No recordings are involved. The result reads simulated voices well and real ones
less well, which is what train_voices.py is for.
"""
import argparse
import time
from pathlib import Path

import torch

from frontend import random_pitch, simulated_bands
from mouth import PARAMETERS, SECTIONS
from network import TongueNet, gaussian_loss, targets
from simulate import load_simulated

DATA = Path(__file__).parent / "data"
BATCH = 1024
HELD_BACK = 8192  # simulated mouths kept for the final check


def train(net, mouths, responses, steps):
    wanted = targets(mouths)
    optimiser = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, steps)
    start = time.time()
    for step in range(steps):
        batch = torch.randint(0, len(mouths), (BATCH,))
        bands = simulated_bands(responses[batch], random_pitch(mouths[batch]))
        loss = gaussian_loss(*net(bands), wanted[batch])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % 500 == 0:
            print(f"step {step}  loss {loss.item():.3f}  {time.time() - start:.0f} s", flush=True)


@torch.no_grad()
def check(net, mouths, responses):
    """Compare the network with always answering the average mouth."""
    wanted = targets(mouths)
    read, _ = net(simulated_bands(responses, random_pitch(mouths)))
    error = (read - wanted).pow(2).mean(0).sqrt()
    baseline = (wanted - wanted.mean(0)).pow(2).mean(0).sqrt()
    print(f"gap error {error[:SECTIONS].mean():.3f} cm, average mouth {baseline[:SECTIONS].mean():.3f} cm")
    explained = 1 - (error / baseline)[SECTIONS:] ** 2
    for name, value in zip(PARAMETERS, explained):
        print(f"  {name}: {value:.2f} of the variance explained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--out", type=Path, default=DATA / "physics.pt")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(0)
    mouths, responses = load_simulated()
    print(f"{len(mouths)} simulated mouths")
    net = TongueNet()
    train(net, mouths[:-HELD_BACK], responses[:-HELD_BACK], args.steps)
    check(net, mouths[-HELD_BACK:], responses[-HELD_BACK:])
    torch.save(net.state_dict(), args.out)


if __name__ == "__main__":
    main()
