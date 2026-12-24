"""Makes training data: random mouths and the response of each one."""
import argparse
from pathlib import Path

import torch

from mouth import RESPONSE_GRID, random_mouths, response

DATA = Path(__file__).parent / "data"
BATCH = 2048


def simulate(batches):
    mouths, responses = [], []
    for _ in range(batches):
        batch = random_mouths(BATCH)
        mouths.append(batch)
        responses.append(response(batch, RESPONSE_GRID))
    return torch.cat(mouths), torch.cat(responses)


def load_simulated():
    """All simulated mouths and responses, from every file in data/."""
    files = sorted(DATA.glob("sim[0-9].pt"))
    if not files:
        raise FileNotFoundError("no simulated mouths in data/, run simulate.py first")
    parts = [torch.load(file) for file in files]
    return torch.cat([mouths for mouths, _ in parts]), torch.cat([r for _, r in parts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1, help="also numbers the output file, 0 to 9")
    parser.add_argument("--batches", type=int, default=36, help=f"of {BATCH} mouths each")
    parser.add_argument("--out", type=Path, help="default: data/sim<seed>.pt")
    args = parser.parse_args()

    # One thread each, so that several seeds can run side by side.
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.save(simulate(args.batches), args.out or DATA / f"sim{args.seed}.pt")


if __name__ == "__main__":
    main()
