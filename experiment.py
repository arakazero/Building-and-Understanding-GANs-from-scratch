"""Paired CPU ablation of GAN latent priors on eight synthetic clusters."""
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


def ring():
    theta = torch.arange(8) * (math.pi / 4)
    return 2 * torch.stack((theta.cos(), theta.sin()), dim=1)


def targets(n, rng):
    return ring()[torch.randint(8, (n,), generator=rng)] + .08 * torch.randn(n, 2, generator=rng)


def latent(n, mode, rng):
    if mode == "normal":
        return torch.randn(n, 2, generator=rng)
    if mode != "mixture":
        raise ValueError(mode)
    # Match the standard normal's per-axis variance. The ring geometry is known.
    centers = ring()[torch.randint(8, (n,), generator=rng)]
    return (centers + .10 * torch.randn(n, 2, generator=rng)) / math.sqrt(2 + .10**2)


def measure(points, radius=.22):
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("Supply at least one 2D point")
    if not torch.isfinite(points).all() or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Points and radius must be finite, radius positive")
    distances, ids = torch.cdist(points, ring()).min(1)
    counts = torch.bincount(ids[distances <= radius], minlength=8)
    # Total variation includes a ninth bucket for samples missing all eight circles.
    shares = counts.double() / len(points)
    outside = 1 - shares.sum().item()
    return {
        "counts": counts.tolist(),
        "covered": int((counts > 0).sum()),
        "at_least_one_percent": int((shares >= .01).sum()),
        "outside": round(outside, 6),
        "total_variation": round(((shares - .125).abs().sum().item() + outside) / 2, 6),
    }


def net(out_dim):
    return nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(.2), nn.Linear(64, 64),
                         nn.LeakyReLU(.2), nn.Linear(64, out_dim))


def train(seed, mode, steps):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    data_rng = torch.Generator().manual_seed(seed + 1)
    noise_rng = torch.Generator().manual_seed(seed + 2)
    generator, discriminator = net(2), net(1)
    gen_opt = torch.optim.Adam(generator.parameters(), lr=.0005, betas=(.5, .999))
    disc_opt = torch.optim.Adam(discriminator.parameters(), lr=.0005, betas=(.5, .999))
    for _ in range(steps):
        real = targets(128, data_rng)
        with torch.no_grad():
            fake = generator(latent(128, mode, noise_rng))
        disc_opt.zero_grad()
        loss_d = (F.softplus(-discriminator(real)).mean() + F.softplus(discriminator(fake)).mean()) / 2
        loss_d.backward()
        disc_opt.step()
        gen_opt.zero_grad()
        generated = generator(latent(128, mode, noise_rng))
        loss_g = F.softplus(-discriminator(generated)).mean()
        loss_g.backward()
        gen_opt.step()
    with torch.no_grad():
        return generator(latent(2000, mode, torch.Generator().manual_seed(seed + 3)))


def run(seeds, steps):
    results = []
    for seed in seeds:
        for mode in ("normal", "mixture"):
            points = train(seed, mode, steps)
            results.append({"seed": seed, "prior": mode, **measure(points)})
    return {"steps_per_model": steps, "n_per_model": 2000, "radius": .22, "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 91])
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.seeds, args.steps), indent=2))
