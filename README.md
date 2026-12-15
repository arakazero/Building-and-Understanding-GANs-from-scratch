# When eight out of eight hides a GAN failure

Both generators reached all eight target clusters. One still put **35.2%**
of its samples in the gaps or beyond the clusters. The other missed just
**3.9%** in the same seed-42 comparison.

![Generated points from a Gaussian input and an eight-component input with the same target circles](benchmark.svg)

The dotted circles mark where a generated point counts as a hit. The plot
shows the first 800 points from each run. The percentages use all 2,000.

## The experiment

A generative adversarial network learns to draw points on a ring of eight
small clouds. The generator tries to imitate the training samples, while the
discriminator learns to tell the two sets apart.

The [paired experiment](experiment.py) changes the distribution of the
generator’s input noise. One version starts from a standard Gaussian. The other
starts from eight small clouds with matching per-axis variance. Both use
identical initial weights within each pair, the same sequence of real examples,
the same networks, and 2,500 generator and discriminator updates each.

| Seed | Clusters hit by both | Outside · Gaussian | Outside · mixture | TV · Gaussian | TV · mixture |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 8/8 | 29.75% | 6.75% | 0.2975 | 0.0705 |
| 42 | 8/8 | 35.20% | 3.90% | 0.3535 | 0.0510 |
| 91 | 8/8 | 33.10% | 10.15% | 0.3395 | 0.1015 |

A hit falls within 0.22 units of a target centre. The total variation (TV)
score compares the eight cluster shares and an outside bucket with an ideal
uniform allocation and zero misses. Zero means a perfect match to those
bucket counts. It cannot tell how well points are distributed inside a circle.
[Inspect every count](results.json).

## Reproduce on CPU

Use Python 3.12 and PyTorch 2.8.0. No training data download is needed.

```sh
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python experiment.py --steps 2500 --seeds 17 42 91
```

For a fast check, try `python experiment.py --steps 10 --seeds 42`. The short
run tests execution only.

## What the result means

The mixture gets a strong hint, the actual number and geometry of the modes.
The experiment measures how much that assumption helps on this synthetic task.
Three seeds cannot establish that the same approach works on images or on
data with unknown structure.

The [original study](CS2_Notebook_1.ipynb) changed architecture, input noise
and training schedule together. It also explores sine waves and kernel-based
distribution comparisons. The paired run above isolates the choice of input
distribution. The remaining notebooks preserve the wider study.
