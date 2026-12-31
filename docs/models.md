# Model specification

[Overview](../README.md) · [中文说明](../README.zh-CN.md)

## From an occupied site to a periodic graph

[graph.py](../tcfusion/graph.py) expands every neighbor image within 5 Å. For site $i$, let $p_{iZ}$ be the occupancy of element $Z$ and $o_i=\sum_Z p_{iZ}$. Let $j$ index **images** in the neighborhood of $i$. Translations of $i$ can be neighbors, but the central self-pair is excluded. Distances $d_{ij}$ are rounded to $10^{-4}$ Å. A cell must be three-dimensional, every site must have a neighbor, and the shortest distance must be at least 0.65 Å.

| Zero-based indices | Site input |
| --- | --- |
| 0–117 | $3p_{iZ}$ in atomic number order |
| 118–137 | Twenty occupancy-weighted radial features |
| 138 | Total site occupancy $o_i$ |
| 139 | Nearest-neighbor distance divided by 3 |
| 140 | Sum of neighbor occupancies within 1.25 times the nearest distance, divided by 10 |
| 141 | Occupancy-weighted mean distance divided by 4 |
| 142 | Cube root of cell volume per occupied atom, divided by 3 |

Let $K(d;\mu,\sigma)=\exp[-(d-\mu)^2/(2\sigma^2)]$. The radial features are

$$
r_{ik}=\tfrac12\log\left(1+\sum_j o_j K(d_{ij};1+0.2k,0.19)\right),\qquad k=0,\ldots,19.
$$

The graph uses three distance channels with centers at 2.00, 3.15 and 4.45 Å. The offset in the denominator attenuates channels that have few nearby atoms.

$$
a_{ijc}=\frac{o_j K(d_{ij};\mu_c,0.48)}
{0.5+\sum_l o_l K(d_{il};\mu_c,0.48)},\qquad
m_{ic}=\sum_j a_{ijc}h_j .
$$

[models.py](../tcfusion/models.py) maps each site to 32 hidden units. Two residual layers each concatenate $h_i$ with its three messages, project 128 dimensions to 32, apply LayerNorm and SiLU, then add the result to $h_i$. Site weights $w_i=o_i/\sum_l o_l$ give a weighted mean and standard deviation. A floor of $10^{-5}$ is added to the nonnegative variance before taking its square root. The resulting 64 features pass through a linear layer, SiLU and dropout (0.10) to form a 48-dimensional crystal embedding.

Mixed sites enter as fractional occupations, without enumerating ordered supercells. Radial distances cannot capture every angular or ordering distinction.

## The 248 composition features

[chemistry.py](../tcfusion/chemistry.py) exposes `FEATURE_NAMES` in model order. The first 118 entries are $4f_Z$ for atomic fractions in atomic number order. The next 118 are $2\sqrt{f_Z}$. The remaining features use only elements present in the formula.

| Index | Statistic | Divisor |
| ---: | --- | ---: |
| 236 | Number of distinct elements | 5 |
| 237 | Maximum atomic fraction | 1 |
| 238 | Minimum atomic fraction | 1 |
| 239 | Population standard deviation of fractions | 0.3 |
| 240 | Mixing entropy with natural logarithm and $10^{-12}$ added inside the log | 1.5 |
| 241 | Fraction-weighted mean atomic number | 60 |
| 242 | Fraction-weighted standard deviation of atomic number | 30 |
| 243 | Fraction-weighted mean periodic table group | 15 |
| 244 | Fraction-weighted mean period | 6 |
| 245 | Maximum atomic number | 85 |
| 246 | Minimum atomic number | 35 |
| 247 | Atomic number range | 80 |

The MLP applies linear layers of widths 96 and 48, each followed by SiLU, with dropout (0.10) after the first activation. Multiplying every stoichiometric amount by a common factor leaves the descriptors unchanged.

## Regression and evaluation

Each single-branch head receives 48 values. Fusion concatenates the graph embedding followed by the composition embedding and learns from 96 values. Each head has a 64-unit hidden layer with SiLU, dropout (0.08) and a scalar linear output $z$.

[engine.py](../tcfusion/engine.py) minimizes Smooth L1 loss with $\beta=0.28$ against $\operatorname{asinh}(T_c/15)$ for labels in kelvin. The reported temperature is $15\sinh(\max(0,z))$ K. Clipping occurs only during evaluation and inference. A zero prediction does not imply absence of superconductivity.

Training uses AdamW with learning rate 0.003, weight decay 0.015, gradient norm clipping at 2 and cosine annealing to 0.00015. Each epoch shuffles the training rows. Each model starts from the same seed and uses the same partition in a comparison. The minimum validation MAE determines the checkpoint, with ties favoring the earliest epoch. Test metrics are calculated once from that checkpoint. R² is reported as `null` for constant test targets.

[data.py](../tcfusion/data.py) rounds normalized fractions to ten decimal places to identify groups. For structure input, it links formula groups with their cell-derived ratios before partitioning, so rounded representations of a shared cell stay together. A system split instead groups by the sorted element set. Neither method accounts for every related material or data source. Audit `split.csv` before using the results as a benchmark.

For repeatable comparisons, archive the input version with `split.csv` and `metrics.json`. The latter records the seed, number of CPU threads, Python and package versions. Floating-point reductions, particularly on GPU, may vary across devices. Model checkpoints store numeric arrays only and are loaded with pickling disabled.
