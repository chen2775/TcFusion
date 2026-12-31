# TcFusion

[中文说明](README.zh-CN.md) · [Model details](docs/models.md) · [Synthetic example](examples/make_demo.py)

**How much does crystal structure add to a formula when predicting superconducting transition temperature?** TcFusion lets you train a periodic graph neural network, a composition MLP and a joint model on the same split. Each predicts one transition temperature in kelvin.

| Model | Input at inference | Representation | Parameters |
| --- | --- | --- | ---: |
| `gnn` | Crystal structure | Two periodic message-passing layers and occupancy-weighted pooling | 19,313 |
| `mlp` | Chemical formula | 248 composition descriptors | 31,761 |
| `fusion` | Crystal structure, optionally with a checked formula | Concatenation of two jointly optimized 48-dimensional embeddings | 50,945 |

```mermaid
flowchart LR
    S["CIF or POSCAR"] --> G["Periodic graph<br/>143 features per site"]
    S -->|site occupancies| C["248 composition features"]
    F["Explicit formula"] --> C
    G --> E["GNN · 48"]
    C --> M["MLP · 48"]
    E --> A["Structure-only Tc"]
    M --> B["Formula-only Tc"]
    E --> J["Concatenate · 96"]
    M --> J
    J --> D["Joint Tc"]
```

Each row of the table is a separately trained model. The joint model has its own encoders and a single regression head. It does not average the two standalone predictions.

## Run the example

Use Python 3.12 in an activated virtual environment. From the repository root, run

```bash
python -m pip install -e .
python examples/make_demo.py demo
python -m tcfusion train --data demo/train.csv --model all --epochs 12 --batch-size 8 --out runs/demo
python -m tcfusion predict --data demo/query.csv --weights runs/demo/gnn/model.npz runs/demo/mlp/model.npz runs/demo/fusion/model.npz --out runs/demo/predictions.csv
```

Open `runs/demo/predictions.csv`. Rows `synthetic_09` and `synthetic_10` both have formula LiF, but their sites occupy different lattices. The MLP sees identical inputs. The graph models can distinguish the two cells. To run the MLP without opening any structure files, use

```bash
python -m tcfusion predict --data demo/formulas.csv --weights runs/demo/mlp/model.npz --out runs/demo/formulas.csv
```

**The example is synthetic.** The generator creates 32 illustrative crystals, including eight mixed-site structures. It assigns invented labels using atomic number and volume. The query rows reuse entries in the example table. Use the example to check the pipeline only. The repository includes no experimental data or pretrained weights.

## Train on your data

Use a UTF-8 CSV. Paths are relative to the CSV file. These rows illustrate the format using the synthetic example.

```csv
id,formula,structure,tc_k
synthetic_01,Al,cifs/synthetic_01.cif,12.636
synthetic_09,LiF,cifs/synthetic_09.cif,24.0
```

- Use a unique `id` per row and a finite, nonnegative `tc_k` for training. Leave the target column out of prediction files.
- For `mlp` supply `formula`. Decimal occupancies and parentheses work, e.g. `(Ba0.6K0.4)Fe2As2`. Resolve variables and oxygen deficiencies first.
- For `gnn`, `fusion` and `all` supply `structure`. Use a single structure per CIF or a POSCAR, CONTCAR or `.vasp` file with element symbols. The loader derives the composition from site occupancies. When a formula is also present it must have the same elements and match each atomic fraction within `1e-4`.
- Use at least three distinct groups. Run directories and prediction files must be new. The code reads features into memory before training.

```bash
python -m tcfusion train --model mlp --data data/formulas_train.csv --out runs/chem
python -m tcfusion train --model gnn --data data/crystals.csv --out runs/graph
python -m tcfusion train --model fusion --data data/crystals.csv --out runs/joint
python -m tcfusion train --model all --split-by system --data data/crystals.csv --out runs/comparison
```

The default device is CPU. Pass `--device cuda` with a CUDA-enabled PyTorch installation. Reduce `--batch-size` for large structures. Supply multiple checkpoints of one model type to average their estimates **in kelvin**. Different model types produce separate columns.

## Evaluate a run

`--model all` uses one split for all three models. By default, samples with the same elemental ratios stay together, including polymorphs. `--split-by system` groups all stoichiometries with the same set of elements. Approximately 80%, 10% and 10% of groups go to training, validation and testing. Group sizes can vary. The seed defaults to 2023.

| Output | Purpose |
| --- | --- |
| `split.csv` | Audit which IDs and formulas went into each partition |
| `metrics.json` | Run settings, versions, counts, training-median baseline and test MAE, RMSE and R² per model |
| `<model>/history.csv` | Training loss and validation MAE for each epoch |
| `<model>/model.npz` | Numeric weights selected by the lowest validation MAE |
| `<model>/test.csv` | Held-out labels and predictions in the original units |

**Interpretation.** A model fitted only to positive temperatures estimates Tc conditional on those samples. It cannot determine whether a material superconducts. Keep unknown labels missing. A lower detection bound or untested sample should not be encoded as 0 K. Pressure, synthesis conditions and the choice of transition criterion are absent from the input. Check their consistency, the structure-to-label match and related families across splits before drawing conclusions.

## Test the implementation

```bash
python -m unittest discover -s tests -v
```

The suite checks periodic images, vacancies, mixed occupancy, supercell replication, formula scaling, group separation, gradient flow through both encoders, checkpoint loading and CLI prediction. See [the model specification](docs/models.md) for the feature ordering and training objective.
