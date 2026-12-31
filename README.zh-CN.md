# TcFusion · 超导转变温度预测

[English](README.md) · [模型与特征定义](docs/models.md) · [合成示例生成器](examples/make_demo.py)

给定同一种化学配比，晶体结构改变时，模型能否给出不同的 Tc？TcFusion 提供三套可独立训练的 PyTorch 回归模型。使用 `--model all` 可以在同一批样本、同一份数据划分上比较三者。温度单位为 K。

| 模型 | 预测时需要 | 模型结构 | 参数量 |
| --- | --- | --- | ---: |
| `gnn` 晶体图网络 | 晶体结构 | 143 维节点特征、两层周期图卷积、占位加权池化 | 19,313 |
| `mlp` 成分网络 | 化学式 | 248 维描述符，经 96 维隐层压缩为 48 维 | 31,761 |
| `fusion` 双分支融合 | 晶体结构，可选填化学式交叉核对 | 两个 48 维向量拼接后共同回归，两个分支一起更新 | 50,945 |

双分支模型从头联合训练，有独立的模型权重。`gnn` 仍然使用每个晶格位点的元素种类和占位信息。比较 `gnn` 和 `fusion` 可以检验加入整体成分描述符的效果。

## 运行合成示例

推荐在 Python 3.12 虚拟环境中打开项目根目录，依次执行以下命令。

```bash
python -m pip install -e .
python examples/make_demo.py demo
python -m tcfusion train --data demo/train.csv --model all --epochs 12 --batch-size 8 --out runs/demo
python -m tcfusion predict --data demo/query.csv --weights runs/demo/gnn/model.npz runs/demo/mlp/model.npz runs/demo/fusion/model.npz --out runs/demo/predictions.csv
```

打开 `runs/demo/predictions.csv`，对照 `synthetic_09` 和 `synthetic_10` 两行。这两个示例的化学式都是 LiF，晶格不同。成分模型接收完全相同的特征，另外两个模型可以利用结构差别。仅有化学式时，单独调用 MLP 即可。

```bash
python -m tcfusion predict --data demo/formulas.csv --weights runs/demo/mlp/model.npz --out runs/demo/formulas.csv
```

**示例中的 32 个晶体和标签只用于演示程序。** 标签由原子序数和体积按人为设定的公式生成，查询表也复用了示例训练表中的行。不能将示例输出用作实验预测或模型精度依据。仓库不包含实测数据或预训练权重。

## 替换成自己的数据

训练表采用 UTF-8 编码 CSV，结构路径相对于 CSV 文件所在目录。下表摘自合成示例。

```csv
id,formula,structure,tc_k
synthetic_01,Al,cifs/synthetic_01.cif,12.636
synthetic_09,LiF,cifs/synthetic_09.cif,24.0
```

- 每一行的 `id` 必须唯一。训练时 `tc_k` 必须是有限的非负数。预测时可以省略该列。
- 单独训练 `mlp` 只需要 `id,formula,tc_k`。化学式支持括号、小数和数字下标，例如 `(Ba0.6K0.4)Fe2As2`。先把 x、δ 等变量换成实际数值。
- `gnn`、`fusion` 和 `all` 需要 `structure`。支持单结构 CIF、标有元素名的 POSCAR、CONTCAR 和 `.vasp`。程序按占位数推导化学式。若同时填写 `formula`，元素集合必须一致，每种元素的原子分数之差不能超过 `1e-4`。
- 每次训练请选择新的输出目录，预测请选择新文件名，避免覆盖已有结果。特征会预先读入内存。

```bash
python -m tcfusion train --model mlp --data data/formulas_train.csv --out runs/chem
python -m tcfusion train --model gnn --data data/crystals.csv --out runs/graph
python -m tcfusion train --model fusion --data data/crystals.csv --out runs/joint
python -m tcfusion train --model all --split-by system --data data/crystals.csv --out runs/comparison
```

默认使用 CPU、60 个训练轮次、批大小 192、随机种子 2023。安装支持 CUDA 的 PyTorch 后可加 `--device cuda`。大晶胞可调小 `--batch-size`。预测时传入同一架构的多份权重，会先把每次预测还原为 K 再取平均。不同架构分别输出一列。

## 评估与复核

默认按归一化配比分组，同配比的多晶型放进同一个子集。`--split-by system` 则将元素集合相同的所有配比放进同一组。至少需要 3 组，按组数约 80%、10%、10% 划分训练、验证、测试集。不同组大小不同，实际样本比例可能偏离上述比例。

| 结果文件 | 用途 |
| --- | --- |
| `split.csv` | 核查各条样本的归属 |
| `metrics.json` | 查看配置、版本、样本数、训练集中位数基线及各模型的测试 MAE、RMSE、R² |
| `<模型>/history.csv` | 查看训练损失和验证集 MAE 随轮次的变化 |
| `<模型>/model.npz` | 保存验证集 MAE 最低的模型参数 |
| `<模型>/test.csv` | 逐行对照测试集标签和预测结果 |

如果只使用正 Tc 样本训练，模型回答的是这类样本的温度估计问题，无法据此判定未知材料是否超导。请勿将缺失标签、未测试样品或受测量下限限制的记录直接填成 0 K。模型没有显式输入压力、合成条件和转变判据，使用前需核对条件、结构与标签是否对应，并检查不同数据子集之间是否存在相近材料家族。

运行全部测试可用 `python -m unittest discover -s tests -v`。
