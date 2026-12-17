# math-modeling-python

Python 数学建模学习与实践仓库。整理常用库、算法模型、示例脚本与数据集，随学随记、开箱即用。

## 环境配置

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 目录结构

```
math-modeling-python/
├── README.md
├── requirements.txt
├── .gitignore
├── examples/                  # 可直接运行的示例脚本
│   ├── least_squares.py       # 最小二乘拟合
│   ├── interpolation.py       # 插值：拉格朗日 vs 三次样条
│   ├── runge_phenomenon.py    # 龙格现象：等距 vs 切比雪夫节点
│   ├── clustering.py          # 聚类：K-means
│   ├── interpolation_result.png   # 插值示例输出图
│   ├── clustering_result.png     # 聚类示例输出图
│   ├── runge_comparison.png      # 龙格现象对比图
│   └── runge_error_curve.png     # 龙格现象误差曲线
├── models/                    # 模型实现（拟合、优化、预测、评价等）
│   └── __init__.py
├── data/                      # 数据集
│   └── .gitkeep
└── utils/                     # 通用工具函数
    └── __init__.py
```

## 常用库

| 库 | 用途 |
| --- | --- |
| NumPy | 数值计算、矩阵运算 |
| SciPy | 优化、插值、统计、信号处理 |
| Pandas | 数据清洗与表格分析 |
| Matplotlib | 绘图与可视化 |
| SymPy | 符号数学、公式推导 |
| scikit-learn | 机器学习建模 |

## 快速开始

运行示例（在仓库根目录执行）：

```bash
python examples/least_squares.py       # 最小二乘拟合
python examples/interpolation.py       # 插值：拉格朗日 vs 三次样条
python examples/runge_phenomenon.py    # 龙格现象：等距 vs 切比雪夫节点
python examples/clustering.py          # 聚类：K-means
```

每个示例会在 `examples/` 下生成对应的结果图（`*_result.png` 或 `runge_*.png`）。

## 学习路线

1. 数据处理：NumPy / Pandas
2. 可视化：Matplotlib
3. 经典算法：插值、拟合、优化（SciPy）
4. 统计分析：回归、假设检验
5. 机器学习建模：scikit-learn
6. 综合：论文写作与模型评价

## License

暂无。
