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
├── examples/                     # 可直接运行的示例脚本
│   ├── least_squares.py          # 最小二乘拟合
│   ├── interpolation.py          # 插值：拉格朗日 vs 三次样条
│   ├── runge_phenomenon.py       # 龙格现象：等距 vs 切比雪夫节点
│   ├── clustering.py             # 聚类：K-means
│   ├── polynomial_fit.py         # 多项式拟合：欠拟合 / 合适 / 过拟合
│   ├── linear_regression.py      # 多元线性回归：正规方程 + 岭回归
│   ├── gradient_descent.py       # 梯度下降：学习率影响 + 回归求解
│   ├── genetic_algorithm.py      # 遗传算法：Rastrigin 最小化
│   ├── regression_diagnostics.py # 回归诊断：残差分析 + 异方差/正态性检验
│   ├── hypothesis_testing.py     # 假设检验：t / 卡方 / 正态性检验
│   ├── interpolation_result.png     # 插值示例输出图
│   ├── clustering_result.png        # 聚类示例输出图
│   ├── runge_comparison.png         # 龙格现象对比图
│   ├── runge_error_curve.png        # 龙格现象误差曲线
│   ├── polynomial_fit_result.png    # 多项式拟合曲线对比
│   ├── polynomial_error_curve.png   # 阶数-误差曲线
│   ├── linear_regression_result.png # 回归结果图
│   ├── gradient_descent_paths.png   # 梯度下降路径与学习率对比
│   ├── gradient_descent_regression.png # GD 求解线性回归
│   ├── genetic_algorithm_convergence.png # GA vs 随机搜索收敛曲线
│   ├── genetic_algorithm_population.png  # GA 种群收敛分布图
│   ├── regression_diagnostics.png   # 回归诊断四合一图
│   └── hypothesis_testing.png       # 假设检验四合一图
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
python examples/polynomial_fit.py      # 多项式拟合：欠拟合 / 合适 / 过拟合
python examples/linear_regression.py   # 多元线性回归：正规方程 + 岭回归
python examples/gradient_descent.py    # 梯度下降：学习率影响 + 回归求解
python examples/genetic_algorithm.py   # 遗传算法：Rastrigin 函数最小化
python examples/regression_diagnostics.py  # 回归诊断：残差分析 + 异方差检验
python examples/hypothesis_testing.py      # 假设检验：t / 卡方 / 正态性检验
```

每个示例会在 `examples/` 下生成对应的结果图。

## 学习路线

1. 数据处理：NumPy / Pandas
2. 可视化：Matplotlib
3. 经典算法：插值、拟合、优化（SciPy）
4. 统计分析：回归、假设检验
5. 机器学习建模：scikit-learn
6. 综合：论文写作与模型评价

## License

暂无。
