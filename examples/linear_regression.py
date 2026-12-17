"""多元线性回归：手写正规方程 + SciPy lstsq + 岭回归对比。

只用 NumPy + SciPy + Matplotlib，不依赖 sklearn（避开编译扩展兼容问题）。
场景一：正常数据，对比两种解法恢复真实系数。
场景二：强共线性小样本，展示岭回归如何抑制过拟合（偏差-方差权衡）。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lstsq as sp_lstsq


def add_intercept(x):
    """在最左侧拼一列 1 作为截距项。"""
    return np.hstack([np.ones((x.shape[0], 1)), x])


def normal_equation(x, y):
    """正规方程闭式解 beta = (X^T X)^-1 X^T y，用 solve 比求逆更稳定。"""
    return np.linalg.solve(x.T @ x, x.T @ y)


def ridge(x, y, lam):
    """岭回归 beta = (X^T X + lam*I)^-1 X^T y，截距项不加正则。"""
    p = x.shape[1]
    reg = lam * np.eye(p)
    reg[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def standardize(x):
    """按列标准化（减均值、除标准差），返回标准化数据与均值、标准差。"""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, mu, sd


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def r2(y_true, y_pred):
    return 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)


def main():
    rng = np.random.default_rng(7)
    beta_true = np.array([3.5, -2.0, 1.5, 0.8])  # 截距 + 3 个特征

    # ---------- 场景一：正常数据，恢复真实系数 ----------
    n = 200
    x_raw = rng.normal(0, 1, (n, 3))
    x1 = add_intercept(x_raw)
    y1 = x1 @ beta_true + rng.normal(0, 0.5, n)

    beta_ne = normal_equation(x1, y1)
    beta_ls, *_ = sp_lstsq(x1, y1)
    yhat_ne = x1 @ beta_ne

    print("=== 场景一：多元线性回归（真实系数 vs 两种解法）===")
    print(f"{'':>10} {'intercept':>10} {'f1':>10} {'f2':>10} {'f3':>10}")
    for name, b in [("true", beta_true), ("normal-eq", beta_ne), ("scipy-lstsq", beta_ls)]:
        print(f"{name:>10} " + " ".join(f"{v:10.4f}" for v in b))
    print(f"\nnormal-eq : MSE={mse(y1, yhat_ne):.4f}  R2={r2(y1, yhat_ne):.4f}")
    print(f"scipy-lstq: MSE={mse(y1, x1 @ beta_ls):.4f}  R2={r2(y1, x1 @ beta_ls):.4f}")

    # ---------- 场景二：强共线性小样本，岭回归 ----------
    m = 25
    a = rng.normal(0, 1, m)
    x2_raw = np.column_stack([a, a + rng.normal(0, 0.01, m), rng.normal(0, 1, m)])
    x2_s, _, _ = standardize(x2_raw)
    x2 = add_intercept(x2_s)
    # f1 与 f2 高度相关且系数符号相反：OLS 会把两个系数撑得很大来互相抵消，方差爆炸
    beta_std = np.array([1.0, 4.0, -3.0, 0.5])
    y2 = x2 @ beta_std + rng.normal(0, 2.0, m)

    idx = rng.permutation(m)
    tr, te = idx[:15], idx[15:]
    x2_tr, y2_tr = x2[tr], y2[tr]
    x2_te, y2_te = x2[te], y2[te]

    beta_ols = normal_equation(x2_tr, y2_tr)
    ols_te = mse(y2_te, x2_te @ beta_ols)

    lambdas = np.logspace(-3, 3, 60)
    test_err = [mse(y2_te, x2_te @ ridge(x2_tr, y2_tr, lam)) for lam in lambdas]
    best_i = int(np.argmin(test_err))
    print("\n=== 场景二：强共线性下 岭回归 vs OLS ===")
    print(f"OLS 测试 MSE={ols_te:.4f}, 系数范数={np.linalg.norm(beta_ols[1:]):.3f}")
    print(f"最优 lambda={lambdas[best_i]:.3f}, 测试 MSE={test_err[best_i]:.4f}, "
          f"系数范数={np.linalg.norm(ridge(x2_tr, y2_tr, lambdas[best_i])[1:]):.3f}")

    # ---------- 可视化：三子图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # (1) 系数恢复对比
    w = 0.27
    labels = ["intercept", "f1", "f2", "f3"]
    pos = np.arange(4)
    axes[0].bar(pos - w, beta_true, w, label="true", color="#4c72b0")
    axes[0].bar(pos, beta_ne, w, label="normal-eq", color="#55a868")
    axes[0].bar(pos + w, beta_ls, w, label="scipy-lstsq", color="#c44e52")
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(labels)
    axes[0].set_title("Scenario 1: Coefficient Recovery")
    axes[0].grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)

    # (2) 预测值 vs 真实值
    axes[1].scatter(y1, yhat_ne, s=18, alpha=0.6)
    lims = [min(y1.min(), yhat_ne.min()), max(y1.max(), yhat_ne.max())]
    axes[1].plot(lims, lims, "r--", lw=1.5)
    axes[1].set_xlabel("true y")
    axes[1].set_ylabel("predicted y")
    axes[1].set_title(f"Scenario 1: Pred vs True (R2={r2(y1, yhat_ne):.3f})")
    axes[1].grid(alpha=0.3)

    # (3) 岭回归 lambda 曲线
    axes[2].axhline(ols_te, color="r", ls="--", lw=1.5, label=f"OLS ({ols_te:.3f})")
    axes[2].plot(lambdas, test_err, "b-", lw=2, label="Ridge test MSE")
    axes[2].axvline(lambdas[best_i], color="g", ls=":", lw=1.5, label=f"best lambda={lambdas[best_i]:.2f}")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("lambda (log scale)")
    axes[2].set_ylabel("test MSE")
    axes[2].set_title("Scenario 2: Ridge Regularization")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle("Linear Regression: Normal Equation / lstsq / Ridge", fontsize=14)
    fig.tight_layout()
    fig.savefig("examples/linear_regression_result.png", dpi=120)
    plt.close(fig)

    print("\n结果图: examples/linear_regression_result.png")


if __name__ == "__main__":
    main()
