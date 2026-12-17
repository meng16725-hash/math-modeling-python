"""多项式拟合示例：观察欠拟合 / 合适 / 过拟合，并画出阶数与误差的关系。

只用 NumPy + Matplotlib，不依赖 sklearn（避开编译扩展兼容问题）。
核心：自己构造范德蒙德矩阵，用最小二乘求解，再对比不同阶数的泛化能力。
"""

import numpy as np
import matplotlib.pyplot as plt


def vander(x, degree):
    """手写范德蒙德矩阵：每行 [1, x, x^2, ..., x^degree]。"""
    x = np.asarray(x)
    return np.vstack([x ** k for k in range(degree + 1)]).T


def polyfit_lstsq(x, y, degree):
    """最小二乘解多项式系数，返回与 np.polyfit 一致的顺序（高次在前）。"""
    v = vander(x, degree)
    coeffs_asc, *_ = np.linalg.lstsq(v, y, rcond=None)
    return coeffs_asc[::-1]


def predict(coeffs_desc, x):
    """按 polyfit 顺序（高次在前）计算预测值。"""
    return np.polyval(coeffs_desc, x)


def mse(y_true, y_pred):
    """均方误差。"""
    return np.mean((y_true - y_pred) ** 2)


def main():
    rng = np.random.default_rng(42)

    def f(x):
        return 0.8 * x**3 - 1.5 * x**2 + 0.5 * x + 2.0

    # 训练集：30 个带噪声样本；测试集：覆盖整个区间的独立样本
    x_train = rng.uniform(-2, 3, 30)
    y_train = f(x_train) + rng.normal(0, 1.0, x_train.shape)
    x_test = np.linspace(-2, 3, 200)
    y_test = f(x_test) + rng.normal(0, 1.0, x_test.shape)

    # 三个代表性阶数：欠拟合 / 合适 / 过拟合
    degrees = [1, 3, 12]
    titles = ["Underfit (degree=1)", "Good fit (degree=3)", "Overfit (degree=12)"]
    xx = np.linspace(-2, 3, 400)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, d, title in zip(axes, degrees, titles):
        c = polyfit_lstsq(x_train, y_train, d)
        tr, te = mse(y_train, predict(c, x_train)), mse(y_test, predict(c, x_test))
        ax.scatter(x_train, y_train, s=22, alpha=0.75, label="train samples")
        ax.plot(xx, f(xx), "g--", lw=2, label="true function")
        ax.plot(xx, predict(c, xx), "r-", lw=2, label="fitted")
        ax.set_title(f"{title}\ntrain MSE={tr:.3f}  test MSE={te:.3f}", fontsize=10)
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("y")
    fig.suptitle("Polynomial Fitting: Underfit / Good Fit / Overfit", fontsize=14)
    fig.tight_layout()
    fig.savefig("examples/polynomial_fit_result.png", dpi=120)
    plt.close(fig)

    # 阶数 1~15，训练 / 测试误差随阶数变化
    train_err, test_err = [], []
    for d in range(1, 16):
        c = polyfit_lstsq(x_train, y_train, d)
        train_err.append(mse(y_train, predict(c, x_train)))
        test_err.append(mse(y_test, predict(c, x_test)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, 16), train_err, "o-", label="train MSE")
    ax.plot(range(1, 16), test_err, "s-", label="test MSE")
    ax.set_xlabel("polynomial degree")
    ax.set_ylabel("MSE")
    ax.set_title("Bias-Variance Tradeoff: Error vs Polynomial Degree")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("examples/polynomial_error_curve.png", dpi=120)
    plt.close(fig)

    # 控制台输出
    print("=== 多项式拟合：三个代表性阶数 ===")
    for d in degrees:
        c = polyfit_lstsq(x_train, y_train, d)
        print(f"degree={d:2d}  train MSE={mse(y_train, predict(c, x_train)):8.4f}  "
              f"test MSE={mse(y_test, predict(c, x_test)):8.4f}")
    print("\n=== 阶数扫描 (1~15) 测试 MSE ===")
    for d, e in zip(range(1, 16), test_err):
        print(f"degree={d:2d}  test MSE={e:8.4f}")
    best = int(np.argmin(test_err)) + 1
    print(f"\n最优阶数（测试误差最小）: {best}")
    print("结果图: examples/polynomial_fit_result.png, examples/polynomial_error_curve.png")


if __name__ == "__main__":
    main()
