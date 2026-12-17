"""梯度下降示例：可视化学习率对收敛的影响，并用 GD 求解线性回归。

只用 NumPy + Matplotlib，梯度与迭代过程全部手写，不依赖 sklearn。
"""

import numpy as np
import matplotlib.pyplot as plt


def f_quad(x, y):
    """二次碗形函数 f(x,y) = x^2 + 4y^2，唯一最小值在 (0, 0)。"""
    return x**2 + 4 * y**2


def grad_quad(x, y):
    """f 的梯度：[2x, 8y]。Hessian 最大特征值 8，故学习率需 < 2/8 = 0.25。"""
    return np.array([2 * x, 8 * y])


def gd_quad(lr, start, n_iter=40):
    """在二维二次函数上跑梯度下降，返回每步坐标与函数值。"""
    p = np.array(start, dtype=float)
    path = [p.copy()]
    vals = [f_quad(p[0], p[1])]
    for _ in range(n_iter):
        p = p - lr * grad_quad(p[0], p[1])
        path.append(p.copy())
        vals.append(f_quad(p[0], p[1]))
    return np.array(path), np.array(vals)


def main():
    rng = np.random.default_rng(0)

    # ---------- 场景一：学习率对收敛的影响 ----------
    start = (-3.0, 3.0)
    rates = [(0.01, "lr=0.01 (slow)"), (0.10, "lr=0.10 (good)"), (0.24, "lr=0.24 (oscillate)")]
    colors = ["#4c72b0", "#55a868", "#c44e52"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    xs = np.linspace(-3.5, 3.5, 200)
    ys = np.linspace(-3.5, 3.5, 200)
    X, Y = np.meshgrid(xs, ys)
    ax.contour(X, Y, f_quad(X, Y), levels=12, cmap="gray", alpha=0.6)
    for (lr, label), color in zip(rates, colors):
        path, _ = gd_quad(lr, start)
        ax.plot(path[:, 0], path[:, 1], "o-", color=color, ms=3, label=label)
    ax.plot(0, 0, "r*", ms=14, label="optimum (0,0)")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Gradient Descent Paths on f=x²+4y²")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for (lr, label), color in zip(rates, colors):
        _, vals = gd_quad(lr, start)
        ax.plot(vals, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("f(x,y) (log scale)")
    ax.set_title("Convergence Speed by Learning Rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("examples/gradient_descent_paths.png", dpi=120)
    plt.close(fig)

    print("=== 场景一：学习率对收敛的影响 ===")
    for lr, label in rates:
        path, vals = gd_quad(lr, start)
        print(f"{label:>22}: 最终位置=({path[-1, 0]:+.5f}, {path[-1, 1]:+.5f}), "
              f"f={vals[-1]:.6f}")

    # ---------- 场景二：梯度下降求解线性回归 ----------
    n, dim = 200, 3
    x_raw = rng.normal(0, 1, (n, dim))
    x = np.hstack([np.ones((n, 1)), x_raw])
    w_true = np.array([3.0, 2.5, -1.5, 1.0])
    y = x @ w_true + rng.normal(0, 0.5, n)

    def loss(w):
        return np.mean((x @ w - y) ** 2)

    def grad_loss(w):
        return (2 / n) * x.T @ (x @ w - y)

    # 梯度下降求解（学习率要小于 1/L，L≈2*最大奇异值²/n，这里取经验值 0.1）
    w = np.zeros(x.shape[1])
    lr = 0.12
    hist = [loss(w)]
    for _ in range(400):
        w = w - lr * grad_loss(w)
        hist.append(loss(w))

    # 正规方程闭式解作为参照
    w_closed = np.linalg.solve(x.T @ x, x.T @ y)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(hist, color="#4c72b0", lw=2)
    axes[0].axhline(loss(w_closed), color="r", ls="--", label=f"closed-form ({loss(w_closed):.4f})")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("MSE loss")
    axes[0].set_title("Gradient Descent on Linear Regression")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    pos = np.arange(x.shape[1])
    labels = ["bias", "f1", "f2", "f3"]
    wd = 0.27
    axes[1].bar(pos - wd, w_true, wd, label="true", color="#4c72b0")
    axes[1].bar(pos, w, wd, label="GD", color="#55a868")
    axes[1].bar(pos + wd, w_closed, wd, label="closed-form", color="#c44e52")
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Coefficient Recovery")
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("examples/gradient_descent_regression.png", dpi=120)
    plt.close(fig)

    print("\n=== 场景二：梯度下降求解线性回归 ===")
    print(f"GD 400 步: loss={loss(w):.4f}  (闭式解 loss={loss(w_closed):.4f})")
    print(f"{'':>12} {'bias':>9} {'f1':>9} {'f2':>9} {'f3':>9}")
    for name, vec in [("true", w_true), ("GD", w), ("closed-form", w_closed)]:
        print(f"{name:>12} " + " ".join(f"{v:9.4f}" for v in vec))
    print("\n结果图: examples/gradient_descent_paths.png, examples/gradient_descent_regression.png")


if __name__ == "__main__":
    main()
