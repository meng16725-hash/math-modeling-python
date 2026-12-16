"""最小二乘拟合示例：用 NumPy 拟合一条直线。"""

import numpy as np
import matplotlib.pyplot as plt


def fit_line(x, y):
    """用最小二乘法拟合 y = k*x + b，返回 (k, b)。"""
    a = np.vstack([x, np.ones_like(x)]).T
    k, b = np.linalg.lstsq(a, y, rcond=None)[0]
    return k, b


def main():
    # 构造带噪声的样本数据
    np.random.seed(0)
    x = np.linspace(0, 10, 50)
    y = 2.5 * x + 1.2 + np.random.normal(0, 1.5, size=x.shape)

    k, b = fit_line(x, y)
    print(f"拟合结果：y = {k:.3f}x + {b:.3f}")

    plt.scatter(x, y, label="samples")
    plt.plot(x, k * x + b, color="red", label="fitted line")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
