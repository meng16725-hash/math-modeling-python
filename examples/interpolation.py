"""插值示例：拉格朗日插值（手写）与三次样条插值（SciPy）对比。

对 sin(x) 在少量采样点上做插值，并与真值比较误差。
"""

import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt


def lagrange_interpolate(x_samples, y_samples, x_query):
    """拉格朗日插值：对 x_query 中每个点计算插值结果。"""
    result = np.zeros_like(x_query, dtype=float)
    n = len(x_samples)
    for i in range(n):
        # 构造第 i 个基函数 L_i(x)
        basis = np.ones_like(x_query, dtype=float)
        for j in range(n):
            if i != j:
                basis *= (x_query - x_samples[j]) / (x_samples[i] - x_samples[j])
        result += y_samples[i] * basis
    return result


def main():
    # 在 [0, 2π] 上取 8 个采样点
    x_samples = np.linspace(0, 2 * np.pi, 8)
    y_samples = np.sin(x_samples)

    # 密集网格作为待插值点
    x_query = np.linspace(0, 2 * np.pi, 200)
    y_true = np.sin(x_query)

    # 两种插值
    y_lag = lagrange_interpolate(x_samples, y_samples, x_query)
    cs = CubicSpline(x_samples, y_samples)
    y_spline = cs(x_query)

    # 误差统计
    def mae(y_hat):
        return np.mean(np.abs(y_hat - y_true))

    print(f"采样点数：{len(x_samples)}")
    print(f"拉格朗日插值 平均绝对误差：{mae(y_lag):.6f}")
    print(f"三次样条插值 平均绝对误差：{mae(y_spline):.6f}")

    # 绘图
    plt.figure(figsize=(9, 5))
    plt.plot(x_query, y_true, "k--", label="true sin(x)")
    plt.scatter(x_samples, y_samples, c="black", zorder=5, label="samples")
    plt.plot(x_query, y_lag, label="Lagrange")
    plt.plot(x_query, y_spline, label="CubicSpline")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Interpolation: Lagrange vs CubicSpline")
    plt.legend()
    plt.tight_layout()
    plt.savefig("examples/interpolation_result.png", dpi=120)
    print("图像已保存：examples/interpolation_result.png")


if __name__ == "__main__":
    main()
