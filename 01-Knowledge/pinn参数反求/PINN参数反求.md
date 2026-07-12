# PINN参数反求技术

## 1. PINN

Physical-informed Neural Networks(PINN)，利用物理场中的一些观测数据点$[u(x_1),u(x_2),u(x_3),...,u(x_n)]$，其中`u`为某个物理量、`x`为位置坐标信息，通过机器学习模型构建场函数$u(x)$。

<div style="text-align: center;">
  <img src="assets/1.png" width="600">
</div>

**pinn中常见的术语**：  

| 简称  | 全称                             | 中文    | 在 PINN 里实际指什么           |
| --- | ------------------------------ | ----- | ----------------------- |
| PDE | Partial Differential Equation  | 偏微分方程 | 含有多个独立变量（通常是时间+空间）的物理方程 |
| ODE | Ordinary Differential Equation | 常微分方程 | 只含有单个独立变量（通常只是时间）的物理方程  |

## 2. PINN用于材料参数反求的原理

*反求效果：首先，在结构体上采样一些的位置点，观测到这些点上的位移响应；然后，利用这些数据点来训练PINN网络；最终，得到材料参数或者参数场函数。*

### **方式 A：材料参数 = 网络的可训练参数（标量或有限个）**

适用于材料参数是常数或少量参数，例如 $E$、$\nu$、$k$、$\rho$ 或源项常数等。

做法：

* 定义网络 ${u_\theta(x)}$ 表示位移场，$\theta$是网络训练参数；
* 把材料参数 $p$ 当作 **独立可训练变量**（不是网络输入，不是网络输出）；
* PDE 残差依赖 $u_\theta$ 和 $p$；

优化目标：
$$
\min_{\theta, p}
\left[ | \mathcal{N}(u_\theta, p) |^2 + |u_\theta - u^{obs}|^2 + \text{BC/IC} \right]
$$

训练后：

* $u_\theta(x)$ → 位移场
* $p$ → 反演出的材料参数

✦ 这是最稳定、最常用的方式。

---

### **方式 B：材料参数场 = 另一个神经网络（Parameter-Net）**

适用于**空间分布材料参数反演**，比如
$ E(x) 、 k(x) 、c(x) 、 \sigma(x) $  的场分布。

典型结构：

* 网络 1：位移场网络 $u_\theta(x)$
* 网络 2：材料场网络 $p_\phi(x)$

PINN 的 PDE 残差变成：

$$
\mathcal{N}(u_\theta(x), p_\phi(x)) \approx 0
$$

优化：

$$
\min_{\theta, \phi}
\left[ | \mathcal{N}(u_\theta, p_\phi)|^2

+ |u_\theta - u^{obs}|^2
+ \text{BC/IC} \right]
$$

训练后：

* $u_\theta(x)$：位移场
* $p_\phi(x)$：材料参数场

* $x$ 是空间坐标
* 两个网络分别输出位移场与材料参数场
* PDE 残差让二者在物理上耦合
* 数据损失让结果符合观测



