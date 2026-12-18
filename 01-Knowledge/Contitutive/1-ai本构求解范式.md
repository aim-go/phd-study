## 概述

整个研究方向划分为两大类：

1. **Model-free / Data-driven Computational Mechanics（无显式本构模型的数据驱动计算力学）**
2. **Machine Learning-based Constitutive Modeling（基于机器学习的本构模型构建）**
3. **Constitutive Model Discovery（本构模型自发现）**

```mermaid
flowchart LR
    A[Data-driven Mechanics] --> B1[Model-free DDCM]
    A --> B2[ML-based Modeling]
    A --> B3[Model Discovery]


    style A fill:#e3f2fd,stroke:#1976d2
```
---
## 一、第一类：Model-free Data-driven Computational Mechanics

代表论文

- Kirchdoerfer & Ortiz, 2016, _Data-driven computational mechanics_, Computer Methods in Applied Mechanics and Engineering.

**1. 核心思想**

传统有限元计算中，材料本构关系通常写成：

$$
\boldsymbol{\sigma}=\mathcal{F}(\boldsymbol{\varepsilon})
$$

例如弹塑性模型：

$$
\boldsymbol{\sigma}_{n+1} =\mathcal{F}(\boldsymbol{\varepsilon}_{n+1}, \boldsymbol{\alpha}_n) 
$$

这里需要提前建立一个明确的本构函数 $\mathcal{F}$。

而 Data-Driven Computational Mechanics 的思路是：

不再事先建立一个显式的应力-应变函数，而是直接采集材料的应变-应力数据：

$$
D=\left\{ (\boldsymbol{\varepsilon}_i,\boldsymbol{\sigma}_i) \right\}_{i=1}^{N}
$$

然后在有限元求解过程中，直接从这些离散数据中寻找满足力学平衡和运动学协调条件的材料状态。

它的计算本质可以理解为：

- FEM 提供力学平衡约束。
- 数据集提供材料行为约束。
- 通过优化求解，使计算状态尽可能接近材料实验数据。

也就是说，**不需要先训练一个神经网络来拟合应力-应变关系。**

**2. 这类方法的特点**

- 不需要预先假定传统的本构函数形式。
- 直接使用离散的实验材料数据。
- 将材料数据与 FEM 的平衡方程、协调条件结合。
- 本质上属于优化问题，而不是传统意义上的本构函数拟合问题。

它的一个重要优势是避免了人为选择本构模型形式带来的模型偏差。

但也存在一些问题，例如材料数据覆盖范围不足、数据维度较高，以及计算过程中需要处理数据匹配和优化问题。

---
## 二、第二类：Machine Learning-based Constitutive Modeling

**通过机器学习或深度学习，从材料数据中学习一个能够描述材料力学行为的本构映射关系。**

$$
\boldsymbol{\sigma} =f_{\theta}(\boldsymbol{\varepsilon})
$$

这里的 $f_\theta$ 可以是：

- Artificial Neural Networks（ANN）
- Deep Neural Networks（DNN）
- Recurrent Neural Networks（RNN）
- LSTM
- Transformer
- Gaussian Process（GP）
- Variational Autoencoder（VAE）等相关模型。

**1. 核心思想**

假设我们通过实验或数值模拟获得大量材料数据：
$$
D=\left\{ (\boldsymbol{\varepsilon}_i, \boldsymbol{\sigma}_i) \right\}_{i=1}^{N} 
$$

然后通过训练神经网络，得到：

$$
\boldsymbol{\sigma} =f_\theta(\boldsymbol{\varepsilon})
$$

训练完成之后，就得到了一个可以代替传统本构方程的机器学习模型。

在 FEM 中，每个积分点需要计算应力时，就调用这个机器学习模型。

因此，这条路线可以理解为：

$$
\boxed{ \text{Material Data} \rightarrow \text{ML Training} \rightarrow \text{Constitutive Model} \rightarrow \text{FEM} }
$$
注意到，对于金属弹塑性材料：


$$
\boldsymbol{\sigma}_{n+1} \neq f(\boldsymbol{\varepsilon}_{n+1}) 
$$

这是因为塑性材料具有路径依赖性（Path-dependence）。当前应力不仅与当前应变有关，还与之前的加载历史、塑性应变、硬化状态等有关。

因此，更合理的机器学习本构表达应该是：

$$
\boldsymbol{\sigma}_{n+1} =f_\theta( \boldsymbol{\varepsilon}_{n+1}, \boldsymbol{z}_n ) 
$$

其中 $z_n$ 是内部状态变量，可以由传统塑性理论定义，也可以通过机器学习进行隐变量表达。

在该框架下，根据不同类型的材料本构理论，进一步细分建模方法：

**2.1 基于历史信息的机器学习本构模型**

$$
\boldsymbol{\sigma}_{n+1} =f_\theta( \boldsymbol{\varepsilon}_{n+1}, \boldsymbol{\varepsilon}_{n}, \boldsymbol{\sigma}_n,\ldots )
$$
典型方法：

- RNN
- LSTM
- GRU
- Transformer
- State-space Neural Networks

这类方法通过输入历史加载信息，学习材料的路径依赖行为。

对于循环加载、弹塑性、黏弹塑性等问题，这是一条非常重要的研究路线。

**2.2 基于自由能和热力学约束的机器学习本构模型**

这一类是我认为值得你重点关注的方向。

传统热力学框架中：

$$
\psi=\psi(\boldsymbol{F},\boldsymbol{\alpha})
$$

其中：

- $\psi$：自由能函数
- $\boldsymbol F$：变形梯度
- $\boldsymbol{\alpha}$：内部变量

机器学习可以不直接拟合应力，而是学习自由能函数：

$$
\psi_\theta= f_\theta(\boldsymbol F,\boldsymbol{\alpha})
$$

然后通过自由能对变形变量求导获得应力：

$$
\boldsymbol P= \frac{\partial \psi_\theta}{\partial \boldsymbol F}
$$

再通过耗散势或内部变量演化方程描述塑性演化。

这类方法包括：

- Thermodynamics-based Artificial Neural Networks（TANN）
- Physics-informed Constitutive Models
- Energy-based Neural Networks
- Thermodynamically Consistent Neural Networks

它的特点是：不是单纯追求应力预测误差最小，而是尝试让学习得到的本构模型满足热力学约束。

**2.3 基于隐变量的概率机器学习本构模型** ==🔴(有待研究开发)==

这就与你之前提出的研究想法联系起来了。

你之前提出：

$$
\psi(\boldsymbol F,\boldsymbol\alpha)
$$

能否将内部变量 $\boldsymbol\alpha$ 视为隐变量 $\boldsymbol z$，进而建立概率模型？

例如：

$$
p(\boldsymbol{\sigma},z \mid \boldsymbol F,\mathcal H)
$$

其中 $\mathcal H$ 表示加载历史。

可以进一步使用：

- Variational Autoencoder（VAE）
- Bayesian Neural Networks（BNN）
- Latent State-space Models
- Probabilistic Graphical Models

建立一个概率性的材料本构模型。

这类研究不只是学习应力-应变映射，还希望从数据中推断材料内部状态，并处理材料响应的不确定性。

需要注意：VAE、BNN 等只是建模工具，不能自动保证模型满足塑性力学和热力学约束，仍然需要在模型结构或训练过程中引入相应约束。

---

## 三、本构模型发现（Constitutive Model Discovery）

它既不是完全 Model-free，也不是简单地使用神经网络拟合应力-应变关系。

**1. 核心思想**

**利用机器学习从数据中自动发现本构方程的数学结构。**

例如，传统塑性理论中我们预先假设：

$$
f(\boldsymbol\sigma,\boldsymbol\alpha)=0 
$$

现在希望通过数据自动识别：

- 屈服函数的形式；
- 硬化规律；
- 自由能函数；
- 内部变量演化方程；
- 材料参数。

代表性方法包括：

- Sparse Regression / SINDy
- Symbolic Regression
- EUCLID（Efficient Unsupervised Constitutive Law Identification and Discovery）

这条路线特别有意思，因为它试图在传统物理本构模型和黑箱神经网络之间找到一个平衡点。

---

## 五、我建议你采用的完整研究分类

结合目前的研究文献，可以建立下面这个分类框架：

## AI-driven Constitutive Modeling

**I. Model-free Data-driven Computational Mechanics**

不显式构建本构函数，直接将材料数据引入计算框架。

- Data-driven Computational Mechanics
- Distance-minimizing DDCM
- Maximum-entropy DDCM
- Data-driven methods for inelasticity

**II. Data-driven Constitutive Modeling**

从数据中学习或发现材料本构关系。

**II-A. Machine Learning Surrogate Models**

- ANN / DNN
- RNN / LSTM / Transformer
- Gaussian Process

**II-B. Physics-informed / Thermodynamics-based Models**

- TANN
- Energy-based NN
- Thermodynamically consistent NN

**II-C. Probabilistic / Latent-variable Models**

- VAE
- Bayesian NN
- Latent State-space Models

**II-D. Constitutive Model Discovery**

- SINDy
- Symbolic Regression
- EUCLID

这个分类是一个便于研究和文献梳理的工作框架，并不是严格互斥的学术分类。例如，EUCLID 可以利用平衡方程和实验数据进行无监督识别；热力学约束也可以同时融入概率模型。

## 六、推荐你重点阅读的几篇综述和对比论文

我找到了几篇与你这个问题直接相关的文献。

(优先阅读)

**1. A review on data-driven constitutive laws for solids (2024)**

Fuhg et al.

这篇综述非常值得作为你的文献调研入口。它系统梳理了固体材料数据驱动本构模型，包括 Model-free、机器学习、路径依赖材料、可解释性和泛化问题。

阅读论文（arXiv）

---

(与你的分类直接对应)

**2. Data-driven computational mechanics: comparison of model-free and model-based methods in constitutive modeling (2024)**

Stöcker et al.

这篇论文直接对比了两条路线：

- Neural Network-based Constitutive Models
- Model-free Data-driven Computational Mechanics

几乎就是你刚才提出的分类框架，而且讨论了两种方法在 FEM 中的实际应用差异。

阅读论文（Springer）

---

**3. Neural Networks for Constitutive Modeling: From Universal Function Approximators to Advanced Models and the Integration of Physics (2023)**

主要关注神经网络本构模型的发展，以及如何将物理约束融入神经网络。

阅读论文（Springer）

---

**4. Unsupervised learning of history-dependent constitutive material laws with thermodynamically-consistent neural networks (2024)**

这篇论文研究了历史依赖材料本构的无监督学习，并将热力学一致性融入神经网络。

对你关心的弹塑性内部变量和热力学框架尤其有参考价值。

阅读论文（CMAME）

---

**5. Data-driven computational mechanics (2016)**

Kirchdoerfer & Ortiz.

第一类方法的经典奠基论文。

阅读论文（CMAME）

## 七、结合你的研究目标，我的建议

我认为你不应该把研究重点简单放在第一类和第二类谁更先进，而应该考虑两类方法的适用场景。

|对比维度|Model-free DDCM|ML-based 本构模型|
|---|---|---|
|本构函数|不需要显式建立|需要学习或发现|
|数据使用|直接进入求解|用于训练模型|
|计算方式|数据匹配与约束优化|模型前向计算|
|路径依赖|需要扩展状态数据描述|可通过历史输入或隐状态处理|
|热力学约束|可通过物理约束框架体现|可融入模型结构和训练|
|泛化能力|受数据覆盖范围影响|受训练数据和模型结构影响|
|FEM 集成|数据驱动求解框架|本构积分点调用模型|

**我个人更建议你深入第二类，尤其是 II-B 和 II-C 的交叉方向。**

原因是你之前提出的几个想法实际上可以组合成一个完整的研究问题：

1. 从金属弹塑性现象学理论出发，保留自由能、耗散和内部状态变量的基本框架。
2. 使用概率机器学习建立隐变量 \(z\)，描述材料内部不可直接观测的演化状态。
3. 利用实验数据学习应力响应和内部状态演化。
4. 将热力学约束融入概率模型。
5. 最终建立能够在 FEM 积分点调用的增量式本构模型。

可以把研究目标抽象为：

$$
\boxed{ \text{Experimental Data} \rightarrow \text{Probabilistic Latent-variable Model} \rightarrow \text{Thermodynamically Consistent Constitutive Law} \rightarrow \text{FEM} }
$$

还有一个与你之前设想直接相关的问题：**不要把一个 FEM 算例中所有网格单元直接当成相互独立的实验样本。** 它们共享材料参数、边界条件和整体平衡约束，且应力数据可能来自原有本构模型的数值生成。这些数据可以用于预训练或数值验证，但不能简单等同于新增的独立实验信息。

我认为下一步最值得做的是：围绕这两大类方法，进一步研究它们在**金属弹塑性、循环加载、内部变量演化和 FEM 可部署性**这四个维度上的差异。这会比单纯按照 ANN、LSTM、VAE 等算法名称罗列论文，更有助于找到真正有研究价值的切入点。