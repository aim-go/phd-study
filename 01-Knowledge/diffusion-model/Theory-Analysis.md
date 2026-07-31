# Diffusion models series

文献概览：[博客1]、[博客2]、[博客3]

## 概述
VAE、Diffusion属于隐变量模型，待构建关于随机变量$X$的数据集分布，其中模型含有一些隐变量$Z=[z_1,z_2,...,z_n]$，建模思路：

- 基于一些数学启发，假定存在条件分布$q(Z|X)$，或是更为一般的定义一下$q(Z|X)$；
- 然后假设数据的真实分布$q(X)$，数据集$[x_1,x_2,x_3,...,]$是独立且都服从这个分布；
- 基于假设的**模型定义的分布**$q(Z|X)$和**数据集的分布**$q(X)$，建立了一个“经验的”$q(X,Z)$；
- 用可训练的网络模型构建分布$p_\theta(X,Z)$来逼近“经验的”$q(X,Z)$；

💠 具体而言，VAE网络定义分布$q(Z|X)$为：编码器部分构建的$p_\theta(z|x)$，然后联合分布$p(X,Z)$用解码器$p_\phi(x|z)$和边缘分布$p(z)$来表示。  
💠 diffusion则是将分布$q(Z|X)$定义为：正向过程分布$q(x_{1:T}|x_0)$，然后网络建立的反向过程分布来靠近整个联合分布。  
💠 更广义的来看，VAE、Diffusion都是将生成模型定义为两个过程，而这两个过程都有各自的联合分布$p(x,z)$，最终希望它们关于数据部分的边缘分布$p(x)$足够靠近（最大似然估计）。为了解决模型训练问题，将优化目标转为最大化ELBO，从而最终导致的是使得两个过程的联合分布靠近。

## 1️⃣ DDPM 

> Diffusion 系列模型的开端论文，从概率学角度，建立了扩散式生成模型的基本架构。

该模型生成一幅图片时候，首先随机生存一幅同尺寸的噪声图 $X_T$ ，然后经过中间一系列变换，逐渐演变生成出一幅图画 $X_0$ ：

$$
X_T \to X_{T-1} \to ... \to X_0
$$


Diffusion model是一个基于概率论建立的隐变量模型，它首先假设上面这些图的样本，都是来自一组对应的随机变量：

$$
[ X_T , X_{T-1} , ... , X_0 ]
$$
<div align="center">
  <img src="assets/figure2.png"  width="600"/><br/>
</div>

除了最终图像结果的$X_0$以外，其余的随机变量 $X_1 , X_2 , ... , X_T$ 均视为隐变量。

### 🔴 Forward process
首先基于一个前提：经过证明，存在这样一个过程，就是将给出一幅图像$x_0$，不断对其添加随机噪声，最终可将其变成一个某种随机分布$x_T$图像。在构建Diffusion model中，将这个过程称为 Forward process，并且引入一些条件来进行理论建模：

$$
x_0 \to x_1 \to ... \to x_T
$$

**条件一**：将上面的随机过程假设为马尔可夫过程，则模型隐变量的后验分布如下：

$$
q(x_1 , x_2 , ... , x_T | x_0)= \prod_{t=1}^n q(x_t | x_{t-1})
$$

**条件二**：Forward process过程的每个条件分布假设都服从高斯分布：
$$ 
q(x_t | x_{t-1}) = \mathcal{N} (x_t ; \sqrt{1-\beta_t} x_{t-1},\beta_t I)
$$

上面表达式中$\beta_t$被视为是模型的超参数，且需要是一个递增的序列：
$$
\beta_1 < \beta_2 < \beta_3 < ... <\beta_T
$$
接下来，基于上面的模型假设，我们可以得出中间某一个时刻$m \in \{x_1,x_2,...,x_T\}$的条件分布：
$$
\begin{aligned} 
q(x_m|x_0) & =\int q(x_m,x_{m-1}, .... ,x_{1}|x_{0}) dx_{m-1}...x_{1} \\
& = \mathcal{N} (x_m;\sqrt{\overline{\alpha}_t}x_0,(1-\overline{\alpha}_t)I)
\end{aligned}
$$

### 🔴 Reverse process

根据一个随机噪声图$x_T$，逐渐生成出一幅正常图像$x_0$的过程，称为Reverse process。同样引入一些假设，构建另一个联合分布：

$$
X_T \to X_{T-1} \to... \to X_0
$$

**条件一**：与Forward process类似，这里假设隐变量之间的逆向过程具有马尔可夫性质，并且该过程由神经网络进行建模（模型参数为$\theta$），所构建的联合分布记为$p$： 

$$
p_\theta(x_0 , x_1 , x_2 , ... , x_T)=p(x_T) \prod_{t=1}^T p_\theta(x_{t-1} | x_t)
$$

**条件二**：定义逆向过程的开始是一个标准高斯分布，其余所有条件分布均服从某种对角高斯分布：  

$$
\begin{aligned}
& p(x_T) = \mathcal{N}(x_T;0,I) \\
& p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{T-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t))
\end{aligned}
$$

论文实际操作过程中，将方差项直接设置为$q(x_{t-1}|x_t,x_0)$分布的方差：

$$
\Sigma_\theta(x_t,t) = \sigma_t \cdot I \,\,\,\,\, ,其中\sigma_t是一个非训练的参数
$$

$$
P(X,Y,Z)=P(Z)P(X|Z)P(Y|Z)
P(X,Z)=P(X) 
$$

### 🟢 模型推导

根据概率学上的结论，Forward process能够将一个正常图像最终变成一个服从标准高斯分布的样本，其中给出了分布形式$q(x_1 , x_2 , ... , x_T|x_0)$，并且假设已知数据集分布为$q(x_0)$。然后我们针对Reverse process搭建神经网络模型，并构建出联合分布$p_\theta(x_0 , x_1 , x_2 , ... , x_T)$用于图像生成。

#### 目的一：Reverse process反向过程学习的具体目标是什么?

diffusion model在数学上认为：**当Reverse process构建的分布$p_\theta(x_{0:T})$，与Forward process中的分布$q(x_{0:T})$，足够接近的时候**，此时，搭建的这个神经网络就有了**基于标准分布样本$x_T$生成一幅图像$x_0$的能力**。

训练网络的目的：
$$
\arg\max_{\theta} D_{KL}(q(x_{0:T})||p_\theta(x_{0:T}))  
$$

$$
\begin{aligned}
D_{KL}(q(x_{0:T})||p_\theta(x_{0:T})) 
&= - \mathbb{E}_{x_{0:T} \sim q(x_{0:T})} \left[ \log \frac{p_\theta(x_{0:T})}{q(x_{0:T})} \right] \\

&= - \mathbb{E}_{x_{0:T} \sim q(x_{0:T})} \left[ \log \frac{p(x_T)}{q(x_0)} + \sum_{t=1}^{T} \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t | x_{t-1})} \right] \\

&=- \mathbb{E}_{x_{0:T} \sim q(x_{0:T})} \left[ \log \frac{p(x_T)}{q(x_0)} + \sum_{t=1}^{T} \log \frac{p_\theta(x_{t-1}|x_t)}{\frac{q(x_{t-1}|x_t,x_0) \, q(x_t|x_0)}{q(x_{t-1}|x_0)}} \right] \\

&=- \mathbb{E}_{x_{0:T} \sim q(x_{0:T})} \left[ \underbrace{ \log \frac{p(x_T)}{q(x_0,x_T)} }_{\text{term1}} + \underbrace{ \sum_{t=1}^{T} \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1} | x_t,x_0)}}_{\text{term2}}  \right] \\

&= \mathbb{E}_{x_{0:T} \sim q(x_{0:T})} \left[ \underbrace{ \sum_{t=1}^{T} D_{KL}((q(x_{t-1}|x_t,x_0)||p_\theta(x_{t-1}|x_t)) }_{\text{term2}} \right] + \underbrace{ const}_{\text{term1}} \\

\end{aligned}
$$

上式基于如下变换：

$$
\begin{aligned}
\mathbb{E}_{z\sim q(z|x_0)} \left[log \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1} | x_t,x_0)}\right] & = \mathbb{E}_{x_{t-1},x_t\sim q(x_{t-1},x_t|x_0)} \left[log \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1} | x_t,x_0)}\right] \\
\\
& =- \mathbb{E}_{x_t\sim q(x_t|x_0)} \left[D_{KL}((q(x_{t-1}|x_t,x_0)||p_\theta(x_{t-1}|x_t)) \right]
\end{aligned}
$$

🔔 其中，$term1$中不含有网络参数$\theta$，与网络训练无关，$term2$为网络训练的相关项。
此外，$term1$和$term2$中关于两个分布的KL散度，均为高斯份分布，能够具有明确的解析解形式，可参考附录3。

🔆 问题整理： 
- 首先认为网络训练的$p_\theta$，应当使得ELBO最大化， 
- 而上面$term1$项在模型构建中为一个确定的量；
- 因此问题转化为最小化$term2$；
- 也就相当于**让网络学习的$p_\theta(x_{t-1}|x_t)$与$q(x_{t-1}|x_t,x_0)$两个分布尽可能靠近**；

🔔注意到$q(x_{t-1}|x_t,x_0)$中含有$x_0$，如果当我们知道了某一个图像数据集精准分布$q(x_0)$，就能直接从$x_T$开始采样生成出一幅图像。网络模型目标其实就是让网络参数，适应由数据集表达的某种分布下$q(x_0)$，对标准分布$x_T$进行去噪还原的能力。  

#### 目的二：Reverse process反向过程学习的损失函数什么？

训练网络使得$p_\theta(x_{t-1}|x_t)$分布同$q(x_{t-1}|x_t,x_0)$分布近似的过程中，其中正向过程分布$q$的解析解：

$$
\begin{aligned}
q(x_{t-1}|x_t,x_0) & = \frac{q(x_t|x_{t-1}) \cdot q(x_{t-1}|x_0)}{q(x_t|x_0)} \\
& =  \mathcal{N}(x_{t-1};\tilde\mu_t(x_t,x_0),\tilde\beta_t I)
\\
where \,\,\,\, & \tilde\mu_t(x_t,x_0):= C_1(t) \cdot x_t + C_2(t) \cdot x_0  \\
&\tilde\beta_t := C_3(t)
\end{aligned}
$$

在反向过程的$x_t \to x_{t-1}$阶段，方差$\tilde\beta_t$是一个有解析表达的常量，不需要通过网络进行学习。因此，可将目标设定为**网络输出分布的均值**，定义网络训练时候的损失为：
> 文中还说明了在反向过程中，给$\tilde\beta_t$设置不同的数值大小，添加到$x_{t-1}$上面，对结果没啥影响。
$$
\mathbb{E}_{x_t \sim q} \left[ \lambda(t) \cdot ||\tilde\mu_t(x_t,x_0)- \mu_{\theta}(x_t,t)||^2 \right]
$$

利用重参数化方式，根据$x_t \sim q(x_t|x_0)$，建立$x_t,x_0$之间的关系：$x_t = M_1 x_0 + M_2 \epsilon$ ，其中$ \epsilon \in \mathcal{N}(0,I)$。

此外，在$x_t \to x_{t-1}$阶段，均值$\tilde\mu_t(x_t,x_0)$表达式中，给定了$x_t$之后，网络参数需要拟合的量为：
$\epsilon$，因此可以改为令网络输出一个$\epsilon_\theta$，训练损失变成：

$$
Loss(\theta):=\sum_{t=1}^{T} \lambda(t) \cdot \mathbb{E}_{x_0 \sim q(x_0),\epsilon_\theta \sim \mathcal{N}(0,I)}\left[||\epsilon - \epsilon_\theta(x_t,t)||^2 \right]
$$

这里：

- $x_0 \sim q(x_0)$ 表示从真实数据集分布中进行采样；
- $\epsilon \sim \mathcal{N}(0,I)$表示在当前时间步上采样一个噪声；


### 🟡 算法架构梳理

- 算法预测阶段：
    - 从标准高斯分布$x_t \sim \mathcal{N}(0,I)$中采样；
    - 利用网络预测噪声，进行reverse process过程：
        - 网络预测时间步$t$中的噪声数据：$\epsilon_\theta$
        - 计算 $\tilde\mu_t(x_t,x_0):= C_1(t) \cdot x_t + C_2(t) \cdot x_0$ ， 其中：$x_0 = \frac{x_t - M_2\epsilon_\theta}{M_1}$
        - 计算 $\tilde\beta_t := C_3(t)$
        - 计算 $x_{t-1} = \tilde\mu_t + \tilde\beta_t \cdot z$ ，采样$z \sim \mathcal{N}(0,I)$
    - 最终生成一幅图像$x_0$

- 算法训练阶段：
    - 将$x_0$每个像素归一化至区间$[0,1]$;
    - 选取数据集中一幅图像$x_0 \sim q(x_0)$；
    - 每一个时间步阶段$t$，直接取$\lambda(t)=1$;（*后续在DDIM中会解释*）
    - 对当前时间步，采样一个噪声$\epsilon \sim \mathcal{N}(0,I)$
    - 计算损失梯度： $\nabla_\theta \,||\epsilon - \epsilon_\theta(x_t,t)||^2 =\nabla_\theta \,||\epsilon - \epsilon_\theta(M_1 x_0+M_2 \epsilon,t)||^2$ 

## 2️⃣ Score-Based Generative Models(SGMs)

- DDPM = 特殊形式的离散时间的 Score-Based Generative Model ，是SGMs的一类实现；
- Score-Based SDE 方法更一般，基于随机过程理论，统一 DDPM 与其他噪声驱动生成模型；


## 3️⃣ DDIM

DDIM（Denoising Diffusion Implicit Methods）基于DDPM理论模型架构，调整了理论建模，主要解决了 **DDPM模型要求扩散过程的数量非常大，导致算法计算量大、延迟高** 的问题。

- 基于DDPM，修改模型的一些定义方式表述，使得训练过程与DDPM相同；
- 提出加速采样的方式（相应建模表述进行调整），可直接使用DDPM训练出来的模型；

### 🔴 调整 Forward process 过程

根据DDPM中推导，最终目的是网络模型构建的条件分布$p_\theta(x_{t-1}|x_t)$要尽量靠近假设的推断分布$q(x_{t-1}|x_t,x_0)$，而这个分布是通过DDPM扩散模型定义的$q(x_t|x_{t-1})$分布来求出。  

在DDIM中，直接定义前向过程的推断分布$q(x_{t-1}|x_t,x_0)$的具体形式，其中$M_t,N_t,\sigma_t$都是人工设定的参数，参数的表达形式是按照DDPM一样的来设计的：
$$
\begin{aligned}
& q_{\sigma}(x_{1:T}|x_0) = q_{\sigma}(x_{T}|x_0) \cdot \prod_{t=2}^n q_{\sigma}(x_{t-1}|x_t,x_0) \\
& q_{\sigma}(x_{t-1}|x_t,x_0)=\mathcal{N}(x_{t-1};M_t x_t+N_t x_0,\sigma_t^2 I)
\end{aligned}
$$
以及一个初始的边缘分布$q(x_{T}|x_0)$：  
$$
q_{\sigma}(x_T|x_0)=\mathcal{N}(\sqrt{\alpha_T}x_0,(1-\alpha_T)I)
$$

🔱 这样，**基于上面两个分布假设，构造出了一个非马尔可夫但分布于DDPM中边缘分布$q(x_{t}|x_0)$相同的过程。** 在论文中，给出了基于上面建模方式，边缘分布表达的递推证明，从而有边缘分布：
$$
q_{\sigma}(x_t|x_0)=\mathcal{N}(\sqrt{\alpha_t}x_0,(1-\alpha_t)I)
$$

> 上面之所以这么假设，都是为了最终构建的网络模型训练时候，其损失函数（或者说训练目标）与DDPM相同。

🔱 其中，根据贝叶斯公式，正向加噪过程的非马尔可夫性体现如下：
$$
\begin{aligned}
q_{\sigma}(x_t|x_{t-1},x_0)=\frac{q_{\sigma}(x_{t-1}|x_t,x_0) q_{\sigma}(x_t|x_0)}{q_{\sigma}(x_{t-1}|x_0)}
\end{aligned}
$$

>可以看出正向过程的不具备马尔可夫性，因此将该模型称之为非马尔可夫模型。

### 🔴 Reverse process 过程

定义生成过程构建的分布$p_\theta(x_0,x_1,...,x_T)$，存在如下的分解（马尔可夫假设）：

$$
p_\theta(x_0,x_1,...,x_T) = p(x_T) \cdot \prod_{t=1}^T p_\theta^{(t)}(x_{t-1}|x_t)
$$

其中，条件分布$p_\theta^{(t)}(x_{t-1}|x_t)$定义为：

$$
p_\theta^{(t)}(x_{t-1}|x_t) = 
\begin{cases}
\mathcal{N}(x_0,\sigma_1^2 I), & if \,\,\, t = 1 \\
q_{\sigma}(x_{t-1}|x_t,x_0),  & otherwise
\end{cases}
$$

🔱 在反向过程中，从$x_T \sim \mathcal{N}(0,I)$开始进行采样，不断根据定义$p_\theta^{(t)}(x_{t-1}|x_t)$进行逐步的"去噪采样"过程。上式中，$x_t$为已知的，$x_0$与DDPM中一样，通过重参数化关系表达：

$$
\begin{aligned}
& x_t = \sqrt{\alpha_t} \cdot x_0+(1-\alpha_t) \cdot {\epsilon}_\theta^{(t)} (x_t)  \\
& x_0 = f_{\theta}^{(t)}(x_t)=  \frac{x_t -\sqrt{1- { \alpha}_t }  \cdot {\epsilon}_\theta^{(t)} (x_t)}{ \sqrt{{\alpha}_t }  }
 
\end{aligned}
$$

### 🟢 模型推导

训练函数的过程中，最优化关于 分布 $p_\theta(x_0)$ ELBO 的期望：

$$
\begin{aligned}
\mathcal{J}_\sigma(\theta): & = \mathbb{E}_{x_t\sim q(x_t|x_0)} 
\left[log \ p_\theta(x_{0:T})-log \ q_{\sigma}(x_{1:T}|x_0) \right] \\

& = Loss(\theta) + C =\sum_{t=1}^{T} \lambda(t) \cdot \mathbb{E}_{x_0 \sim q(x_0),\epsilon_\theta \sim \mathcal{N}(0,I)}\left[||\epsilon_t - \epsilon_\theta^{(t)}(x_t)||^2 \right] + C
\end{aligned}
$$

参数C表示的是与模型参数$\theta$无关的变量。在上面的关系的推导中，关键点在于：

$$
\begin{aligned}
& \mathbb{E}_{x_0,x_t\sim q(x_0,x_t)} D_{KL}(q_{\sigma}(x_{t-1}|x_t,x_0)||p_\theta^{(t)}(x_{t-1}|x_{t})) \\ 
& : = \mathbb{E}_{x_0,x_t\sim q(x_0,x_t)} D_{KL}(q_{\sigma}(x_{t-1}|x_t,x_0)||q_{\sigma}(x_{t-1}|x_t,f_{\theta}^{(t)}(x_t))) \\
use \ appendix3 & : =  \mathbb{E}_{x_0,x_t\sim q(x_0,x_t)} \left[\lambda(t)\cdot{||x_0-f_{\theta}^{(t)}(x_t)||^2} \right] + C
\end{aligned} 
$$

## diffusion with guidence



## stable diffusion(LDM)

- 


---

[博客1]:<https://zhuanlan.zhihu.com/p/595866176>
[博客2]:<https://zhuanlan.zhihu.com/p/649510313>
[博客3]:<https://www.zhangzhenhu.com/aigc/ddim.html>

---
## 附录1：高斯分布特性推导
求：

$$
q(x_2|x_0) = \int q(x_2,x_1|x_0) dx_1 = \int q(x_2|x_1) q(x_1|x_0) dx_1,
$$

其中

$$
q(x_2|x_1) =\mathcal{N} \left( x_2; a_1 x_1,\sigma_1^2 \right) =\frac{1}{\sqrt{2\pi \sigma_1^2}} \exp\left(-\frac{(x_2 - a_1 x_1)^2}{2\sigma_1^2}\right),
$$

$$
q(x_1|x_0) =\mathcal{N} \left( x_1; a_0 x_0,\sigma_0^2 \right) =\frac{1}{\sqrt{2\pi \sigma_0^2}} \exp\left(-\frac{(x_1 - a_0 x_0)^2}{2\sigma_0^2}\right).
$$

### 结论：

$$
\boxed{
q(x_2|x_0) = \mathcal{N} \left( x_2; a_1 a_0 x_0, \quad a_1^2 \sigma_0^2 + \sigma_1^2 \right)
}
$$

### 1. 写出积分

$$
q(x_2|x_0) = \int_{-\infty}^\infty \frac{1}{\sqrt{2\pi \sigma_1^2}} \exp\left(-\frac{(x_2 - a_1 x_1)^2}{2\sigma_1^2}\right) \cdot \frac{1}{\sqrt{2\pi \sigma_0^2}} \exp\left(-\frac{(x_1 - a_0 x_0)^2}{2\sigma_0^2}\right) dx_1.
$$

### 2. 合并指数部分

定义常数：

$$
C = \frac{1}{2\sigma_1^2}, \quad D = \frac{1}{2\sigma_0^2}.
$$

指数部分为：

$$
-\left[ C (x_2 - a_1 x_1)^2 + D (x_1 - a_0 x_0)^2 \right].
$$

展开二次项：

$$
C (x_2 - a_1 x_1)^2 = C \left( x_2^2 - 2 a_1 x_2 x_1 + a_1^2 x_1^2 \right),
$$

$$
D (x_1 - a_0 x_0)^2 = D \left( x_1^2 - 2 a_0 x_0 x_1 + a_0^2 x_0^2 \right).
$$

所以指数为

$$
- \left[ C x_2^2 - 2 C a_1 x_2 x_1 + C a_1^2 x_1^2 + D x_1^2 - 2 D a_0 x_0 x_1 + D a_0^2 x_0^2 \right].
$$

### 3. 按照 $x_1$ 的二次型整理

整理关于 $x_1$ 的项：

$$
- \left[ (C a_1^2 + D) x_1^2 - 2 (C a_1 x_2 + D a_0 x_0) x_1 \right] - \left( C x_2^2 + D a_0^2 x_0^2 \right).
$$

### 4. 完成平方 (配方)

对 $x_1$ 完成平方：

设

$$
A = C a_1^2 + D, \quad B = C a_1 x_2 + D a_0 x_0.
$$

则

$$
A x_1^2 - 2 B x_1 = A \left( x_1^2 - 2 \frac{B}{A} x_1 \right) = A \left( x_1 - \frac{B}{A} \right)^2 - \frac{B^2}{A}.
$$

所以指数部分变成：

$$
- \left[ A \left( x_1 - \frac{B}{A} \right)^2 - \frac{B^2}{A} + C x_2^2 + D a_0^2 x_0^2 \right] = - A \left( x_1 - \frac{B}{A} \right)^2 + \frac{B^2}{A} - C x_2^2 - D a_0^2 x_0^2.
$$

### 5. 写出积分

$$
q(x_2|x_0) = \frac{1}{2\pi \sigma_1 \sigma_0} \exp\left( \frac{B^2}{A} - C x_2^2 - D a_0^2 x_0^2 \right) \int_{-\infty}^\infty \exp\left( - A \left( x_1 - \frac{B}{A} \right)^2 \right) dx_1.
$$

### 6. 计算高斯积分

$$
\int_{-\infty}^\infty \exp\left( - A \left( x_1 - \frac{B}{A} \right)^2 \right) dx_1 = \sqrt{\frac{\pi}{A}}.
$$

### 7. 整理结果

所以

$$
q(x_2|x_0) = \frac{1}{2\pi \sigma_1 \sigma_0} \exp\left( \frac{B^2}{A} - C x_2^2 - D a_0^2 x_0^2 \right) \sqrt{\frac{\pi}{A}}.
$$

### 8. 表示为高斯分布形式

因为 $q(x_2|x_0)$ 是关于 $x_2$ 的高斯分布，我们整理指数部分：

$$
\frac{B^2}{A} - C x_2^2 = - \frac{(x_2 - \mu)^2}{2 \sigma^2} + \text{常数},
$$

这里，最终均值和方差是

$$
\mu = a_1 a_0 x_0,
$$

$$
\sigma^2 = a_1^2 \sigma_0^2 + \sigma_1^2.
$$
---

## 附录2：变分推断
随机变量$X$为可观测变量，$Z$为模型中不可观测的隐变量，假设$X,Z$服从联合分布$p(X,Z)$。则$X$的边缘分布：

$$
\begin{aligned}
log \, p(X) & = \int q(Z)\,log \, p(X) dZ \\
& = \int q(Z)\,log \, \frac {p(X,Z)\cdot q(Z)}{p(Z|X)\cdot q(Z)}dZ \\
& = \int q(Z) log \, \frac {p(X,Z)}{q(Z)} dZ - \int q(Z) log \, \frac {p(Z|X)}{q(Z)} dZ
\end{aligned}
$$

其中$q(z)$为模型构造的近似分布，然后定义：

$$
\begin{aligned}
& log \, p(X) = \mathcal{L}(q)+D_{KL}(q||p) \\
\quad & \\
& \mathcal{L}(q) =  \int q(Z) log \, \frac {p(X,Z)}{q(Z)} dZ\\
& D_{KL}(q||p) = - \int q(Z) log \, \frac {p(Z|X)}{q(Z)} dZ
\end{aligned}
$$

根据KL散度恒为正的特性，则有不等式关系：

$$
log \, p(X) \geq \mathcal{L}(q)
$$

---
## 附录3：高斯分布之间的KL散度
### 1. 一维高斯分布

假设两个一维高斯分布为：

$$
p(x) = \mathcal{N}(\mu_p, \sigma_p^2)
$$

$$
q(x) = \mathcal{N}(\mu_q, \sigma_q^2)
$$

则

$$
D_{KL}(p \,\|\, q) =
\ln\frac{\sigma_q}{\sigma_p}
+ \frac{\sigma_p^2 + (\mu_p - \mu_q)^2}{2\sigma_q^2}
- \frac{1}{2}
$$

### 2. 多维高斯分布（k维）

假设：

$$
p(\mathbf{x}) = \mathcal{N}(\mu_p, \Sigma_p), \quad
q(\mathbf{x}) = \mathcal{N}(\mu_q, \Sigma_q)
$$

其中 $\Sigma_p, \Sigma_q$ 是协方差矩阵（对称正定）。

公式为：

$$
D_{KL}(p \,\|\, q) =
\frac{1}{2} \left[
\mathrm{tr}\left(\Sigma_q^{-1} \Sigma_p \right)
+ (\mu_q - \mu_p)^\top \Sigma_q^{-1} (\mu_q - \mu_p)
- k
+ \ln\frac{\det \Sigma_q}{\det \Sigma_p}
\right]
$$

其中 $k$ 是维度。
