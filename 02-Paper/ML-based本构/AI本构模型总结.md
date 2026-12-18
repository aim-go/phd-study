# Machine learning-based constitutive modeling for material nonliearity


## Overview

该领域主要分为：

1. Data-driven constitutive modeling
2. Neural constitutive models
3. Physics-informed constitutive models
4. Probabilistic constitutive models


---

## Review papers

[[AI本构综述.pdf]] #review

这篇综述总结了使用机器学习、深度学习模型，构建常见的超弹性、塑性、黏弹性、粘塑性本构关系。主要的构建范式为：输入变形-输出应力。


---

### 1. Data generating processes


相关论文：

- 


---

### 2. ML-based models for nonlinear elasticity (hyperelasticity)


核心问题：

1、构建应力-应变之间的非线性映射关系；

解决方法：

1、直接使用一个模型来学习 应变张量分量 到 应力张量分量 之间的映射关系；
2、采用一个 回归模型，构建应变能函数的形式，基于超弹性本构理论获取本构关系；

特性：
- objectivity 
- thermodynamic consistency
- history dependence


论文：

- [[超弹性-ML-1.pdf]] 
- [[超弹性-ML-3.pdf]] 
- [[超弹性-NN-3.pdf]] 
- [[超弹性-ECNN.pdf]] 
- [[超弹性-CANN.pdf]] 
---

### 3. ML-based models for plasticity and visco-plasticity


核心问题：

如何保证：

- objectivity
- thermodynamic consistency
- history dependence


论文：
- [[弹塑性-ENN.pdf]]
- [[弹塑性-NN-1.pdf]] 
- [[弹塑性-NN-2.pdf]] 
- [[弹塑性-NN-3.pdf]] 
- [[弹塑性-NN-4.pdf]]   
- [[弹塑性-PINN.pdf]]
- [[弹塑性-ADiMU.pdf]]
- [[弹塑性-LSTM-1.pdf]]
- [[弹塑性-LSTM-2.pdf]]


---
### 4.  ML-based models for visco-elasticity


核心问题：

如何保证：

- objectivity
- thermodynamic consistency
- history dependence


论文：

- 
- 



---
### 5. ML-based models for non-linear architectured materials


核心问题：

如何保证：

- objectivity
- thermodynamic consistency
- history dependence


论文：

- [[]]
- 



---