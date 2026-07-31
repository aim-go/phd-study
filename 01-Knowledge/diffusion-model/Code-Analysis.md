# Source code analysis on Stable-Diffusion

项目地址：

## 0、 模块导入
``` python
# 构建模型的入口
model = create_model('./models/cldm_v15.yaml').cpu()

def create_model(config_path):
    config = OmegaConf.load(config_path)
    # config.model是一个字典，存储了配置字符
    model = instantiate_from_config(config.model).cpu()
    print(f'Loaded model config from [{config_path}]')
    return model


def instantiate_from_config(config):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))
    # get_obj_from_str(config["target"]) 返回对应模块里面的 类
    # (**config.get("params", dict())) 将 params 列出的参数传入 类


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)
    # 导入包并返回 cls 的类
```

## 1、开源 Stable-Diffusion 的结构

从概念上来说，原始的Stable Diffusion结构如下：

<div align="center">
  <img src="./picture/1.png" alt="文献一" width="600"/><br/>
  stable-diffusion模型结构
</div>

其最右边的**条件控制网络**有它的一套建构方式，允许各种类型的条件注入到生成网络中，目前*stabilityai团队*开源的模型中使用的是*openai模型*。根据条件生成相关的理论(*classifier guidence* or *classifier-free guidence*)，整个模型推理出来的总噪声表示为：

$$
\hat{\epsilon}_\theta =\gamma \cdot \epsilon_{cond} + (1-\gamma) \cdot \epsilon_{uncond}
$$

实际代码中，$\epsilon_{uncond}$是通过输入一个空文本作为条件所生成噪声，$\epsilon_{cond}$则表示输入文本、图像模板的条件生成的噪声。而整个*Conditional-Diffusion*模型的损失函数仍然是：

$$
Loss(\theta) = \mathbb{E}_{x,t,c} ||\epsilon - \epsilon_\theta(x_t,t,c)||^2
$$


## 2、controlnet 嵌入到 Stable-Diffusion主干

 Controlnet 主要是对 上面stable-diffusion结构中的右侧**条件控制网络**进行了发挥，**其余条件下的diffusion生成过程不动**。  
 其中，Controlnet结构在顶层设计上是从`ControlLDM`类（cldm.py文件）的定义开始，定义了**数据流输入**
 、**模型整体数据流向**、**权重模块的冻结**：

``` python
@torch.no_grad()
def get_input(self, batch, k, bs=None, *args, **kwargs):
    # 调取父类的getinput函数，拿到输入给网络的特征，其中包含：
    # DDPM父类：获得 batch['jpg'] 中的图像数据：x = [B,C,H,W]-tensor；
    # LatentDiffusion父类 ：基于DDPM中的图像数据，运行VAE网络，获得低维度张量；
    # self.first_stage_key 传给 DDPM.getinput中batch["jpg"]，表示取出图像张量；
    # 进行原始图片VAE降维，得到隐变量x
    # 文本数据编码为条件向量，得到c
    x, c = super().get_input(batch, self.first_stage_key, *args, **kwargs)
    # 处理图片类型的控制条件
    control = batch[self.control_key]
    if bs is not None:
        control = control[:bs]
    control = control.to(self.device)
    control = einops.rearrange(control, 'b h w c -> b c h w')
    control = control.to(memory_format=torch.contiguous_format).float()
    # dict()创建python字典
    return x, dict(c_crossattn=[c], c_concat=[control])

def apply_model(self, x_noisy, t, cond, *args, **kwargs):
    assert isinstance(cond, dict)
    diffusion_model = self.model.diffusion_model
    cond_txt = torch.cat(cond['c_crossattn'], 1)
    # 分支系统，是否含有 图像条件作为指导
    # 后续使用图片的话，运行 controlnet 网络，可以不可以 不输入文本信息让其直接生成
    # x_noisy                        , 当前扩散步骤的潜变量
    # torch.cat(cond['c_concat'], 1) , 图像控制条件 (edge/depth/pose等)
    # cond_txt                       , 文本控制条件 embedding
    # 
    if cond['c_concat'] is None:
        eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=None,only_mid_control=self.only_mid_control)
    else:
        # self.control_model 是根据 yaml 文件的结构所构建的 ControlNet类的一个实例
        control = self.control_model(x=x_noisy, hint=torch.cat(cond['c_concat'], 1),timesteps=t, context=cond_txt)
        # 对每个尺度的控制特征按缩放系数调整强度
        control = [c * scale for c, scale in zip(control, self.control_scales)]
        eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt,control=control, only_mid_control=self.only_mid_control)
    return eps

# 定义了整个controlnet结构中 需要微调的模型权重参数
def configure_optimizers(self):
    lr = self.learning_rate
    params = list(self.control_model.parameters())
    # (default)true  ： 冻结unet部分的权重
    #          false ： 解除冻结unet部分的权重，微调DDPM网络
    if not self.sd_locked:
        params += list(self.model.diffusion_model.output_blocks.parameters())
        params += list(self.model.diffusion_model.out.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    return opt
```


## 3、controlnet 结构解析

具体的**图像条件推理网络**的结构，在`ControlNet`类（cldm.py文件）中定义，首先看yaml配置文件：

``` yaml
control_stage_config:
  target: cldm.cldm.ControlNet
  params:
    image_size: 32                # ❌ 没用到（遗留参数）
    in_channels: 4                 # 输入通道 = latent 空间通道数（VAE 输出是 4）
    hint_channels: 3               # 控制条件图像通道数（一般是RGB边缘图/深度图/分割图）
    model_channels: 320            # 主干特征通道数的基准
    attention_resolutions: [4,2,1] # 在哪些分辨率层加入 Self/Cross Attention
    num_res_blocks: 2              # 每个分辨率层的 ResBlock 个数
    channel_mult: [1,2,4,4]        # 不同分辨率下的通道倍数
    num_heads: 8                   # Attention 的多头数
    use_spatial_transformer: True  # 是否使用 Transformer（做 cross-attn）
    transformer_depth: 1           # 每个 Transformer Block 堆叠层数
    context_dim: 768               # 文本 embedding 维度（CLIP 输出维度）
    use_checkpoint: True           # 是否启用梯度检查点（省显存）
    legacy: False                  # 是否用旧版本兼容模式
```

<div align="center">
  <img src="./picture/2.png" alt="文献一" width="600"/><br/>
  controlnet结构
</div>

LDM中的UNET结构： 输入一张图片（$512 \times 512$），经过VAE网络得到压缩维度之后的特征尺寸为 $ 4 \times 64 \times 64 $ ，其中 4 为张量的通道数。然后，数据进入UNET网络前，会通过一个卷积层将通道维度提升到 320 ，便于提取复杂语义特征，此时数据的张量尺寸为 $ 320 \times 64 \times 64 $ 。这个尺寸是后续UNET网络的一个基准尺寸，后续的网络通道按照参数 `channel_mult: [1,2,4,4]` 进行卷积，得到的特征通道数量依次为：

``` yaml
320 → 640 → 1280 → 1280
```


🔆 controlnet 核心部分

``` python
def forward(self, x, hint, timesteps, context, **kwargs):
    # 扩散模型时间步嵌入，将当前时间步数编码为 320维 向量
    # [B,320]
    t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
    # 经过MLP扩充到1280维
    # [B,1280]
    emb = self.time_embed(t_emb)

    # 输入 条件图像 进行若干卷积运算，这里面其实并没有用到 时间特征emb 和 文本特征context
    # 图像(3*512*512) -> 若干卷积层 -> 零卷积 -> 特征(320*64*64)
    guided_hint = self.input_hint_block(hint, emb, context)

    outs = []

    # 在 PyTorch 里，张量有不同的 dtype（数据类型）：
    # torch.float32（常用，精度高，显存占用大）
    # torch.float16（半精度，常用于加速推理 / 节省显存）
    # torch.bfloat16（Brain float，训练时常用）
    # 这里将 LDM 的 隐变量[B,4,64,64] 切换到指定数据精度格式。
    h = x.type(self.dtype)

    
    for module, zero_conv in zip(self.input_blocks, self.zero_convs):
        if guided_hint is not None:
            h = module(h, emb, context)
            h += guided_hint
            guided_hint = None
        else:
            h = module(h, emb, context)
        outs.append(zero_conv(h, emb, context))

    h = self.middle_block(h, emb, context)
    outs.append(self.middle_block_out(h, emb, context))

    return outs
```



## 附录一

💡 `nn.sequential`类 

PyTorch 的顺序容器，可以像列表一样依次调用里面的子层，该类实例的`forward`函数会依次运行各子层模块`forward`函数。

``` python
self.extra_block = nn.Sequential(
    nn.Conv2d(256, 256, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(256, 256, 3, padding=1),
)
```

💡 `nn.ConvXd`类

- 常见的的`nn.Conv1d`、`nn.Conv1d`、`nn.Conv1d`三种卷积，区别说明见[博客1]；

- 

## 附录二 论文中 zero-convolution

``` python

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

```

通过这个函数，将一个含有参数的模块层 内的所有的参数都设置为。**zero-convolution本质就是卷积参数初始化为 0**，其实这个就等价于在训练之前指定卷积层的权重参数作 制零初始化。代码框架里，将zero-convolution写在 `forward` 函数中，大概有几点好处：

 - 显式表达设计意图：这是个 ZeroConv，而不是普通卷积。

 - 保证初始化安全：不会被默认初始化污染。

 - 保护预训练模型：初始时不影响主干，训练时逐步学控制。

 - 通用性：不仅限于卷积，任何子模块都能“清零”。














[博客1]:(https://www.cnblogs.com/ChenKe-cheng/p/10771050.html)