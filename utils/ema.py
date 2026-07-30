"""
EMA (Exponential Moving Average) 模型管理器

用于一致性模型训练中维护目标网络 (Target Network) 的参数。
EMA 网络用作 Teacher，提供稳定的训练目标。

使用方式:
    model = ConsistencyFlowVAE(args).to(device)
    ema = EMAModel(model.consistency.net, decay=0.9999)

    for step, batch in enumerate(dataloader):
        loss = model.get_loss(batch, ema.get_model())
        loss.backward()
        optimizer.step()
        ema.update(model.consistency.net)  # 每步更新 EMA
"""

import torch
from copy import deepcopy


class EMAModel:
    """
    Exponential Moving Average 模型管理器

    用于维护目标网络 (Target Network) 的参数。

    关键点:
    - 初始化时深拷贝在线网络，确保初始参数一致
    - 目标网络不需要梯度
    - 每个训练步骤后调用 update() 更新 EMA 参数
    """

    def __init__(self, model, decay=0.9999):
        """
        Args:
            model: 在线网络 (Online Model)
            decay: EMA 衰减率，通常设为 0.9999

        注意:
            初始化时会深拷贝在线网络的参数，确保 EMA 网络
            与在线网络初始参数完全一致。
        """
        self.decay = decay
        # 深拷贝在线网络，确保初始参数一致
        self.ema_model = deepcopy(model)
        # 目标网络不需要梯度
        for param in self.ema_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        """
        更新 EMA 参数

        公式: θ_ema = decay * θ_ema + (1 - decay) * θ_online

        Args:
            model: 在线网络 (Online Model)，用于更新 EMA 参数
        """
        for ema_param, online_param in zip(
            self.ema_model.parameters(), model.parameters()
        ):
            ema_param.data.mul_(self.decay).add_(
                online_param.data, alpha=1 - self.decay
            )

    def get_model(self):
        """
        获取 EMA 模型

        Returns:
            EMA 模型实例
        """
        return self.ema_model

    def state_dict(self):
        """
        保存 EMA 状态

        Returns:
            包含 decay 和 ema_model 状态的字典
        """
        return {
            'decay': self.decay,
            'ema_model': self.ema_model.state_dict(),
        }

    def load_state_dict(self, state_dict):
        """
        加载 EMA 状态

        Args:
            state_dict: 包含 decay 和 ema_model 状态的字典
        """
        self.decay = state_dict['decay']
        self.ema_model.load_state_dict(state_dict['ema_model'])

    def to(self, device):
        """
        移动 EMA 模型到指定设备

        Args:
            device: 目标设备 (如 'cuda' 或 'cpu')

        Returns:
            self，支持链式调用
        """
        self.ema_model = self.ema_model.to(device)
        return self

    def eval(self):
        """
        将 EMA 模型设置为评估模式

        Returns:
            self，支持链式调用
        """
        self.ema_model.eval()
        return self

    def train(self):
        """
        将 EMA 模型设置为训练模式
        (通常不需要，EMA 模型应保持 eval 模式)

        Returns:
            self，支持链式调用
        """
        self.ema_model.train()
        return self
