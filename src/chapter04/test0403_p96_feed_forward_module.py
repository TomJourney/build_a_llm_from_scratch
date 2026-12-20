import torch.nn as nn
from src.chapter04.test0403_p95_gelu_module import GELU

# 前馈神经网络模块
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # 定义一个小型神经网络，包括3层，2个线性层，1个GELU激活层
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        # 输入经过3层神经网络， 得到输出
        return self.layers(x)
