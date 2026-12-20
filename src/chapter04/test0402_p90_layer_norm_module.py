import torch
import torch.nn as nn

# 层归一化类
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 # 小常数, epsilon
        # 这两行定义了 LayerNorm(层归一化)里两个可学习的参数:缩放系数 scale 和平移系数 shift。
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, batch_example):
        print("batch_example.shape = ", batch_example.shape) # batch_example.shape=(2,5)
        print("batch_example = ", batch_example)
        # batch_example.shape = torch.Size([2, 5])
        # batch_example = tensor([[-0.1115, 0.1204, -0.3696, -0.2404, -1.1969],
        #             [0.2093, -0.9724, -0.7550, 0.3239, -0.1085]])
        mean = batch_example.mean(dim=-1, keepdim=True) # 计算注意力分数矩阵的均值
        variance = batch_example.var(dim=-1, keepdim=True, unbiased=False) # 计算注意力分数矩阵的方差
        norm_batch_example = (batch_example - mean) / torch.sqrt(variance + self.eps) # 执行归一化
        return self.scale * norm_batch_example + self.shift
