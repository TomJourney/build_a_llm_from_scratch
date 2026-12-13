import torch
import torch.nn as nn
from src.chapter03.test0305_p72_simple_causal_attention_module import CausalAttention

# 多头注意力类
class MultiHeadAttentionWrapper(nn.Module):
    # d_in： 输入中每个token的向量维度
    # d_out： 每个头的输出维度
    # context_length： 支持的最大序列长度(词元个数)，用于构造掩码
    # dropout： 随机丢弃注意力权重的比例，防止过拟合
    # num_heads： 注意力头的数量
    # qkv_bias： 计算 Q、K、V 的线性层是否带偏置
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # 创建 num_heads 个 CausalAttention 实例。它们结构相同，但权重各自独立，
        # 因此训练后可以关注不同的信息，比如有的头关注相邻词的搭配，有的头关注较远的指代关系
        # 这里用 nn.ModuleList 而不是普通列表，是为了让 PyTorch 能识别这些子模块的参数，否则优化器拿不到它们，.to(device) 也不会移动它们。
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])

    # 前向传播： 每个头处理同一个 x，然后沿最后一个维度（特征维度）拼接。
    def forward(self, x):
        # return torch.cat([head(x) for head in self.heads], dim=-1)
        results = [head(x) for head in self.heads]
        for index, result in enumerate(results):
            print(f"head[{index}] = {result}")
        return torch.cat(results, dim=-1)

    # forward说明：
    # 形状变化
    # 假设 x 的形状是(2, 6, 3)，即 2 个样本、每个样本 6 个 token、每个 token 3 维，并设 d_out = 2、num_heads = 2：
    # x: (2, 6, 3)
    # head 1 输出: (2, 6, 2)
    # head 2 输出: (2, 6, 2)
    # 拼接后: (2, 6, 4)
    # 最后一维 = d_out × num_heads = 4
