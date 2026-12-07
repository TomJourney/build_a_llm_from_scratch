import torch
import torch.nn as nn
# 标题： 实现一个简化的自注意力python类

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        # 定义 Q，K，V矩阵
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    # 前向传播
    def forward(self, x):
        # 计算查询向量， 键向量，值向量，即 QKV对给定向量x执行变换得到=> 查询，键以及值向量
        # 如 x.shape=(1,3), W_key.shape=(3,2), 则 (keys,queries,values).shape=(1,2)
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        # 通过词元x的查询向量与所有词元键向量组成矩阵的矩阵乘法： 计算所有词元对x的的注意力分数(向量相似性， x点积x_i, i~n)
        # 如 queries.shape=(1,2) , keys.shape=(1,2), 则 attention_scores.shape=(1,1)
        attention_scores = queries @ keys.T # omega
        # 把注意力分数转换为注意力权重并归一化
        attention_scores_weights = torch.softmax(attention_scores/keys.shape[-1] ** 0.5, dim=-1) # 归一化
        # 通过对值向量进行加权求和来计算上下文向量: 其中， 注意力权重作为加权因子， 用于权衡每个值向量的重要性。
        context_vector = attention_scores_weights @ values  # 创建上下文向量
        return context_vector
