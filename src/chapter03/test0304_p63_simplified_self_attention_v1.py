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
        # W_query/W_key/W_value.shape = (3, 2)

    # 前向传播
    # inputs表示所有词元向量(行向量)
    def forward(self, inputs):
        # 步骤1： 执行矩阵向量乘法计算查询向量， 键向量，值向量，即 QKV对给定向量x执行变换得到=> 查询，键以及值向量
        # 如 inputs.shape=(6,3), W_key.shape=(3,2), 则 (keys,queries,values).shape=(6,2)
        keys = inputs @ self.W_key  # => keys.shape = (6,2)
        queries = inputs @ self.W_query # => queries.shape = (6,2)
        values = inputs @ self.W_value # => values.shape = (6,2)
        # 通过把 词元x的查询向量queries 与 所有词元键向量矩阵 执行矩阵乘法： 得到所有词元对x的的注意力分数(向量相似性， x点积x_i, i~n)
        # attention_scores.shape=(6,6)
        attention_scores = queries @ keys.T
        # 把注意力分数转换为注意力权重并归一化
        # attention_scores_weights.shape = (6,6)
        attention_scores_weights = torch.softmax(attention_scores/keys.shape[-1] ** 0.5, dim=-1) # 归一化
        # 通过对值向量进行加权求和来计算上下文向量: 其中， 注意力权重作为加权因子， 用于权衡每个值向量的重要性。
        # 创建上下文向量： context_vector.shape = (6,2)
        context_vector = attention_scores_weights @ values
        print("\n========== 我是分割线 start ==========")
        print("inputs = ", inputs)
        print("keys.shape = ", keys.shape, "; questions.shape = ", queries.shape, "; values.shape = ", values.shape)
        print("attention_scores.shape = ", attention_scores.shape)
        print("attention_scores_weights.shape = ", attention_scores_weights.shape, "; context_vector = ", context_vector.shape)
        print("\n========== 我是分割线 end ==========\n")
        return context_vector
