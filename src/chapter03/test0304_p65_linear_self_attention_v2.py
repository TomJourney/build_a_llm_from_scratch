import torch
import torch.nn as nn
# 标题： 使用Pytorch线性层的自注意力类

# 使用 PyTorch 的 nn.Linear 层来进一步优化 SelfAttention_v1 的实现
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    # 前向传播
    # inputs: 表示所有词元向量
    def forward(self, inputs):
        keys = self.W_key(inputs)       # 使用 W_k权重矩阵 对所有词元进行线性变换得到 键矩阵 => (6,2)
        queries = self.W_query(inputs)  # 使用 W_q权重矩阵 对所有词元进行线性变换得到 查询矩阵 => (6,2)
        values = self.W_value(inputs)   # 使用 W_v权重矩阵 对所有词元进行线性变换得到 值矩阵 => (6,2)
        # 通过键矩阵对查询矩阵(所有词元的查询向量) 执行线性变量 得到 所有词元对每个词元的注意力分数 => (6,6)
        attention_scores = queries @ keys.T
        # 对注意力分数归一化得到所有词元的 注意力权重 => (6,6)
        attention_scores_weights = torch.softmax(attention_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 使用值矩阵对 注意力权重执行线性变换， 得到上下文向量 => (6,2)
        context_vector = attention_scores_weights @ values
        print("\n========== 我是分割线 start ==========")
        print("inputs = ", inputs)
        print("keys.shape = ", keys.shape, "; questions.shape = ", queries.shape, "; values.shape = ", values.shape)
        print("attention_scores.shape = ", attention_scores.shape)
        print("attention_scores_weights.shape = ", attention_scores_weights.shape, "; context_vector = ",
              context_vector.shape)
        print("\n========== 我是分割线 end ==========\n")
        return context_vector

# ========== 我是分割线 start ==========
# inputs =  tensor([[0.4300, 0.1500, 0.8900],
#         [0.5500, 0.8700, 0.6600],
#         [0.5700, 0.8500, 0.6400],
#         [0.2200, 0.5800, 0.3300],
#         [0.7700, 0.2500, 0.1000],
#         [0.0500, 0.8000, 0.5500]])
# keys.shape =  torch.Size([6, 2]) ; questions.shape =  torch.Size([6, 2]) ; values.shape =  torch.Size([6, 2])
# attention_scores.shape =  torch.Size([6, 6])
# attention_scores_weights.shape =  torch.Size([6, 6]) ; context_vector =  torch.Size([6, 2])
#
# ========== 我是分割线 end ==========