import torch
import torch.nn as nn

## 标题： 实现一个简化的因果注意力类 (Causal Attention)
# 使用因果注意力与dropout修改自注意力类，修改后的类将成为开发多头注意力的基础
# 而多头注意力是我们最终实现的注意力类

class CausalAttention(torch.nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        # 定义3个权重矩阵, W_q, W_k, W_v
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        # 与之前的注意力类相比，多了一个dropout层
        self.dropout = nn.Dropout(dropout)

        # 这段代码在创建因果注意力掩码（causal mask），作用是让模型在处理某个词时看不到它后面的词。它常见于 GPT 这类自回归模型的注意力层。
        # triu 是 "triangle upper"，只保留上三角，其余置 0。diagonal=1 表示从主对角线往上一格开始保留，所以主对角线本身也是 0：
        # [[0, 1, 1, 1],
        #  [0, 0, 1, 1],
        #  [0, 0, 0, 1],
        #  [0, 0, 0, 0]]
        # self.register_buffer('mask', ...)：把矩阵注册为模块的 buffer，之后用 self.mask 访问。
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length),
            diagonal=1)
        )

    # 前向传播
    def forward(self, batch):
        # batch批量输入是三维张量，其中包含 b 个输入文本，每个文本有 num_tokens 个词元，每个词元是一个【d_in】维的嵌入向量。
        b, num_tokens, d_in = batch.shape
        print("batch.shape = ", batch.shape)

        # 计算批量输入中每个批量的所有词元的向量，包括键,查询，值向量
        keys = self.W_key(batch)
        queries = self.W_query(batch)
        values = self.W_value(batch)
        print("keys.shape = ", keys.shape, ", queries.shape = ", queries.shape, ", values.shape = ", values.shape)
        # keys.shape =  torch.Size([2, 6, 2]) , queries.shape =  torch.Size([2, 6, 2]) , values.shape =  torch.Size([2, 6, 2])

        # 将维度1与维度2转置， 将批维度保持在第一个位置（0）
        attention_scores = queries @ keys.transpose(1, 2)
        print("keys.transpose(1, 2).shape = ", keys.transpose(1, 2).shape, ", attention_scores.shape = ", attention_scores.shape)
        # keys.transpose(1, 2).shape =  torch.Size([2, 2, 6]) , attention_scores.shape =  torch.Size([2, 6, 6])

        print("========== masked_fill_之前， attention_scores = ", attention_scores)

        # 在pytorch中， 所有以下划线结尾的操作都会直接作用于原数据， 从而减少不必要的内存复制
        # 把注意力分数中"未来位置"的值改成负无穷，让当前词无法关注它后面的词。
        # self.mask 来自 self.register_buffer('mask',*) 定义
        # self.mask.bool()：把之前的 0/1 矩阵转成布尔值
        # [:num_tokens, :num_tokens]：只截取左上角和当前输入一样大的部分。比如 context_length 是 1024，但这次只输入了 3 个词，就只取 3×3。
        # masked_fill_(条件, 值)：在条件为 True 的位置填入指定值。末尾的下划线 _ 表示原地操作，直接修改 attention_scores，不用写 attention_scores = ...。
        attention_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )

        print("========== masked_fill_之后， attention_scores = ", attention_scores)

        # 计算注意力权重
        attention_scores_weights = torch.softmax(
            attention_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        # 对注意力权重执行dropout， 随机忽略隐藏层单元，避免过拟合
        attention_scores_weights = self.dropout(attention_scores_weights)
        context_vector = attention_scores_weights @ values
        return context_vector