import torch
import torch.nn as nn

# 把 MultiHeadAttentionWrapper 和 CausalAttention 合并为 多头注意力类
# 高效的多头注意力类
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert ((d_out % num_heads == 0), "d_out must be divisible by num_heads")

        self.d_out = d_out
        self.num_heads = num_heads

        # 减少投影维度以匹配所需的输出维度， 计算注意力头的维度
        # //：Python 的整数除法/向下取整除法
        self.head_dim = d_out // num_heads
        print("self.d_out = ", self.d_out, " self.num_heads = ", self.num_heads, " self.head_dim = ", self.head_dim)

        # 初始化查询，键，值权重矩阵(shape=3,2)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        print("self.W_query.shape = ", self.W_query.shape, " self.W_key.shape = ", self.W_key.shape, " self.W_value.shape = ", self.W_value.shape)

        # 使用一个线性层来组合头的输出
        self.out_proj = nn.Linear(d_out, d_out)
        print("self.out_proj.shape = ", self.out_proj.shape)
        # 参数dropout，指丢弃比例，如0.5，丢弃50%
        self.dropout = nn.Dropout(dropout)

        # 它在模块中注册一个名为 mask 的缓冲区，内容是一个上三角矩阵，用来做因果掩码（causal mask），防止注意力“看到未来的 token”。
        # torch.triu:  表示保留主对角线右上方（不含主对角线）的元素(1)，其余置 0;
        # [[0, 1, 1, 1],
        #  [0, 0, 1, 1],
        #  [0, 0, 0, 1],
        #  [0, 0, 0, 0]]
        self.register_buffer("mask",
                             torch.triu(torch.ones(context_length, context_length), diagonal=1)
                             )
    # 前向传播
    def forward(self, batch_input):
        # 张量形状： (size_batch, num_tokens, d_in)
        # size_batch:批次个数(一次处理的样本个数), num_tokens:每个样本的token数, d_in:每个token的嵌入维度
        size_batch, num_tokens, d_in = batch_input.shape
        print("batch_input.shape = ", batch_input.shape)
        # 计算键，查询，值向量矩阵
        keys = self.W_key(batch_input)
        queries = self.W_query(batch_input)
        values = self.W_value(batch_input)
        print("view操作前： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)

        # 通过添加一个 num_heads 维度来隐式分割矩阵
        # 然后展开最后一个维度(d_out 展开为2个维度 num_heads, head_dim)：
        #       (size_batch, num_tokens, d_out) -> (size_batch, num_tokens, num_heads, head_dim)
        # view 是 PyTorch 中不改变数据、只改变形状的操作(类似 NumPy 的 reshape)。它把 keys 从原来的形状重新解释为一个 4 维张量:
            # size_batch	: batch大小(一次处理多少条样本)
            # num_tokens: 序列长度(每条样本有多少个 token)
            # self.num_heads: 注意力头数量
            # self.head_dim: 每个头的向量维度
        keys = keys.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        print("view操作后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)

        # 转置： 从形状 (size_batch, num_tokens, num_heads, head_dim) -> (size_batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        print("transpose(1, 2)转置后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ",
              values.shape)

        # 计算每个头的点积(注意力分数)
        attention_score = queries @ keys.transpose(2, 3)
        print("attention_score = ", attention_score)

        # 被截断为词元数量的掩码
        #  把之前的 0/1 矩阵转成布尔值，1 变 True（要遮住），0 变 False（保留）。
        # [:num_tokens,:num_tokens]：只截取左上角和当前输入一样大的部分。
        #   比如 context_length 是1024，但这次只输入了3个词，就只取3×3。
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        print("mask_bool = ", mask_bool)
        # 使用掩码来填充注意力分数
        attention_score.masked_fill_(mask_bool, -torch.inf)
        print("掩码后的attention_score = ", attention_score)
        # 对注意力分数做归一化并做丢失dropout处理
        attention_score_weights = torch.softmax(attention_score / keys.shape[-1] ** 0.5, dim=-1)
        print("掩码后的注意力分数权重-attention_score_weights = ", attention_score_weights)

        attention_score_weights = self.dropout(attention_score_weights)
        print("掩码后的注意力分数权重dropout后： attention_score_weights = ", attention_score_weights)

        # 张量形状: (b, num_tokens, n_heads, head_dim)
        context_vector = (attention_score_weights @ values).transpose(1, 2)
        print("contiguous().view()之前： context_vector = ", context_vector)

        # 组合头： 其中 self.d_out = self.num_heads * self.head_dim
        context_vector = context_vector.contiguous().view(size_batch, num_tokens, self.d_out)
        print("contiguous().view()之后： context_vector = ", context_vector)

        # 添加一个可选的线性投影
        context_vector = self.out_proj(context_vector)
        print("添加一个可选的线性投影后, context_vector = ", context_vector)
        return context_vector