import torch
import torch.nn as nn

# 把 MultiHeadAttentionWrapper 和 CausalAttention 合并为 多头注意力类
# 高效的多头注意力类
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        # before assert: d_out =  2  num_heads =  2
        print("before assert: d_out = ", d_out, " num_heads = ", num_heads)
        super().__init__()
        assert ((d_out % num_heads == 0), "d_out must be divisible by num_heads")

        self.d_out = d_out
        self.num_heads = num_heads

        # 减少投影维度以匹配所需的输出维度， 计算注意力头的维度
        # //：Python 的整数除法/向下取整除法
        self.head_dim = d_out // num_heads
        print("self.d_out = ", self.d_out, " self.num_heads = ", self.num_heads, " self.head_dim = ", self.head_dim)
        # self.d_out =  2  self.num_heads =  2  self.head_dim =  1

        # 初始化查询，键，值权重线性变换层, shape=(d_in,d_out)=(3,2)
        # 定义一个线性变换层，通常用于注意力机制中把输入特征投影成 Query（查询向量）， Key(键向量)， Value(值向量)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 使用一个线性层来组合头的输出
        self.out_proj = nn.Linear(d_out, d_out)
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
        # 张量形状： (size_batch, num_tokens, d_in)=(2,6,3)
        # size_batch:批次个数(一次处理的样本个数), num_tokens:每个样本的token数, d_in:每个token的嵌入维度
        # batch_inputs.shape =  torch.Size([2, 6, 3])
        size_batch, num_tokens, d_in = batch_input.shape
        print("batch_input.shape = ", batch_input.shape)

        # 通过线性变换层(W_key,W_query,W_value) 计算键，查询，值向量矩阵
        keys = self.W_key(batch_input)
        queries = self.W_query(batch_input)
        values = self.W_value(batch_input)
        print("view操作前： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)
        # view操作前： keys.shape =  torch.Size([2, 6, 2])  queries.shape =  torch.Size([2, 6, 2])  values.shape =  torch.Size([2, 6, 2])

        # 通过添加一个 num_heads 维度来隐式分割矩阵
        # 然后展开最后一个维度(d_out 展开为2个维度 num_heads, head_dim)：
        #       (size_batch, num_tokens, d_out) -> (size_batch, num_tokens, num_heads, head_dim)
        #       (2, 6, 2) -> (2, 6, 2, 1)
        # view 是 PyTorch 中不改变数据、只改变形状的操作(类似 NumPy 的 reshape)。它把 keys 从原来的形状重新解释为一个 4 维张量:
            # size_batch	: batch大小(一次处理的样本个数)=2
            # num_tokens: 序列长度(每个样本的token数)=6
            # self.num_heads: 注意力头数量=2
            # self.head_dim: 每个头的向量维度=1
        keys = keys.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        print("view操作后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)
        # view操作后： keys.shape = torch.Size([2, 6, 2, 1])
        # queries.shape = torch.Size([2, 6, 2, 1])
        # values.shape = torch.Size([2, 6, 2, 1])

        print("========== keys.transpose(1, 2) 转置前： keys = ", keys)
        # 转置： 从形状 (size_batch, num_tokens, num_heads, head_dim) -> (size_batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        print("transpose(1, 2)转置后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ",
              values.shape)
        # transpose(1, 2)
        # 转置后： keys.shape = torch.Size([2, 2, 6, 1])
        # 转置后：queries.shape = torch.Size([2, 2, 6, 1])
        # 转置后： values.shape = torch.Size([2, 2, 6, 1])
        print("========== keys.transpose(1, 2) 转置后： keys = ", keys)

        # 使用张量乘法, 计算每个头的点积(注意力分数)
        attention_score = queries @ keys.transpose(2, 3) # (2,2,6,1) @ (2,2,1,6) => (2,2,6,6)
        print("attention_score.shape = ", attention_score.shape) # torch.Size([2, 2, 6, 6])

        # 被截断为词元数量的掩码
        #  把之前的 0/1 矩阵转成布尔值，1 变 True（要遮住），0 变 False（保留）。
        # [:num_tokens,:num_tokens]：只截取左上角和当前输入一样大的部分。
        #   比如 context_length 是1024，但这次只输入了3个词，就只取3×3。
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        print("mask_bool = ", mask_bool)
        # mask_bool = tensor([[False, True, True, True, True, True],
        #                     [False, False, True, True, True, True],
        #                     [False, False, False, True, True, True],
        #                     [False, False, False, False, True, True],
        #                     [False, False, False, False, False, True],
        #                     [False, False, False, False, False, False]])

        # 使用掩码来填充注意力分数
        attention_score.masked_fill_(mask_bool, -torch.inf)
        print("掩码后的attention_score = ", attention_score) # attention_score.shape=(2,2,6,6)
        # 掩码后的attention_score = tensor([[[[0.2029, -inf, -inf, -inf, -inf, -inf],
        #                                     [0.1734, 0.2631, -inf, -inf, -inf, -inf],
        #                                     [0.1730, 0.2625, 0.2601, -inf, -inf, -inf],
        #                                     [0.0777, 0.1179, 0.1168, 0.0648, -inf, -inf],
        #                                     [0.1178, 0.1787, 0.1770, 0.0983, 0.0973, -inf],
        #                                     [0.0885, 0.1343, 0.1330, 0.0738, 0.0731, 0.0908]],
        #
        #                                    [[0.1081, -inf, -inf, -inf, -inf, -inf],
        #                                     [-0.0079, -0.0029, -inf, -inf, -inf, -inf],
        #                                     [-0.0063, -0.0023, -0.0025, -inf, -inf, -inf],
        #                                     [-0.0267, -0.0099, -0.0104, -0.0005, -inf, -inf],
        #                                     [0.0237, 0.0088, 0.0092, 0.0004, 0.0148, -inf],
        #                                     [-0.0409, -0.0151, -0.0159, -0.0008, -0.0254, 0.0058]]],
        #
        #                                   [[[0.2029, -inf, -inf, -inf, -inf, -inf],
        #                                     [0.1734, 0.2631, -inf, -inf, -inf, -inf],
        #                                     [0.1730, 0.2625, 0.2601, -inf, -inf, -inf],
        #                                     [0.0777, 0.1179, 0.1168, 0.0648, -inf, -inf],
        #                                     [0.1178, 0.1787, 0.1770, 0.0983, 0.0973, -inf],
        #                                     [0.0885, 0.1343, 0.1330, 0.0738, 0.0731, 0.0908]],
        #
        #                                    [[0.1081, -inf, -inf, -inf, -inf, -inf],
        #                                     [-0.0079, -0.0029, -inf, -inf, -inf, -inf],
        #                                     [-0.0063, -0.0023, -0.0025, -inf, -inf, -inf],
        #                                     [-0.0267, -0.0099, -0.0104, -0.0005, -inf, -inf],
        #                                     [0.0237, 0.0088, 0.0092, 0.0004, 0.0148, -inf],
        #                                     [-0.0409, -0.0151, -0.0159, -0.0008, -0.0254, 0.0058]]]],
        #                                  grad_fn= < MaskedFillBackward0 >)
        # 对注意力分数做归一化并做丢失dropout处理
        attention_score_weights = torch.softmax(attention_score / keys.shape[-1] ** 0.5, dim=-1)
        print("掩码后的注意力分数权重-attention_score_weights = ", attention_score_weights)
        # 掩码后的注意力分数权重 - attention_score_weights = tensor([[[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #                                                              [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #                                                              [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #
        #                                                             [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4988, 0.5012, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3325, 0.3338, 0.3337, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2463, 0.2505, 0.2504, 0.2528, 0.0000, 0.0000],
        #                                                              [0.2025, 0.1995, 0.1996, 0.1978, 0.2007, 0.0000],
        #                                                              [0.1625, 0.1667, 0.1666, 0.1691, 0.1650, 0.1702]]],
        #
        #                                                            [[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #                                                              [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #                                                              [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #
        #                                                             [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4988, 0.5012, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3325, 0.3338, 0.3337, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2463, 0.2505, 0.2504, 0.2528, 0.0000, 0.0000],
        #                                                              [0.2025, 0.1995, 0.1996, 0.1978, 0.2007, 0.0000],
        #                                                              [0.1625, 0.1667, 0.1666, 0.1691, 0.1650,
        #                                                               0.1702]]]],
        #                                                           grad_fn= < SoftmaxBackward0 >)

        attention_score_weights = self.dropout(attention_score_weights)
        print("掩码后的注意力分数权重执行dropout后： attention_score_weights = ", attention_score_weights)
        # 掩码后的注意力分数权重dropout后： attention_score_weights = tensor(
        #     [[[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #        [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #        [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #        [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #        [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #        [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #        ..........共6个

        # (2,2,6,6) @ (2,2,6,1) => (2,2,6,1)
        # (2,2,6,1).transpose(1,2) => (2,6,2,1) ; 即 context_vector.shape => (2,6,2,1)
        context_vector = (attention_score_weights @ values).transpose(1, 2)
        print("contiguous().view()之前： context_vector = ", context_vector)
        # contiguous().view()
        # 之前： context_vector = tensor(
        #     [
        #         [
        #             [
        #                 [-0.4519],
        #                 [0.2216]
        #             ],
        #
        #             [[-0.5889],
        #              [0.0122]],
        #
        #             [[-0.6313],
        #              [-0.0576]],
        #
        #             [[-0.5685],
        #              [-0.0832]],
        #
        #             [[-0.5541],
        #              [-0.0964]],
        #
        #             [[-0.5311],
        #              [-0.1077]]
        #         ],
        #
        #         [
        #             [[-0.4519],
        #              [0.2216]],
        #
        #             [[-0.5889],
        #              [0.0122]],
        #
        #             [[-0.6313],
        #              [-0.0576]],
        #
        #             [[-0.5685],
        #              [-0.0832]],
        #
        #             [[-0.5541],
        #              [-0.0964]],
        #
        #             [[-0.5311],
        #              [-0.1077]]
        #         ]
        #     ], grad_fn= < TransposeBackward0 >
        # )

        # context_vector.contiguous().view(size_batch, num_tokens, self.d_out) :
        #   把 `context_vector` 变成连续内存，再重新塑形为 `[batch 大小, token 数量, 输出维度]` 这个三维张量 (2,6,2)。
        #   .contiguous(): PyTorch 的张量可能逻辑上是某个形状，但内存不是一整块连续的（比如经过转置、切片后）。
        #       `contiguous()` 会返回一份内存排布连续的张量；后面 `view` 要求张量内存连续，否则报错。
        #   .view(): 是重塑（reshape）操作，不拷贝数据（前提是连续），只是改张量的形状视图：

        # 组合头： 其中 self.d_out = self.num_heads * self.head_dim
        # contiguous().view()之前： context_vector.shape => (2,6,2,1)
        context_vector = context_vector.contiguous().view(size_batch, num_tokens, self.d_out)
        print("contiguous().view()之后： context_vector = ", context_vector)
        # contiguous().view()之后： context_vector.shape => (2,6,2)

        # contiguous().view()之后： context_vector = tensor([[[-0.4519, 0.2216],
        #                                 [-0.5889, 0.0122],
        #                                 [-0.6313, -0.0576],
        #                                 [-0.5685, -0.0832],
        #                                 [-0.5541, -0.0964],
        #                                 [-0.5311, -0.1077]],
        #
        #                                [[-0.4519, 0.2216],
        #                                 [-0.5889, 0.0122],
        #                                 [-0.6313, -0.0576],
        #                                 [-0.5685, -0.0832],
        #                                 [-0.5541, -0.0964],
        #                                 [-0.5311, -0.1077]]], grad_fn= < ViewBackward0 >)

        # 添加一个可选的线性投影
        context_vector = self.out_proj(context_vector)
        print("添加一个可选的线性投影后, context_vector = ", context_vector) # (2,6,2)
        return context_vector

    # 添加一个可选的线性投影后, context_vector = tensor([[[0.3190, 0.4858],
    #                                                     [0.2943, 0.3897],
    #                                                     [0.2856, 0.3593],
    #                                                     [0.2693, 0.3873],
    #                                                     [0.2639, 0.3928],
    #                                                     [0.2575, 0.4028]],
    #
    #                                                    [[0.3190, 0.4858],
    #                                                     [0.2943, 0.3897],
    #                                                     [0.2856, 0.3593],
    #                                                     [0.2693, 0.3873],
    #                                                     [0.2639, 0.3928],
    #                                                     [0.2575, 0.4028]]], grad_fn= < UnsafeViewBackward0 >)