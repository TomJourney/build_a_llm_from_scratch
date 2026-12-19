import torch
import torch.nn as nn

# 占位GPT模型
class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # nn.Embedding() 是 PyTorch 里的嵌入层，作用是把整数编号变成向量。
        # 它本质上是一张可以训练的查找表：给它一个编号，它返回表里对应的那一行。
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # 词汇表嵌入, shape=(50257,768)
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # 如 单个句子的位置嵌入， shape=(1024,768)
        self.drop_emb = nn.Dropout(cfg["drop_rate"]) # 随意隐藏率

        # 这行代码的意思是：把 n_layers 个 Transformer 块按顺序串起来，存为 self.trf_blocks。
        #  nn.Sequential 要求模块一个个传进去，不能直接传列表：
        #  nn.Sequential(*[a, b, c])   # 等价于 nn.Sequential(a, b, c)
        #  nn.Sequential：按顺序执行；
        #    之后只需写一行：x = self.trf_blocks(x) ; 就等价于
        #     for block in self.trf_blocks:
        #       x = block(x)  # 上一层的输出是下一层的输入; 数据流向是：x → 块1 → 块2 → 块3 → 输出
        # 使用占位符替换 DummyTransformerBlock

        # 创建 n_layers 个Transformer块
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg)
              for _ in range(cfg["n_layers"])
              ]
        )
        # 使用占位符替换 DummyLayerNorm-层归一化
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    # forward 方法描述了数据在模型中的处理流程：
    #   它首先计算输入索引的词元和位置嵌入，
    #   然后应用 dropout，
    #   接着通过 Transformer 块处理数据，再应用归一化，
    #   最后使用线性输出层生 成 logits。

    ## 这是 GPT 模型的前向传播函数：输入一批词的编号，输出每个位置上"下一个词"的打分。
    def forward(self, input_batch):
        batch_size, seq_len = input_batch.shape #  batch_size=句子数 ,seq_len=句子长度(单句子的词元数)
        print("input_batch = ", input_batch)
        # input_batch = tensor([[6109, 3626, 6100, 345],
        #                   [6109, 1110, 6622, 257]])

        tok_embeds = self.tok_emb(input_batch) # 词编号 → 词向量（词元嵌入向量） => 类似于查找
        print("tok_embeds.shape = ", tok_embeds.shape) # torch.Size([2, 4, 768])
        print("tok_embeds = ", tok_embeds)
        # tok_embeds = tensor([[[1.6146, 2.1622, 1.2770, ..., 0.0111, -1.1353, -0.2450],
        #                       [-1.6020, -1.3996, 0.4308, ..., 0.0913, -0.0614, -0.0538],
        #                       [0.7265, 1.0869, -0.2251, ..., -0.0742, 0.1081, 0.9774],
        #                       [-0.4047, -0.0914, -1.5747, ..., -1.5130, 0.4232, 0.5841]],
        #
        #                      [[1.6146, 2.1622, 1.2770, ..., 0.0111, -1.1353, -0.2450],
        #                       [-0.7858, 0.0101, 1.2537, ..., -0.2667, -0.7853, 1.3047],
        #                       [1.8873, 0.7559, -0.1797, ..., -0.0418, -0.4365, -0.3167],
        #                       [1.2758, -0.2896, 0.9539, ..., 0.3405, -1.0636, -0.0674]]],
        #                     grad_fn= < EmbeddingBackward0 >)

        # 位置编号 0 到 seq_len-1 → 位置向量（在第几个位置）
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=input_batch.device)
        )
        print("pos_embeds.shape = ", pos_embeds.shape)
        print("pos_embeds = ", pos_embeds) # torch.Size([4, 768])
        # pos_embeds = tensor([[0.8769, 0.2550, 0.8441, ..., -1.0354, 1.3085, 1.7957],
        #         [-1.0029, 0.0995, 1.2459, ..., 1.5453, -0.1126, -1.5197],
        #         [1.3317, 0.7561, 0.9077, ..., 0.0830, 1.8336, -2.2225],
        #         [-1.2565, -2.0294, -1.3685, ..., 1.8521, 0.5519, 0.8279]],
        #        grad_fn= < EmbeddingBackward0 >)

        # 广播相加： 词向量与位置向量相加
        # pos_embeds 会通过广播机制自动加到 batch 中每个样本上,
        x = tok_embeds + pos_embeds # shape=(2,4,768)

        # Dropout：训练时随机置零一部分值，防止过拟合
        x = self.drop_emb(x)
        # 依次通过多个 Transformer 块
        x = self.trf_blocks(x)

        # 层归一化，让数值稳定， 得到注意力权重
        x = self.final_norm(x)

        # 线性层，把向量映射到整个词表(词汇表所有词元的权重矩阵对目标向量执行线性变换)
        logits = self.out_head(x) # shape=(2,4,768) => (2,4,50257)
        return logits
         # 补充：生成文本时，通常只取最后一个位置的打分来预测下一个词：
         #   next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)   # [batch_size, 1]

# 一个简单的占位符类，稍后将被真正的 TransformerBlock 替换
class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        return x

# 一个简单的占位符类，稍后将被真正的 层归一化 替换
class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()

    def forward(self, x):
        return x