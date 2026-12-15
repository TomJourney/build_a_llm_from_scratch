import torch
import torch.nn as nn

# 占位GPT模型
class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # nn.Embedding() 是 PyTorch 里的嵌入层，作用是把整数编号变成向量。
        # 它本质上是一张可以训练的查找表：给它一个编号，它返回表里对应的那一行。
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # 如 shape=(50257,768)
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # 如 shape=(1024,768)
        self.drop_emb = nn.Dropout(cfg["drop_rate"]) # 随意隐藏率

        # 这行代码的意思是：把 n_layers 个 Transformer 块按顺序串起来，存为 self.trf_blocks。
        #  nn.Sequential 要求模块一个个传进去，不能直接传列表：
        #  nn.Sequential(*[a, b, c])   # 等价于 nn.Sequential(a, b, c)
        #  nn.Sequential：按顺序执行；
        #    之后只需写一行：x = self.trf_blocks(x) ; 就等价于
        #     for block in self.trf_blocks:
        #       x = block(x)  # 上一层的输出是下一层的输入; 数据流向是：x → 块1 → 块2 → 块3 → 输出
        # 使用占位符替换 DummyTransformerBlock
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
    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape # 读取句子数和句子长度
        tok_embeds = self.tok_emb(in_idx) # 词编号 → 词向量（是什么词）
        # 位置编号 0 到 seq_len-1 → 位置向量（在第几个位置）
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        # Dropout：训练时随机置零一部分值，防止过拟合
        x = self.drop_emb(x)
        # 依次通过多个 Transformer 块
        x = self.trf_blocks(x)
        # 层归一化，让数值稳定
        x = self.final_norm(x)
        # 线性层，把向量映射到整个词表
        logits = self.out_head(x)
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
