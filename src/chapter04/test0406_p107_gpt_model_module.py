import torch
import torch.nn as nn
from src.chapter04.test0405_p103_transformer_block_module import TransformerBlock
from src.chapter04.test0402_p90_layer_norm_module import LayerNorm

# GPT模型架构的实现
class DiyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # 词汇表嵌入层，每个词元对应一个行嵌入向量
        self.token_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # shape=(50257, 768)

        # 上下文词元嵌入层（或单句子嵌入层），每个位置对应一个行嵌入向量
        # context_length 表示单样本（或单句子）的词元数，是固定的
        # 若单句子长度超过上下文固定长度，则对句子进行截取，也可以理解为把单句子词元划分为长度固定的多个句子向量或数组，每个元素或每个行向量代表一个词元
        self.position_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # shape=(1024, 768)
        # 随机失活嵌入层或dropout层
        self.dropout_emb = nn.Dropout(cfg["drop_rate"])

        # Transformer块的顺序栈，其层数与cfg指定的层数相同
        # 堆叠 n_layers 个 Transformer块
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        # 层归一化
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # 无偏置的线性输出头，把Transformer的输出投射到分词器的词汇空间，为词汇中的每个词元生成分数
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    # 前向传播
    def forward(self, batch_inputs):
        batch_size, sequence_length = batch_inputs.shape
        # 输入的批量句子，通过词汇表嵌入层转为嵌入向量
        token_embs = self.token_emb(batch_inputs)
        print("batch_inputs", batch_inputs)

        # 计算位置嵌入
        # 生成位置嵌入：torch.arrange()生成整数序列张量 [0, 1, 2, ..., seq_len-1],代表输入序列中每个 token 的位置编号 pos_sequence;
        # 传入pos_sequence，使用位置嵌入层生成 每个序列元素的位置嵌入向量
        # sequence_length 是单句子词元个数，需要小于等于context_length，否则报错
        position_embs = self.position_emb(
            torch.arange(sequence_length, device=batch_inputs.device)
        )
        # pos_embeds 会通过广播机制自动加到 batch 中每个样本上
        x = token_embs + position_embs
        x = self.dropout_emb(x)

        # 执行 n_layers 个 Transformer块(每个Transformer块包括：掩码多头注意力+前馈层)
        x = self.transformer_blocks(x)

        # 最终层归一化，计算注意力分数权重
        x = self.final_norm(x)

        # logits表示下一个词元的非归一化概率
        logits = self.out_head(x)
        return logits
