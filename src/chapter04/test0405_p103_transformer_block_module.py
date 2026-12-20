import torch.nn as nn

from src.chapter03.test0306_p78_multi_head_attention_module import MultiHeadAttention
from src.chapter04.test0402_p90_layer_norm_module import LayerNorm
from src.chapter04.test0403_p96_feed_forward_module import FeedForward

# 定义Transformer块类
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = MultiHeadAttention(
            d_in=cfg["emb_dim"], # 词元嵌入维度
            d_out=cfg["emb_dim"], # 词元嵌入维度
            context_length=cfg["context_length"], # 单句子的词元数
            num_heads=cfg["n_heads"], # 注意力头数
            dropout=cfg["drop_rate"], # 随机丢弃率
            qkv_bias=cfg["qkv_bias"] # 是否有偏置
        )
        self.feed_forward = FeedForward(cfg) # 前馈神经网络
        self.layer_norm1 = LayerNorm(cfg["emb_dim"]) # 归一化层1
        self.layer_norm2 = LayerNorm(cfg["emb_dim"]) # 归一化层2
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"]) # dropout丢弃层

    def forward(self, batch_inputs):
        # 在注意力块中添加快捷连接
        shortcut = batch_inputs
        # 1. 层归一化
        batch_inputs = self.layer_norm1(batch_inputs)
        # 2. 多头注意力机制
        batch_inputs = self.attention(batch_inputs)
        # 3. 丢弃部分权值，防止过拟合
        batch_inputs = self.drop_shortcut(batch_inputs)
        # 把原始输入添加回来
        batch_inputs = batch_inputs + shortcut

        # 在前馈层中添加快捷连接
        shortcut = batch_inputs
        # 1. 层归一化
        batch_inputs = self.layer_norm2(batch_inputs)
        # 2. 前馈神经网络
        batch_inputs = self.feed_forward(batch_inputs)
        # 3. 丢弃部分权值，防止过拟合
        batch_inputs = self.drop_shortcut(batch_inputs)
        # 把原始输入添加回来
        batch_inputs = batch_inputs + shortcut
        return batch_inputs
