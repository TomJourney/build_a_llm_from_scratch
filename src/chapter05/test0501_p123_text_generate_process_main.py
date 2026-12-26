import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import token_ids_to_text

print("\n\n===使用python字典指定gpt模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model.eval()

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 文本生成过程-测试案例
inputs = torch.tensor(
    [
        [16833, 3626, 6100],  # every effort moves
        [40, 1107, 588]  # I really like
    ]
)
# 与输入匹配，targets是我们期待生成的词元id
expect_targets = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1：为2个输入示例计算logits向量（logits表示词汇表中每个词元的概率分布的向量）
with torch.no_grad():
    logits = diy_gpt_model(inputs)
# 步骤2： 计算每个词元的概率
probability_score = torch.softmax(logits, dim=-1)

# 步骤3+步骤4： 使用argmax函数计算概率值最高的索引位置(索引位置就是token的id)
token_ids = torch.argmax(probability_score, dim=-1, keepdim=True)

# 步骤5：把词元id转换回文本
predict_token_ids = token_ids[0].flatten()
predict_text = token_ids_to_text(predict_token_ids, tokenizer)
expect_target_text = token_ids_to_text(expect_targets[0], tokenizer)

print("===== 打印与目标词元对应的初始 softmax 概率 分数 ===== ")
print("probability_score = ", probability_score)
text_idx = 0
target_probas_1 = probability_score[text_idx, [0, 1, 2], expect_targets[text_idx]]
print("Text 1:", target_probas_1)

text_idx = 1
target_probas_2 = probability_score[text_idx, [0, 1, 2], expect_targets[text_idx]]
print("Text 2:", target_probas_2)

# probability_score =  tensor([[[1.8849e-05, 1.5172e-05, 1.1687e-05,  ..., 2.2409e-05,
#           6.9776e-06, 1.8776e-05],
#          [9.1569e-06, 1.0062e-05, 7.8786e-06,  ..., 2.9090e-05,
#           6.0103e-06, 1.3571e-05],
#          [2.9877e-05, 8.8507e-06, 1.5741e-05,  ..., 3.5456e-05,
#           1.4094e-05, 1.3526e-05]],
#
#         [[1.2561e-05, 2.0537e-05, 1.4332e-05,  ..., 1.0389e-05,
#           3.4784e-05, 1.4239e-05],
#          [7.2731e-06, 1.7864e-05, 1.0565e-05,  ..., 2.1206e-05,
#           1.1390e-05, 1.5559e-05],
#          [2.9496e-05, 3.3605e-05, 4.1029e-05,  ..., 6.5249e-06,
#           5.8203e-05, 1.3698e-05]]])
# Text 1: tensor([7.4541e-05, 3.1061e-05, 1.1563e-05])
# Text 2: tensor([1.0337e-05, 5.6776e-05, 4.7559e-06])

# ========== 关键点是后两个索引是一一配对的，而不是两两组合。假设 expect_targets[0] = [25, 7, 93]，那么：
# probability_score[0, [0, 1, 2], [25, 7, 93]]
# 等价于：
# [
#     probability_score[0, 0, 25],  # 位置0上，token 25 的概率
#     probability_score[0, 1, 7],   # 位置1上，token 7 的概率
#     probability_score[0, 2, 93],  # 位置2上，token 93 的概率
# ]
# 结果是一个形状为 (3,) 的一维张量，而不是 (3, 3)。