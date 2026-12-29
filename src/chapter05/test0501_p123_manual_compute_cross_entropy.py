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
expect_target_ids = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1-计算logits：计算词汇表每个词元对上下文向量的注意力分数或相似性分数 ，记为logits
with torch.no_grad():
    logits = diy_gpt_model(inputs)

# 步骤2-计算概率：通过 pytorch.softmax层归一化把相似性分数转为概率分布（每个词元对上下文向量的概率），记为 probability_score
probability_score = torch.softmax(logits, dim=-1)

# 步骤3-计算期望目标概率：根据期望词元id(expect_target_ids) 从 probability_score 找出对应期望目标概率，记为 expect_target_probability
print("probability_score = ", probability_score)
text_idx = 0
expect_target_probas_1 = probability_score[text_idx, [0, 1, 2], expect_target_ids[text_idx]]
print("expect_target_probas_1 = ", expect_target_probas_1)
# expect_target_probas_1 =  tensor([7.4541e-05, 3.1061e-05, 1.1563e-05])

# ========== 关键点是后两个索引是一一配对的，而不是两两组合。假设 expect_target_ids[0] = [3626, 6100, 345]，那么：
# probability_score[0, [0, 1, 2], [3626, 6100, 345]]
# 等价于：
# [
#     probability_score[0, 0, 3626],  # 位置0上，token 3626 的概率
#     probability_score[0, 1, 6100],   # 位置1上，token 6100 的概率
#     probability_score[0, 2, 345],  # 位置2上，token 345 的概率
# ]
# 结果是一个形状为 (3,) 的一维张量，而不是 (3, 3)。

text_idx = 1
expect_target_probas_2 = probability_score[text_idx, [0, 1, 2], expect_target_ids[text_idx]]
print("expect_target_probas_2 = ", expect_target_probas_2)
# expect_target_probas_2 = tensor([1.0337e-05, 5.6776e-05, 4.7559e-06])

# 步骤4-计算期望目标概率的对数（对数概率,log probability）：通过 pytorch.log() 计算期望目标概率的对数，记为 expect_target_log_probalibity；
expect_log_probas = torch.log(torch.cat((expect_target_probas_1, expect_target_probas_2)))
print("expect_log_probas = ", expect_log_probas)
# expect_log_probas =  tensor([ -9.5042, -10.3796, -11.3677, -11.4798,  -9.7764, -12.2561])

# 步骤5-计算对数概率均值：通过 pytorch.mean() 计算对数概率的均值，记为 expect_target_log_probability_mean；
expect_target_log_probability_mean = torch.mean(expect_log_probas)
print("expect_target_log_probability_mean = ", expect_target_log_probability_mean)
# expect_target_log_probability_mean =  tensor(-10.7940)

# 步骤6-计算负平均对数概率，即对数概率均值的负值：因为概率小于1，其对数小于0，为负数；为便于计算和理解，对对数概率（或其均值）取负得到正值，
# 记为 neg_avg_log_probas；负平均对数概率就是需要计算的损失（即模型生成文本的性能评估指标）
neg_avg_log_probas = expect_target_log_probability_mean * -1
print("neg_avg_log_probas = ", neg_avg_log_probas)
# neg_avg_log_probas =  tensor(10.7940)