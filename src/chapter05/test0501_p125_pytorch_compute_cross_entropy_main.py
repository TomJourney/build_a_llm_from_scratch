import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel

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
expect_token_ids = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1：为2个输入示例计算logits向量
# logits： 表示非归一化分数或原始分数，由词汇表每个token与上下文向量计算得到每个token对上下文向量的注意力分数或相似性；
with torch.no_grad():
    logits = diy_gpt_model(inputs)

# 打印logits张量与 expect_text 张量的形状(logits有3个维度：批处理大小，词元数量，词汇表大小)
# expect_token_ids 张量有2个维度： 批处理大小与词元数量
print("flatten()之前，logits = ", logits)
print("flatten()之前，logits.shape = ", logits.shape)
print("----------------------------------------")
print("flatten()之前，expect_token_ids.shape = ", expect_token_ids.shape)
print("flatten()之前，expect_token_ids = ", expect_token_ids)
# flatten()之前，logits =  tensor(
# [
#   [
#       [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#       [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#       [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217]
#    ],
#    [
#       [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#       [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#       [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#    ]
#])
# flatten()之前，logits.shape =  torch.Size([2, 3, 50257])
# ----------------------------------------
# flatten()之前，expect_token_ids.shape =  torch.Size([2, 3])
# flatten()之前，expect_token_ids =  tensor(
# [
#   [ 3626,  6100,   345],
#   [ 1107,   588, 11311]
#])

print("\n===== 在批处理维度上把logits的维度进行展平 =====")
# logits.flatten(0, 1)：把第 0 维到第 1 维合并成一维，词表维保持不变。
# (batch_size, seq_len, vocab_size) → (batch_size × seq_len, vocab_size)
logits_flat_predict = logits.flatten(0, 1)
print("logits_flat_predict.shape = ", logits_flat_predict.shape)
print(" after logits.flatten(0, 1)， logits_flat_predict = ", logits_flat_predict)
# logits_flat_predict.shape =  torch.Size([6, 50257])
# after logits.flatten(0, 1)， logits_flat_predict =  tensor(
# [
#   [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#   [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#   [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217],
#   [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#   [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#   [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#])

# expect_target_token_ids 的2个维度转为1个维度
# expect_token_ids.flatten()：不带参数，把所有维度压成一维。(batch_size, seq_len) → (batch_size × seq_len,)
flat_expect_target_token_ids = expect_token_ids.flatten()
print("flat_expect_target_token_ids.shape = ", flat_expect_target_token_ids.shape)
print("flat_expect_target_token_ids = ", flat_expect_target_token_ids)
# flat_expect_target_token_ids.shape =  torch.Size([6])
# flat_expect_target_token_ids =  tensor([ 3626,  6100,   345,  1107,   588, 11311])

print("\n=== 使用torch.cross_entropy函数计算交叉熵损失")
cross_entropy_loss = torch.nn.functional.cross_entropy(logits_flat_predict, flat_expect_target_token_ids)
print("交叉熵损失, cross_entropy_loss = ", cross_entropy_loss)
# 交叉熵损失, cross_entropy_loss =  tensor(10.7940)

