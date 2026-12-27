import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import token_ids_to_text
from src.chapter05.test0501_p123_manual_compute_cross_entropy import predict_text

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

# 步骤2： 计算注意力分数的概率
probability_score = torch.softmax(logits, dim=-1)
print("probability_score.shape = ", probability_score.shape)
print("probability_score = ", probability_score)
# probability_score.shape =  torch.Size([2, 3, 50257])
# probability_score =  tensor(
# [
#   [
#       [1.8849e-05, 1.5172e-05, 1.1687e-05,  ..., 2.2409e-05, 6.9776e-06, 1.8776e-05],
#          [9.1569e-06, 1.0062e-05, 7.8786e-06,  ..., 2.9090e-05, 6.0103e-06, 1.3571e-05],
#          [2.9877e-05, 8.8507e-06, 1.5741e-05,  ..., 3.5456e-05, 1.4094e-05, 1.3526e-05]
#   ],
#   [
#        [1.2561e-05, 2.0537e-05, 1.4332e-05,  ..., 1.0389e-05, 3.4784e-05, 1.4239e-05],
#        [7.2731e-06, 1.7864e-05, 1.0565e-05,  ..., 2.1206e-05, 1.1390e-05, 1.5559e-05],
#        [2.9496e-05, 3.3605e-05, 4.1029e-05,  ..., 6.5249e-06, 5.8203e-05, 1.3698e-05]
#    ]
#])

# 步骤3+步骤4： 使用argmax函数计算概率值最高的索引位置(索引位置就是token的id)
predict_token_ids = torch.argmax(probability_score, dim=-1, keepdim=True)
print("predict_token_ids = ", predict_token_ids)
print("predict_token_ids.shape = ", predict_token_ids.shape)
# predict_token_ids =  tensor(
# [
#   [
#       [16657],
#       [  339],
#       [42826]
#    ],
#    [
#       [49906],
#       [29669],
#       [41751]
#    ]
#])
# predict_token_ids.shape =  torch.Size([2, 3, 1])

# 步骤5：把词元id转换回文本
predict_token_ids = predict_token_ids[0].flatten()
predict_text = token_ids_to_text(predict_token_ids, tokenizer)
print("predict_token_ids = ", predict_token_ids)
print("预测的文本，predict_text = ", predict_text)
expect_text = token_ids_to_text(expect_token_ids[0], tokenizer)
print("期待的文本， expect_text = ", expect_text)
# predict_token_ids =  tensor([16657,   339, 42826])
# 预测的文本，predict_text =   Armed heNetflix
# 期待的文本， expect_text =   effort moves you

# 打印logits张量与 expect_text 张量的形状(logits有3个维度：批处理大小，词元数量，词汇表大小)
# expect_token_ids 张量有2个维度： 批处理大小与词元数量
print("logits = ", logits)
print("logits.shape = ", logits.shape)
print("----------------------------------------")
print("expect_token_ids.shape = ", expect_token_ids.shape)
print("expect_token_ids = ", expect_token_ids)
# logits =  tensor(
# [
#   [
#       [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#       [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#       [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217]
#   ],
#   [
#       [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#       [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#       [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#   ]
#])
# logits.shape =  torch.Size([2, 3, 50257])
# expect_token_ids.shape =  torch.Size([2, 3])
# expect_token_ids =  tensor([[ 3626,  6100,   345],
#         [ 1107,   588, 11311]])


print("\n===== 在批处理维度上把logits的维度进行展平（logits的3个维度转为2个维度） =====")
# logits.flatten(0, 1)：把第 0 维到第 1 维合并成一维，词表维保持不变。 (batch_size, seq_len, vocab_size) → (batch_size × seq_len, vocab_size)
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
print("flat_expect_target_token_ids = ", flat_expect_target_token_ids)
# flat_expect_target_token_ids =  tensor([ 3626,  6100,   345,  1107,   588, 11311])

print("\n=== 使用torch.cross_entropy函数计算交叉熵损失")
cross_entropy_loss = torch.nn.functional.cross_entropy(logits_flat_predict, flat_expect_target_token_ids)
print("交叉熵损失, cross_entropy_loss = ", cross_entropy_loss)
# 交叉熵损失, cross_entropy_loss =  tensor(10.7940)

