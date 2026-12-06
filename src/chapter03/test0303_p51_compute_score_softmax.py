import torch

# ========== 使用softmax做归一化 ==========
# 定义词元嵌入向量
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts (x^3)
     [0.22, 0.58, 0.33],  # with (x^4)
     [0.77, 0.25, 0.10],  # one (x^5)
     [0.05, 0.80, 0.55]]  # step (x^6)
)

# 计算词元x2的注意力分数， 通过计算查询词元 x_2 与其他所有输入词元的点积来确定这些分数
query = inputs[1]
print("inputs.shape = ", inputs.shape)  # torch.Size([6, 3])
print("inputs.shape[0] = ", inputs.shape[0])  # inputs.shape[0] =  6

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2)

# 基于 softmax 做归一化
print("\n=== 基于 softmax 做归一化 ")
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)
print("Attention weights:", attn_weights_2_naive)
print("Sum:", attn_weights_2_naive.sum())
# Attention weights: tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
# Sum: tensor(1.0000)