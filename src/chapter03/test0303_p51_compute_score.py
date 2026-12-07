import torch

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
print(attn_scores_2) # tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])

# 归一化： 归一化的主要目的是获得总和为 1 的注意力权重。
print("\n=== 归一化")
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print("Attention weights:", attn_weights_2_tmp)
print("Sum:", attn_weights_2_tmp.sum())
# Attention weights: tensor([0.1455, 0.2278, 0.2249, 0.1285, 0.1077, 0.1656])
# Sum: tensor(1.0000)