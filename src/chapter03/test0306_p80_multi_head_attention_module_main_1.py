import torch
import torch.nn as nn

# 批处理矩阵乘法
a = torch.tensor([
                    [
                        [
                            [0.2745, 0.6584, 0.2775, 0.8573],
                            [0.8993, 0.0390, 0.9268, 0.7388],
                            [0.7179, 0.7058, 0.9156, 0.4340]
                        ],
                        [
                            [0.0772, 0.3565, 0.1479, 0.5331],
                            [0.4066, 0.2318, 0.4545, 0.9737],
                            [0.4606, 0.5159, 0.4220, 0.5786]
                        ]
                    ]
                 ]
)
# a.shape =  torch.Size([1, 2, 3, 4])
print("a.shape = ", a.shape)

# 在原始张量与转置后的张量之间执行批处理矩阵乘法， 其中我们转置了最后两个维度， 即 num_tokens 和 head_dim
print("\n=== 在原始张量与转置后的张量之间执行批处理矩阵乘法")
print("\na.transpose(2, 3) = ", a.transpose(2, 3)) # shape=(1,2,4,3)
# a.transpose(2, 3) =  tensor([[[[0.2745, 0.8993, 0.7179],
#           [0.6584, 0.0390, 0.7058],
#           [0.2775, 0.9268, 0.9156],
#           [0.8573, 0.7388, 0.4340]],
#
#          [[0.0772, 0.4066, 0.4606],
#           [0.3565, 0.2318, 0.5159],
#           [0.1479, 0.4545, 0.4220],
#           [0.5331, 0.9737, 0.5786]]]])

# (1,2,3,4) * (1,2,4,3) => (1,2,3,3)
result = a @ a.transpose(2, 3)
# result.shape =  torch.Size([1, 2, 3, 3])
print("\n result.shape = ", result.shape, "乘法结果:\n result = ", result)
# result =  tensor([[[[1.3208, 1.1631, 1.2879],
#           [1.1631, 2.2150, 1.8424],
#           [1.2879, 1.8424, 2.0402]],
#
#          [[0.4391, 0.7003, 0.5903],
#           [0.7003, 1.3737, 1.0620],
#           [0.5903, 1.0620, 0.9912]]]])

# 单独计算每个头的矩阵乘法
print("\n\n=== 单独计算每个头的矩阵乘法（最终结果与批处理矩阵乘法结果完全相同）")
first_head = a[0, 0, :, :]
first_result = first_head @ first_head.T
print("first_head.shape = ", first_head.shape, " first_head = ", first_head, "\nfirst_result = ", first_result)
# torch.Size([3, 4])
# first_head =  tensor([[0.2745, 0.6584, 0.2775, 0.8573],
#         [0.8993, 0.0390, 0.9268, 0.7388],
#         [0.7179, 0.7058, 0.9156, 0.4340]])
#
# first_result =  tensor([[1.3208, 1.1631, 1.2879],
#         [1.1631, 2.2150, 1.8424],
#         [1.2879, 1.8424, 2.0402]])

second_head = a[0, 1, :, :]
print("second_head = ", second_head)
second_result = second_head @ second_head.T
print("\nsecond_result = ", second_result)



