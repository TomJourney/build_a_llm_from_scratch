import torch

from src.test.DiyTransform01 import DiyTransform

## 标题： 实现一个简化的自注意力python类
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

diy_transform = DiyTransform(6)
print("diy_transform.mask", diy_transform.mask)
result = diy_transform.forward(inputs, 2)
print("resu            ", result)