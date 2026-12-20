import torch
import torch.nn as nn
from src.chapter04.test0404_p99_shortcut_connection_module import ExampleDeepNeuralNetwork

# 实现没有快捷连接的神经网络（以便与快捷连接的神经网络做比对）
layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([[1., 0., -1.]])

# 指定随机种子用于初始化权重，以确保结果可复现
torch.manual_seed(123)

# ========== 【1】 创建神经网络实例, use_shortcut=False，表示没有快捷连接的神经网络
model_without_shortcut = ExampleDeepNeuralNetwork(layer_sizes, use_shortcut=False)

# 定义在模型的反向传播过程中计算梯度的函数
def print_gradient(model, x):
    # 前向传播
    output = model(x)
    target = torch.tensor([[0.]])

    # 基于目标和输出之间的差距来计算损失
    loss = nn.MSELoss()
    loss = loss(output, target)

    # 使用反向传播来计算梯度
    loss.backward()

    # 打印梯度
    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient name of {param.grad.abs().mean().item()}")

print("\n===使用print_gradient函数打印没有快捷连接模型的梯度")
print_gradient(model_without_shortcut, sample_input)
# layers.0.0.weight has gradient name of 0.00020173587836325169
# layers.1.0.weight has gradient name of 0.0001201116101583466
# layers.2.0.weight has gradient name of 0.0007152041653171182
# layers.3.0.weight has gradient name of 0.001398873864673078
# layers.4.0.weight has gradient name of 0.005049646366387606

# ========== 【2】创建神经网络实例, use_shortcut=True，表示基于快捷连接的神经网络
torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(layer_sizes, use_shortcut=True)
print("\n===使用print_gradient函数打印基于快捷连接的模型的梯度")
print_gradient(model_with_shortcut, sample_input)
# layers.0.0.weight has gradient name of 0.22169792652130127
# layers.1.0.weight has gradient name of 0.20694106817245483
# layers.2.0.weight has gradient name of 0.32896995544433594
# layers.3.0.weight has gradient name of 0.2665732502937317
# layers.4.0.weight has gradient name of 1.3258541822433472

