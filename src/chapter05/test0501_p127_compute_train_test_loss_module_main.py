from pathlib import Path

import tiktoken
import torch

from src.chapter02.test0206_p35_dataloader import create_data_loader_v1 as create_data_loader_v1
from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p127_compute_train_test_loss_module import compute_loss_loader
from src.utils import BusiIoUtils

# 计算训练集与验证集的交叉熵损失
# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 加载了短篇小说 The Verdict
print("\n\n=== 读取verdict小说")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()

total_characters = len(raw_text)
total_token = len(tokenizer.encode(raw_text))
print("总字符个数, total_characters = ", total_characters)
print("总词元个数, total_token = ", total_token)
# 总字符个数, total_characters =  20479
# 总词元个数, total_token =  5145

# 把数据分为训练集与验证集，并使用第2章的数据加载器来准备大模型训练所需的批次数据
train_ratio = 0.90
split_index = int(train_ratio * len(raw_text))
train_data = raw_text[:split_index]
validate_data = raw_text[split_index:]
print("train_data.__len__() = ", train_data.__len__())
print("validate_data.__len__() = ", validate_data.__len__())
# train_data.__len__() =  18431
# validate_data.__len__() =  2048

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
tokenizer = tiktoken.get_encoding("gpt2")

length=3072
print(train_data[:length].__len__())
print(f"tokenizer.encode(train_data[:1024]) = {tokenizer.encode(train_data[:length])}")
print(f"tokenizer.encode(train_data[:1024]).__len__() = {tokenizer.encode(train_data[:length]).__len__()}") # 265


# 创建数据加载器
torch.manual_seed(123)
train_data_loader = create_data_loader_v1(train_data,
                                          batch_size=2,
                                          max_length=GPT_CONFIG_124M["context_length"],
                                          stride=GPT_CONFIG_124M["context_length"],
                                          drop_last=True,
                                          shuffle=True,
                                          num_workers=0)
validate_data_loader = create_data_loader_v1(validate_data,
                                             batch_size=2,
                                             max_length=GPT_CONFIG_124M["context_length"],
                                             stride=GPT_CONFIG_124M["context_length"],
                                             drop_last=False,
                                             shuffle=False,
                                             num_workers=0)
print("\n=== train_data_loader-训练集数据加载器 ")
for i, (x, y) in enumerate(train_data_loader, start=1):
    print(f"训练集，第{i}批： x.shape = {x.shape}, y.shape = {y.shape}")
    print(f"训练集，第{i}批： x = {x}, y = {y}")
# 训练集，第1批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第2批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第3批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第4批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第5批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第6批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第7批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第8批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])
# 训练集，第9批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])

print("\n=== validate_data_loader-验证集数据加载器 ")
for i, (x, y) in enumerate(validate_data_loader, start=1):
    print(f"验证集，第{i}批： x.shape = {x.shape}, y.shape = {y.shape}")
# 验证集，第1批： x.shape = torch.Size([2, 256]), y.shape = torch.Size([2, 256])

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model.eval()

# 使用交叉熵损失计算加载器，计算训练集与验证集间的交叉熵损失
print("\n\n=== 使用交叉熵损失计算加载器，计算训练集与验证集间的交叉熵损失")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
diy_gpt_model.to(device)
with torch.no_grad():
    train_loss = compute_loss_loader(train_data_loader, diy_gpt_model, device)
    validate_loss = compute_loss_loader(validate_data_loader, diy_gpt_model, device)
print("train_loss = ", train_loss)
print("validate_loss = ", validate_loss)
# train_loss =  10.987583584255642
# validate_loss =  10.981106758117676

# 这个损失值就是我们的目标函数，我们训练模型的目的是使得该目标函数值最小
