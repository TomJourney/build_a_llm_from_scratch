import torch

# 计算训练集加载器与验证集加载器返回的给定批次的交叉熵损失函数
# input_batch： 训练集批次
# expect_target_batch： 验证集，期望目标词元
def compute_loss_batch(single_input_batch, single_expect_batch, diy_gpt_model, device):
    # to(device) 可以把输入数据转移到GPU上
    single_input_batch = single_input_batch.to(device)
    single_expect_batch = single_expect_batch.to(device)
    logits = diy_gpt_model(single_input_batch)
    print("compute_loss_batch(): logits.shape =", logits.shape)
    print("compute_loss_batch(): single_expect_batch.shape =", single_expect_batch.shape)
    # compute_loss_batch(): logits.shape = torch.Size([2, 256, 50257])
    # compute_loss_batch(): single_expect_batch.shape = torch.Size([2, 256])

    # 计算注意力分数logits 与 展开的期望目标词元的交叉熵损失
    # logits.flatten(0, 1).shape() = (512, 50257)
    # single_expect_batch.flatten().shape() = (512, )
    cross_entropy_loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), single_expect_batch.flatten()
    )
    return cross_entropy_loss


# 交叉熵损失计算加载器
# data_loader, 数据加载器
# diy_gpt_model， gpt模型
# device， 设备，如cpu，还是GPU
# num_batches，训练集或验证集的批次个数
def compute_loss_loader(data_loader, diy_gpt_model, device, num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    # 遍历整个训练集与测试集的所有批次
    for i, (input_batch, expect_target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = compute_loss_batch(input_batch, expect_target_batch, diy_gpt_model, device)
            # 累加每个批次的损失
            total_loss += loss.item()
        else:
            break
    # 计算损失均值
    return total_loss / num_batches
