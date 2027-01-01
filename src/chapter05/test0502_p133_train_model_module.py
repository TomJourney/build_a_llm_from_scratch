import torch

from src.chapter04.test0406_p112_gpt_model_generate_text_module import generate_text_simple
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import text_to_tokens_ids, token_ids_to_text
from src.chapter05.test0501_p127_compute_train_test_loss_module import compute_loss_batch, compute_loss_loader


# 模型评估（打印训练集与验证集损失）：暂停训练，测一下模型当前在训练集和验证集上的损失。它相当于“模拟考试”，只打分，不更新参数。
def evaluate_model(diy_gpt_model, train_loader, validate_loader, device, eval_batch_num):
    # 切换到评估模式：关闭 dropout。dropout 在训练时会随机丢弃一部分神经元，评估时如果开着，同样的数据每次算出的结果会不一样。
    diy_gpt_model.eval()

    # 关闭梯度跟踪：评估不需要反向传播，不记录梯度可以省内存、提速度。
    with torch.no_grad():
        # compute_loss_loader 从数据加载器里取若干批次，算出平均损失。
        # num_batches=eval_batch_num 表示只取 eval_batch_num 个批次来估算，不必跑完整个数据集。
        train_loss = compute_loss_loader(train_loader, diy_gpt_model, device, num_batches=eval_batch_num)
        validate_loss = compute_loss_loader(validate_loader, diy_gpt_model, device, num_batches=eval_batch_num)
    # 切回训练模式： 评估完会恢复 dropout，后续训练不受影响。
    diy_gpt_model.train()
    return train_loss, validate_loss


# 生成文本并打印样本
def generate_and_print_sample(diy_gpt_model, tokenizer, device, start_context):
    # 切换到评估模式，关闭 dropout。
    diy_gpt_model.eval()
    # 读取模型一次最多能看多少个 token。位置嵌入矩阵的形状是[context_size, emb_dim]，所以第 0 维就是上下文长度。
    context_size = diy_gpt_model.position_emb.weight.shape[0]
    # 把开头文字转成 token  ID，并移到模型所在的设备（CPU 或 GPU）。
    encoded = text_to_tokens_ids(start_context, tokenizer).to(device)
    # 在不记录梯度的情况下续写 50 个新token。
    with torch.no_grad():
        token_ids = generate_text_simple(gpt_model=diy_gpt_model, index_array=encoded, max_new_tokens=50,
                                         context_size=context_size)
    # 把 tokenID 转回文字，换行替换成空格，让输出保持在一行。
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print("decoded_text = ", decoded_text.replace("\n", " "))
    # 切回训练模式。
    diy_gpt_model.train()

# 预训练大模型的主函数
# diy_gpt_model	要训练的模型
# train_loader / validate_loader	训练集和验证集加载器，按批次提供数据
# optimizer	优化器（如 AdamW），负责更新权重
# device	在 CPU 还是 GPU 上计算
# num_epochs	把训练集完整学几遍-训练轮次
# eval_frequency	每训练多少步评估一次
# eval_batch_num(eval_iter)	评估批次，即评估时抽取多少个批次来算平均损失
# start_context	生成示例文本时用的开头
# tokenizer	分词器： 文字与 token ID 之间的转换器
def train_model_simple(diy_gpt_model, train_loader, validate_loader, optimizer, device, num_epochs, eval_frequency,
                       eval_batch_num, start_context, tokenizer):
    # 定义训练集损失，验证集损失， 可见的token数组
    train_losses, validate_losses, track_tokens_seen = [], [], []
    # 可见的 token 个数
    tokens_seen, global_step = 0, -1

    # 步骤1： 遍历训练轮次
    # 两层循环：外层是轮次（epoch），内层是批次（batch）
    # 外层循环
    for epoch in range(num_epochs):
        diy_gpt_model.train()
        # 步骤2： 在每个训练轮次中遍历批次
        # 内层循环
        # input_batch 是输入，expect_target_batch是期望输出，通常是输入向后错一位,也就是让模型在每个位置预测下一个 token。例如：
        # 输入：今天天气
        # 目标：天天气很
        for input_batch, expect_target_batch in train_loader:
            # 步骤3：重置上一个批次迭代中的损失梯度； 清空旧梯度（PyTorch 默认会累加）
            optimizer.zero_grad()
            # 步骤4： 计算当前批次的损失；即前向传播
            loss = compute_loss_batch(input_batch, expect_target_batch, diy_gpt_model, device)
            # 步骤5：反向传播（计算损失梯度），算出每个参数的梯度
            loss.backward()
            # 步骤6： 使用损失梯度更新模型权重；即按梯度调整参数
            optimizer.step()
            # 累加可见的token数量
            tokens_seen += input_batch.numel()
            # 总步数： 等于轮次 乘以 总批次数
            global_step += 1

            # 步骤7（可选）：打印训练集和验证集损失； 即定期评估：每隔 eval_frequency 步，分别计算训练集和验证集的损失并打印。
            if global_step % eval_frequency == 0:
                # 计算训练集与验证集损失，评估模型性能
                train_loss, validate_loss = evaluate_model(diy_gpt_model, train_loader, validate_loader, device, eval_batch_num)
                train_losses.append(train_loss)
                validate_losses.append(validate_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"轮次Ep {epoch + 1} (step {global_step:06d}) :"
                      f"train_loss = {train_loss:.3f}, "
                      f"validate_loss = {validate_loss:.3f}")
        # 步骤8（可选）：生成文本样本用于可视化； 即每轮结束生成一段文本：直观地看模型写得有没有进步。
        generate_and_print_sample(diy_gpt_model, tokenizer, device, start_context)
    return train_losses, validate_losses, track_tokens_seen

# 【1】怎么看训练结果
# 两个损失都在下降：模型在正常学习。
# 训练损失下降，验证损失停滞或上升：出现了过拟合，模型在死记训练数据。

# 【2】一个容易踩的坑
# model.train() 只在每轮开头调用一次。评估和生成文本时通常会切换到 model.eval()（关闭 dropout），
# 所以请检查 evaluate_model 结束前有没有调用 model.train() 切回来。如果没有，本轮剩下的批次就会在 dropout 关闭的状态下训练。
