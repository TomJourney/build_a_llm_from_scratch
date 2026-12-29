import torch

# 生成文本（index_array是当前文本的索引数组，形状为(batch, n_tokens)）
# gpt_model:已经训练好(或初始化好)的 GPT 模型
# index_array:当前文本对应的词元 id 张量,形状为 (batch, n_tokens); 如shape=(2,4)
# max_new_tokens:要生成多少个新词元; 如 max_new_tokens=6
# context_size:模型支持的最大上下文长度; 如 context_size=1024=1k
def generate_text_simple(gpt_model, index_array, max_new_tokens, context_size):
    for i in range(max_new_tokens):

        # index_array 是 "Hello, I am" 的词元id数组
        print(f"\n========== 第{i}次计算下一个词元")

        print("index_array = ", index_array, ", max_new_tokens = ", max_new_tokens, ", context_size = ", context_size)
        # index_array = tensor([[15496, 11, 314, 716]]), max_new_tokens = 6, context_size = 1024

        # 模型一次只能处理有限长度的输入。如果当前文本比 context_size 长,就只保留最后 context_size 个词元。
        # 总结： 取出 `index_array` 每一行末尾的 `context_size` 个元素，赋值给 `sub_input_index_array`
        sub_input_index_array = index_array[:, -context_size:] # shape=(batch, context_size)
        print("  sub_input_index_array = ", sub_input_index_array)
        #   sub_input_index_array = tensor([[15496, 11, 314, 716]])

        # torch.no_grad() 表示不计算梯度,因为这里只是推理,不是训练,可以省内存、提速。
        # 输出 logits 的形状是 (batch, context_size, vocab_size),即输入中每个位置对下一个词元的打分(覆盖整个词表)。
        # logits表示词汇表里面各个 token对目标词元的注意力分数；后面通常再过 softmax 转为概率，用来选下一个 token。
        with torch.no_grad():
            logits = gpt_model(sub_input_index_array)

        print("  logits = ", logits)
        print("  logits.shape = ", logits.shape)
        # logits = tensor(
        # [
        #   [
        #       [-0.2949, -0.8076, 0.0640, ..., -0.5988, 0.2869, -0.8141],
        #       [1.2199, -0.4768, -0.4399, ..., 0.0633, 0.9809, -0.3599],
        #       [1.0446, -0.0873, 0.6722, ..., 0.1068, 0.7882, 0.0020],
        #       [-0.6430, -0.1466, -0.1405, ..., 1.5849, -0.9539, -0.8765]
        #   ]
#       ])
        # logits.shape = torch.Size([1, 4, 50257])

        # 这行代码的作用是：取出序列中最后一个位置的输出，通常出现在语言模型（如 GPT、LLaMA等）生成下一个 token 的时候。
        # 各部分含义 logits 的原始形状通常是(batch_size, seq_len, vocab_size); 执行后形状变为(batch_size, vocab_size)。
        logits = logits[:, -1, :]
        print("  after logits[:, -1, :] ")
        print("  logits = ", logits)
        print("  logits.shape = ", logits.shape)
        # after logits[:, -1, :]
        # logits = tensor([[-0.6430, -0.1466, -0.1405, ..., 1.5849, -0.9539, -0.8765]])
        # logits.shape = torch.Size([1, 50257])

        # 执行softmax归一化： 使用softmax函数把logits转为概率分布
        probability_distribution = torch.softmax(logits, dim=-1)
        print("  执行softmax归一化后, probability_distribution = ", probability_distribution)
        print("  执行softmax归一化后, probability_distribution.shape = ", probability_distribution.shape)
        # 执行softmax归一化后, probability_distribution = tensor(
        #     [[8.8912e-06, 1.4606e-05, 1.4696e-05, ..., 8.2514e-05, 6.5151e-06, 7.0397e-06]])
        # 执行softmax归一化后, probability_distribution.shape = torch.Size([1, 50257])

        # 选概率最大的词元(贪心解码)： 确定最大概率的位置，该位置就是预测的下一个词元id
        # 取概率最高的词元 id,keepdim=True 使形状保持为 (batch, 1),方便后面拼接。
        index_next = torch.argmax(probability_distribution, dim=-1, keepdim=True)
        print("  index_next = ", index_next)
        # 下一个词元的词汇id, index_next = tensor([[27018]])

        # 把计算出的下一个词元的索引（词元id）追加到索引数组中，index_array会变为(batch, n_tokens+1)
        index_array = torch.cat((index_array, index_next), dim=1)
        print("  index_array = ", index_array)
        # index_array = tensor([[15496, 11, 314, 716, 27018]])
    return index_array
