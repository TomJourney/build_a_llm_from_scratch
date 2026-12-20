import torch

# 生成文本（index_array是当前文本的索引数组，形状为(batch, n_tokens)）
# gpt_model:已经训练好(或初始化好)的 GPT 模型
# index_array:当前文本对应的词元 id 张量,形状为 (batch, n_tokens)
# max_new_tokens:要生成多少个新词元
# context_size:模型支持的最大上下文长度
def generate_text_simple(gpt_model, index_array, max_new_tokens, context_size):
    for i in range(max_new_tokens):

        print(f"\n========== 第{i}次计算下一个词元")

        print("index_array = ", index_array, " max_new_tokens = ", max_new_tokens, " context_size = ", context_size)

        # 模型一次只能处理有限长度的输入。如果当前文本比 context_size 长,就只保留最后 context_size 个词元。
        # 总结： 取出 `index_array` 每一行末尾的 `context_size` 个元素，赋值给 `sub_input_index_array`
        sub_input_index_array = index_array[:, -context_size:] # shape=(batch, context_size)
        print("  sub_input_index_array = ", sub_input_index_array)

        # torch.no_grad() 表示不计算梯度,因为这里只是推理,不是训练,可以省内存、提速。
        # 输出 logits 的形状是 (batch, context_size, vocab_size),即输入中每个位置对下一个词元的打分(覆盖整个词表)。
        # logits表示词汇表里面各个 token对目标词元的注意力分数；后面通常再过 softmax 转为概率，用来选下一个 token。
        with torch.no_grad():
            logits = gpt_model(sub_input_index_array)

        print("  logits = ", logits)
        print("  logits.shape = ", logits.shape)

        # 这行代码的作用是：取出序列中最后一个位置的输出，通常出现在语言模型（如 GPT、LLaMA等）生成下一个 token 的时候。
        # 各部分含义 logits 的原始形状通常是(batch_size, seq_len, vocab_size); 执行后形状变为(batch_size, vocab_size)。
        logits = logits[:, -1, :]
        print("  after logits[:, -1, :] ")
        print("  logits = ", logits)
        print("  logits.shape = ", logits.shape)

        # 执行softmax归一化： 使用softmax函数把logits转为概率分布
        probability_distribution = torch.softmax(logits, dim=-1)
        print("  执行softmax归一化后, probability_distribution = ", probability_distribution)

        # 选概率最大的词元(贪心解码)： 确定最大概率的位置，该位置就是预测的下一个词元id
        # 取概率最高的词元 id,keepdim=True 使形状保持为 (batch, 1),方便后面拼接。
        index_next = torch.argmax(probability_distribution, dim=-1, keepdim=True)
        print("  index_next = ", index_next)
        # 把计算出的下一个词元的索引（词元id）追加到索引数组中，index_array会变为(batch, n_tokens+1)
        index_array = torch.cat((index_array, index_next), dim=1)
        print("  index_array = ", index_array)
    return index_array
