import re

def new_vocab():
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 根据标点符号分词
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]

    # 构建词汇表： 去重， 排序
    all_tokens = sorted(list(set(preprocessed)))

    # 添加特殊词元
    all_tokens.extend(["<|endoftext|>", "<|unk|>"])

    # 创建词元到整数的映射
    return {token: integer for integer, token in enumerate(all_tokens)}