import re

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# 根据标点符号分词
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print(preprocessed[:5]) # ['I', 'HAD', 'always', 'thought', 'Jack']

# 构建词汇表： 去重， 排序
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print(vocab_size) # 1130
print(all_words[:5]) # ['!', '"', "'", '(', ')']

# 创建词元到整数的映射
print("========== 创建词元到整数的映射 ==========")
vocab = {token:integer for integer,token in enumerate(all_words)}
for i, item in enumerate(vocab.items()):
 print(item)
 if i >= 5:
    break

# ('!', 0)
# ('"', 1)
# ("'", 2)
# ('(', 3)
# (')', 4)
# (',', 5)

