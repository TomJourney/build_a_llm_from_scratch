from src.chapter02.test0203_p22_vocab_builder import new_vocab
from src.chapter02.test0203_p24_tokenizer import SimpleTokenizerV1

# 基于词汇表实现编码与解码-测试案例
# 创建词汇表
myVocab = new_vocab()
tokenizer = SimpleTokenizerV1(myVocab)
text = """"It's the last he painted, you know,"
 Mrs. Gisburn said with pardonable pride."""

# 编码
ids = tokenizer.encode(text)
print(ids)
# [1, 56, 2, 850, 988, 602, 533, 746, 5, 1126, 596, 5, 1, 67, 7, 38, 851, 1108, 754, 793, 7]

# 解码
print(tokenizer.decode(ids))
# " It' s the last he painted, you know," Mrs. Gisburn said with pardonable pride.
