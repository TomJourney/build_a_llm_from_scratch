from src.chapter02.test0203_p22_vocab_builder import new_vocab
from src.chapter02.test0203_p24_tokenizer_v2 import SimpleTokenizerV2

# 基于词汇表实现编码与解码-测试案例
# 创建词汇表
myVocab = new_vocab()
tokenizer = SimpleTokenizerV2(myVocab)

# 测试带有特殊词元的分词器效果
print("\n========== 测试带有特殊词元的分词器效果 ==========")
text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(text) # Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace.

# 使用新分词器编码
print(tokenizer.encode(text))

# 使用新分词器解码
print(tokenizer.decode(tokenizer.encode(text)))
# <|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.