from importlib.metadata import version
import tiktoken

print("tiktoken version=" , version("tiktoken"))
# tiktoken version= 0.14.0

print("\n\n=== 使用BPE分词器 ")
# 获取BPE分词器
bpeTokenizer = tiktoken.get_encoding("gpt2")
rawText = (
    "hello, do you like tea? <|endoftext|> in the sunlit terraces"
    "of sumunknownPlace."
)

tokenIds = bpeTokenizer.encode(rawText, allowed_special={"<|endoftext|>"})
print(tokenIds)
# [31373, 11, 466, 345, 588, 8887, 30, 220, 50256, 287, 262, 4252, 18250, 8812, 2114, 1659, 2160, 34680, 27271, 13]