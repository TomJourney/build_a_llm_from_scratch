

# 【README】

本文总结自《从零构建大模型》

源代码地址： [https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/01_main-chapter-code](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/01_main-chapter-code)

---

# 【1】理解大语言模型

深度学习： 是机器学习与人工智能领域的一个重要分支，主要聚焦于神经网络的研究； 

<font color=red>大语言模型的成功</font>： 一方面得益于为其提供支撑的Transformer架构，另一方面得益于训练这些模型的海量数据； 

## 【1.1】什么是大语言模型

<font color=red>大模型定义</font>：一种用于理解，生成和响应类似人类语言文本的神经网络；这类模型属于深度神经网络，是在大规模文本数据上训练而成的；

## 【1.3】构建和使用大模型的各个阶段

<font color=red>针对特定领域或任务量身打造的大模型</font>：其性能往往优于GPT等多种应用场景设计的通用大模型；

<font color=red>大模型构建包括2个阶段</font>： 预训练， 微调；

- 预训练：“预”表明它是模型训练的初始阶段，此时模型会在大规模，多样化的数据集上进行训练，以形成全面的语言理解能力；
- 微调：以预训练模型为基础， 微调阶段会在规模较小的特定任务或领域数据集上对模型进行针对性训练，以进一步提升其特定能力；

![image-20261130210137081](./pic/0103.png)

<font color=red>基础模型</font>：预训练是大模型的第一个训练阶段；预训练后的大模型通常称为基础模型；

- 一个典型例子是 ChatGPT的前身——GPT3是一个预训练模型；

<font color=red>微调大模型最流行的两种方法： 指令微调与分类任务微调</font>；

- 指令微调：标注数据集由“指令-答案”对组成；
- 分类任务微调：标注数据集由文本及其类别标签组成（如被标记为垃圾邮件或非垃圾邮件的电子邮件文本）组成；

## 【1.4】Transformer架构介绍

<font color=red>大模型基于Transformer架构，这是一种深度神经网络架构</font>;是谷歌于2017年发表的论文“Attention is All You Need” 中首次提出的 ； 

![image-20261130211641604](../study-note/pic/0104.png)

<font color=red>Transformer 架构由两个子模块构成：编码器和解码器</font>。

- 编码器（encoder）模块负责处理输 入文本，将其编码为一系列数值表示或向量，以捕捉输入的上下文信息。
- 然后，解码器（decoder） 模块接收这些编码向量，并据此生成输出文本； 

<font color=red>Transformer 和大语言模型的一大关键组件是自注意力机制（self-attention mechanism）</font>，它允许模型衡量序列中不同单词或词元之间的相对重要性。

### 【1.4.1】Transformer变体模型

为了适应不同类型的下游任务，<font color=red>Transformer 的后续变体</font>，如 BERT（Bidirectional Encoder Representations from Transformer，双向编码预训练 Transformer）和各种 GPT（Generative Pretrained Transformer，生成式预训练 Transformer）模型，都基于这一理念构建； 

#### 【1.4.1.1】BERT模型 

<font color=red>BERT 基于原始 Transformer 的编码器模块构建，其训练方法与 GPT 不同</font>。GPT 主要用于生 成任务，而 BERT 及其变体专注于掩码预测（masked word prediction），即预测给定句子中被掩码 的词，如图 1-5 所示。这种独特的训练策略使 BERT 在情感预测、文档分类等文本分类任务中具 有优势。

![image-20261130212138579](../study-note/pic/0105.png)

<font color=red>编码器与解码器的区别</font>： 左侧的编码器部分展示了专注于掩码预测的 类 BERT 大语言模型，主要用于文本分类等任务。右侧的解码器部分展示了类 GPT 大语 言模型，主要用于生成任务和生成文本序列。

- GPT 则侧重于原始 Transformer 架构的解码器部分;
- GPT 模型主要被设计和训练用于文本补全（text completion）任务，但它们表现出了出色的 可扩展性。这些模型擅长执行**零样本学习任务和少样本学习任务**;
  - 零样本学习（zero-shot learning） 是指在没有任何特定示例的情况下，泛化到从未见过的任务；
  - 少样本学习（few-shot learning） 是指从用户提供的少量示例中进行学习；

## 【1.5】利用大型数据集 

主流的 GPT、BERT 等模型所使用的训练数据集涵盖了多样而全面的文本语料库。这些语料 库包含数十亿词汇，涉及广泛的主题，囊括自然语言与计算机语言。

![image-20261130212610228](../study-note/pic/0106.png)

<font color=red>词元（token）</font>是模型读取文本的基本单位。数据集中 的词元数量大致等同于文本中的单词和标点符号的数量。

<br>

## 【1.6】深入剖析GPT架构 

<font color=red>GPT（生成式预训练） </font>最初是由 OpenAI 的 Radford 等人在论文“Improving Language Understanding by Generative Pre-Training”中提出的。

- GPT-3 是该模型的扩展版本（GPT-3是一个预训练模型），它拥有更多的参数，并在更大的数据集上进行了训练。
- 此外，ChatGPT 中提供的原始模型是通过使用 OpenAI 的 InstructGPT 论文中的方法，在一个大型指令数据集上微调 GPT-3 而创建的；

下一单词预测任务采用的是<font color=red>自监督学习（self-supervised learning）模式</font>，这是一种自我标记 的方法。

- 这意味着我们不需要专门为训练数据收集标签，而是可以利用数据本身的结构。也就是 说，我们可以使用句子或文档中的下一个词作为模型的预测标签。

<font color=red>GPT只包含解码器部分，并不包含编码器。</font>

- 由于像 GPT 这样的解码器模型是通过逐词预测 生成文本，因此它们被认为是一种<font color=red>自回归模型（autoregressive model）</font>。自回归模型将之前的输出 作为未来预测的输入。因此，在 GPT 中，每个新单词都是根据它之前的序列来选择的，这提高 了最终文本的一致性；

### 【1.6.1】涌现

<font color=red>涌现（emergence）</font>：模型能够完成未经明确训练的任务的能力；

- 这种能力并非模型在训练 期间被明确教授所得，而是其广泛接触大量多语言数据和各种上下文的自然结果。

<br>

## 【1.7】构建大语言模型

<font color=red>构建大语言模型分3个阶段</font>：

- 第1阶段：实现模型架构和准备数据；
- 第2阶段：预训练大语言 模型以获得基础模型；
- 第3阶段：微调基础模型以得到个人助手或文本分类器； 

![image-20261130213449212](../study-note/pic/0109.png)

<br>

---

# 【2】处理文本数据(实现数据采样流水线)

<font color=red>我们主要关注：基于 Transformer 架构的纯解码器大语言模型</font>，Transformer 架构是 ChatGPT 和其他类 GPT 大语言模型的基础；

在预训练阶段，大语言模型一次处理一个单词。通过使用下一单词预测任务，我们能够训练 那些拥有数百万甚至数十亿参数的大语言模型，从而打造出能力优异的模型。这些模型经过进一 步微调，便可以遵循通用指令或执行特定的目标任务。

![image-20261130213852813](../study-note/pic/0201.png)

<br>

## 【2.1】理解词嵌入

<font color=red>嵌入定义</font>：把数据转换为向量的过程; 

- 不同数据格式需要使用不同的嵌入模型；
- <font color=red>嵌入的本质</font>是将离散对象（如单词、图像甚至整个文档）映射到连续向量空间中的点，其主 要目的是将非数值的数据转换为神经网络可以处理的格式;

### 【2.1.1】嵌入技术

尽管词嵌入是文本嵌入中最常见的形式，但也存在针对句子、段落乃至整个文档的嵌入技 术。

句子嵌入或段落嵌入在检索增强生成（retrieval-augmented generation）领域非常流行。

- 通过 将生成（如生成文本）与检索（如搜索外部知识库）相结合，检索增强生成能够在生成过程中引 入与上下文相关的外部信息，

### 【2.1.2】词嵌入 

目前，人们已经开发出多种算法和框架来生成词嵌入，其中 <font color=red> word2vec </font>是早期最流行的方法 之一。

- 通过训练神经网络架构，word2vec 实现了根据目标词预测上下文，或根据上下文预测目标 词，从而生成词嵌入。word2vec 的核心思想是，出现在相似上下文中的词往往具有相似的含义

![image-20261130214537936](../study-note/pic/0203.png)

<font color=red>词嵌入维度</font>：可以从一维到数千维不等。更高的维度有助于捕捉到更细微的 关系；

接下来，了解为大语言模型准备嵌入向量的过程，包括将<font color=red>文本分割为单词、将单词转换为词元，以及将词元转化为嵌入向量</font>。

<br>

## 【2.2】文本分词（如何将文本分割为独立词元）

把输入文本分割为独立词元； 

- 词元既可以是单个单词，也可以是包括标点符号在内的特殊字符；

![image-20261130214917171](../study-note/pic/0204.png)

### 【2.2.1】分词实践

为了训练大语言模型，我们将使用 Edith Wharton 的短篇小说 The Verdict 作为分词文本。

【test0201_p19_tokenizer.py】

```python
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print("total number of charaters:", len(raw_text))
print(raw_text[:99])

# total number of charaters: 20479
# I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough--so it was no 
```

【目标】

- 将这篇包含 20 479 个字符的短篇小说分割为独立的单词和特殊字符，以便在后续 章节中将它们转换为嵌入向量，进而用于大语言模型训练；

### 【2.2.2】分割文本

以简单的文本为例，通过使用 re.split 命令并配合适当的语法，我们可以按照空白字符分 割文本：

【test0202_p21_split_text.py-分割文本】

```python
import re

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print("total number of charaters:", len(raw_text))
print(raw_text[:99])

# 根据标点符号分词
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print(len(preprocessed))
print(preprocessed[:30])

# 4690
# ['I', 'HAD', 'always', 'thought', 'Jack', 'Gisburn', 'rather', 'a', 'cheap', 'genius', '--', 'though', 'a', 'good', 'fellow', 'enough', '--', 'so', 'it', 'was', 'no', 'great', 'surprise', 'to', 'me', 'to', 'hear', 'that', ',', 'in']
```

<br>

## 【2.3】将词元转换为词元ID 

把这些词元从 Python 字符串转换为整数表示，以生成词元 ID（token ID）。 这一过程是将词元 ID 转换为嵌入向量前的必经步骤。

为了将先前生成的词元映射到词元 ID，首先需要构建一张词汇表。

![image-20261130221205240](../study-note/pic/0206.png)

### 【2.3.1】构建词汇表 

【构建词汇表代码-test0203_p22_vocab_build.py】

```python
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
```

### 【2.3.2】 使用词汇表把新文本转为词元id 

![image-20261130221952990](../study-note/pic/0207.png)

#### 【实现一个完整的分词器类】

此类包含一个<font color=red>用于将文本分词的 encode 方法</font>， 并通过词汇表将字符串映射到整数，以生成词元 ID。

- <font color=red>我们还将实现一个 decode 方法</font>，执 行从整数到字符串的反向映射，将词元 ID 还原回文本。 

【文本分词器-test0203_p24_tokenizer.py】

```python
import re


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    # 编码
    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [ self.str_to_int[s] for s in preprocessed ]
        return ids

    # 解码
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
```

【 基于词汇表实现编码与解码-测试案例-test0203_p24_tokenizer_test.py】

```python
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
```

【词汇表生成器-test0203_p22_vocab_builder.py】

```python
import re

def new_vocab():
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 根据标点符号分词
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]

    # 构建词汇表： 去重， 排序
    all_words = sorted(set(preprocessed))
    vocab_size = len(all_words)

    # 创建词元到整数的映射
    return {token:integer for integer,token in enumerate(all_words)}
```

<br>

---

## 【2.4】引入特殊上下文词元

<font color=red>处理未知词元</font>：为了处理未知单词，需要对分词器进行必要修改； 接下来，我们将探讨如何通过引入特 殊上下文词元，来增强模型对上下文和其他相关信息的理解；

- 修改 2.3 节中实现的词汇表和分词器 SimpleTokenizerV2， 以支持两个新词元——<|unk|>和<|endoftext|> 。

![image-20261201065004191](../study-note/pic/0209.png)

可以修改分词器，使其在遇到词汇表中不存在的单词时，<font color=red>使用特殊词元<|unk|>代替</font>。 

我们还会在不相关的文本之间插入特殊词元。

- 例如，在训练类 GPT 大语言模型时，如果 使用多个独立的文档或图书作为训练材料，那么通常会在每个文档或图书的开头插入一个<font color=red>词元<|endoftext|>，</font>  以区分前一个文本源； 

![image-20261201065253047](../study-note/pic/0210.png)

### 【2.4.1】把特殊词元添加到词汇表后的新分词器

这两个特殊词元和<|endoftext|>添加到词汇表； 形成新的分词器，如下

#### 【新词汇表-test0203_p22_vocab_builder.py】

```python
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
```

#### 【新分词器-添加了特殊词元-test0203_p24_tokenizer_v2.py】

<font color=red>新分词器</font>： 能够处理未知单词的文本分词器；

```python
import re

# 把特殊词元添加到词汇表后的新分词器
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    # 编码
    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        # 使用 <|unk|> 替换未知单词
        preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
        ids = [
          self.str_to_int[s] for s in preprocessed
        ]
        return ids

    # 解码
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # 移除特定标点符号前的空格
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text
```

【test0203_p24_tokenizer_v2_test.py-测试新分词器】

```python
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
```

<br>

<font color=red> BPE 分词器</font>：GPT 模型的分词器也不使用<|unk|>词元来处理超出词汇表范围的单词，而是使用 BPE 分词器将单词拆解为子词单元； 

<br>

---

## 【2.5】BPE分词器 

<font color=red>BPE分词器</font>： 把单词拆解为子词单元；

- BPE 分词器用于训练大语言模型，比 如 GPT-2、GPT-3 和 ChatGPT 的原始模型。
- 具体实现： Python 开源库 <font color=red>tiktoken</font>，它基于 Rust 的源代码非常高效地实现了 BPE 算法。
  - 安装 tiktoken库， pip install tiktoken 

 tiktoken库安装后，可以按照以下方式实例化 tiktoken 中的 BPE 分词器； 

```python
# 获取 GPT-2 使用的 BPE 编码方案 
tokenizer = tiktoken.get_encoding("gpt2") 
```

### 【2.5.1】使用BPE分词器分词

#### 【test0205_p29_bpe_tokenizer.py】使用bpe分词器分词

```python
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
```

#### 【test0205_p29_diy_bpe_tokenizer.py】bpe分词器分词后解码还原文本

```python
import os
import tiktoken
from pathlib import Path

tiktoken_cache_dir = str(Path("..", "tiktoken", ".tiktoken"))
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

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

# 把tokenId转为字符串 -- 解码
print("\n\n===把tokenId转为字符串 -- 解码")
decodeResult = bpeTokenizer.decode(tokenIds)
print(decodeResult)
# hello, do you like tea? <|endoftext|> in the sunlit terracesof sumunknownPlace.
```

<font color=red>问题：为什么BPE分词器（或其词汇表）可以识别 hello, sumunknownPlace 这种未知单词</font>？

<br>

### 【2.5.2】BPE分词器原理

BPE 分词器可以正确地编码和解码未知单词，比如“someunknownPlace”。<font color=red>BPE 分词 器是如何做到在不使用<|unk|>词元的前提下处理任何未知词汇的呢</font>；

<font color=red>BPE 算法的原理</font>：是将不在预定义词汇表中的单词分解为更小的子词单元甚至单个字符，从而 能够处理词汇表之外的单词。因此，得益于 BPE 算法，如果分词器在分词过程中遇到不熟悉的 单词，它可以将其表示为子词词元或字符序列；

- BPE 通过将频繁出现的字符合 并为子词，再将频繁出现的子词合并为单词，来迭代地构建词汇表。

![image-20261201194014348](../study-note/pic/0211.png)

<font color=red>将未知单词分解为单个字符的能力确保了分词器以及用其训练的大语言模型能够处理任何文本</font>，即使文本中包含训练数据中不存在的单词。

<br>

## 【2.6】使用滑动窗口进行数据采样

为了生成大语言模型的嵌入向量，<font color=red>接下来的步骤是生成用于训练模型的输入-目标对</font>。

大语言模型通过预测文本序列的下一个单 词来进行预训练， 如下图。

![image-20261201194507923](../study-note/pic/0212.png)

### 【2.6.1】基于滑动窗口的数据加载器

数据加载器：使用滑动窗口（sliding window）方法从训练数据集中提取 图 2-12 所示的输入-目标对（如 ： (LLMs ->  learn), (LLMs learn -> to)）；

【test0206_p31_slide_window_data_input_target_pair.py】

创建用于大模型训练的输入-目标对

```python
import os
from pathlib import Path

import tiktoken

from src.utils import BusiIoUtils

tiktoken_cache_dir = str(Path("..", "tiktoken", ".tiktoken"))
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

print("\n\n=== 使用BPE分词器 ")
# 获取BPE分词器
bpeTokenizer = tiktoken.get_encoding("gpt2")

# 读取verdict小说
print("\n\n=== 读取verdict小说，并用自定义分词器分词")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()
encoded_text = bpeTokenizer.encode(raw_text)
print(len(encoded_text))
# 5145

# 截取前50个词元
encode_sample = encoded_text[50:]

# 创建下一个单词预测任务的输入-目标对
context_size = 4  # 滑动窗口大小=4
x = encode_sample[:context_size]
y = encode_sample[1:context_size + 1]
print(f"x:{x}")
print(f"y:      {y}")
# x:[290, 4920, 2241, 287]
# y:      [4920, 2241, 287, 257]

# 处理多个预测任务
print("\n\n===处理多个预测任务，输出词元id")
for i in range(1, context_size + 1):
    context = encode_sample[:i]
    desired = encode_sample[i]
    print(context, "---->", desired)
# [290] ----> 4920
# [290, 4920] ----> 2241
# [290, 4920, 2241] ----> 287
# [290, 4920, 2241, 287] ----> 257

# 处理多个预测任务 => (用于大模型训练的输入-目标对创建好了)
print("\n\n===处理多个预测任务，输出词元id解码后的词元")
for i in range(1, context_size + 1):
    context = encode_sample[:i]
    desired = encode_sample[i]
    print(bpeTokenizer.decode(context), "---->", bpeTokenizer.decode([desired]))
# and ---->  established
# and established ---->  himself
# and established himself ---->  in
# and established himself in ---->  a
```

<br>

### 【2.6.2】数据加载器

<font color=red>数据加载器</font>：会遍历输入数据集，并将输入和目标以 PyTorch 张量的形式返回，这些 PyTorch 张量可以被视为多维数组。

<font color=red>具体来说，我们的目标是返回两个张量</font>：一个是包含大语言 模型所见的文本输入的输入张量，另一个是包含大语言模型需要预测的目标词元的目标张量； 如图2-13所示； 

![image-20261201203954964](../study-note/pic/0213.png)

【注意】为了实现高效的数据加载器，我们将使用 PyTorch 内置的 Dataset 类和 DataLoader 类。

#### 【一个用于批处理输入和目标的数据集-test0206_p33_dataset.py】

```python
import torch
from torch.utils.data import Dataset, DataLoader

# 一个用于批处理输入和目标的数据集
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        # 对全部文本进行分词
        token_ids = tokenizer.encode(txt)

        # 使用滑动窗口将文本划分为长度为 max_length 的 重叠序列
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    # 返回数据集的总行数
    def __len__(self):
        return len(self.input_ids)

    # 返回数据集的指定行
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
```

<br>

#### 【用于批量生成输入-目标对的数据加载器-test0206_p35_dataloader.py】

```python
import os
from pathlib import Path
import tiktoken
from src.chapter02.GPTDatasetV1 import GPTDatasetV1 as Diy_GPTDatasetV1
from src.utils import BusiIoUtils
import torch
from torch.utils.data import Dataset, DataLoader

tiktoken_cache_dir = str(Path("..", "tiktoken", ".tiktoken"))
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

print("\n\n=== 使用BPE分词器： tiktoken.get_encoding(\"gpt2\") ")
# 获取BPE分词器
bpeTokenizer = tiktoken.get_encoding("gpt2")


# 创建数据加载器
def create_data_loader_v1(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True,
                          num_workers=0):
    # 初始化分词器
    tokenizer = tiktoken.get_encoding("gpt2")
    # 创建数据集
    dataset = Diy_GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        # 如果drop_last为True，且批次大小小于指定的batch_size,则会删除最后一批，以防止在训练期间出现损失剧增
        drop_last=drop_last,
        # 用于预处理的cpu进程数
        num_workers=num_workers
    )
    return dataloader

# 读取verdict小说
print("\n\n=== 使用数据加载器： 读取verdict小说，并用自定义分词器BPE分词")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()

print(raw_text[:10])
# I HAD alwa

# 创建基于BPE分词器的数据加载器
data_loader = create_data_loader_v1(raw_text, batch_size=1, max_length=10, stride=1, shuffle=False)
# 把dataloader转为python迭代器， 以通过python内置的next()获取下一个条目
data_iter = iter(data_loader)

# 获取下一个条目
# first_batch包含两个张量： 第一个张量存储输入词元id， 第二个张量存储目标词元id
first_batch = next(data_iter)
print("first_batch = ", first_batch)
# first_batch =  [tensor([[  40,  367, 2885, 1464]]), tensor([[ 367, 2885, 1464, 1807]])]
# first_batch =  [tensor([[   40,   367,  2885,  1464,  1807,  3619,   402,   271, 10899,  2138]]), tensor([[  367,  2885,  1464,  1807,  3619,   402,   271, 10899,  2138,   257]])]
print("\n\n===通过自定义数据加载器(BPE分词器)对应的迭代器获取加载数据集的下一个条目")

# 使用大于1的批次大小(批次大小是超参数，这里设置为8)
print("\n========== 使用大于1的批次大小(批次大小是超参数，这里设置为8) ")
# 步幅 stride：决定了批次之间输入位移量， 模拟了滑动窗口方法
data_loader2 = create_data_loader_v1(raw_text, batch_size=2, max_length=4, stride=2, shuffle=False)
data_iter2 = iter(data_loader2)
# next(data_iter2)： 加载的数据集的第一个条目包含两个张量： 第一个张量存储输入词元id， 第二个张量存储目标词元id
inputs, targets = next(data_iter2)
print("输入词元id=inputs = \n", inputs)
print("目标词元id=targets = \n", targets)
# 输入词元id=inputs =
#  tensor([[  40,  367, 2885, 1464],
#         [2885, 1464, 1807, 3619]])
# 目标词元id=targets =
#  tensor([[ 367, 2885, 1464, 1807],
#         [1464, 1807, 3619,  402]])
```

参数解释：

- 批次大小-batch_size： pytorch张量第1层维度数； 
- 最大长度-max_length： pytorch张量第2层维度数； 
- 步幅-stride：批次之间输入的位移量， 模拟了滑动窗口方法；如图2-14所示。

![image-20261201212729195](../study-note/pic/0214.png)

<br>

---

## 【2.7】创建词元嵌入 

为大语言模型训练准备输入文本的最后一步是将词元 ID 转换为嵌入向量，如图 2-15 所示。 

<font color=red>初始阶段</font>：必须用随机值初始化这些嵌入权重，这是大语言模型学习的起点。

![image-20261201213040602](../study-note/pic/0215.png)

### 【2.7.1】为大模型训练准备输入文本步骤总结(重要)

<font color=red>为大模型训练准备输入文本的步骤总结</font>：

- 文本分词：把文本分割为词元；
- 词元转换：词元转换为词元id；
- <font color=red>词元嵌入</font>：词元id转换为嵌入向量；

### 【2.7.2】词元id转换为嵌入向量的工作原理

假设有 4 个 ID 分别 为 2、3、5 和 1 的输入词元：

```python
input_ids = torch.tensor([2, 3, 5, 1])
```

假设我们有一张仅包含 6 个单词的小型词汇表，并且想要创建维度为 3 的嵌入；

```python
vocab_size = 6
output_dim = 3
```

利用 vocab_size 和 output_dim 在 PyTorch 中实例化一个嵌入层。此外，为了确保结果 的可重复性，可以将随机种子设置为 123：

```python
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print(embedding_layer.weight)
```

打印嵌入层的底层权重矩阵：

```python
# Parameter containing:
# tensor([[ 0.3374, -0.1778, -0.1690],
#  [ 0.9178, 1.5810, 1.3010],
#  [ 1.2753, -0.2010, -0.1606],
#  [-0.4015, 0.9666, -1.1481],
#  [-1.1589, 0.3255, -0.6315],
#  [-2.8400, -0.7849, -1.4096]], requires_grad=True)
```

可以观察到，权重矩阵具有 6 行 3 列的结构，其中每一行对应词汇表中的 一个词元，每一列则对应一个嵌入维度。

现在将其应用到一个词元 ID 上，以获取嵌入向量：

```python
print(embedding_layer(torch.tensor([3]))) 
# tensor([[-0.4015, 0.9666, -1.1481]], grad_fn=<EmbeddingBackward0>)
```

<font color=red>观察发现（非常重要）</font>：词元 ID 为 3 的嵌入向量与嵌入矩阵中的第 4 行完全相同（由于 Python 的索引从 0 开始，因此它对应索引为 3 的行）。换言之，嵌入层实质上执行的是一种查找操作， 它根据词元 ID 从嵌入层的权重矩阵中检索出相应的行。

<br>

我们已经了解了如何将单个词元 ID 转换为三维嵌入向量。接下来，让我们将这个方法应用 到所有 4 个输入 ID上，如下：

```python
torch.tensor([2, 3, 5, 1])

print(embedding_layer(input_ids))
# tensor([[ 1.2753, -0.2010, -0.1606],
#  [-0.4015, 0.9666, -1.1481],
#  [-2.8400, -0.7849, -1.4096],
#  [ 0.9178, 1.5810, 1.3010]], grad_fn=<EmbeddingBackward0>)
```

这个矩阵中的每一行都是从嵌入权重矩阵中查找获得的，如图 2-16 所示。

![image-20261201214314183](../study-note/pic/0216.png)



现在，我们已经根据词元 ID 创建了嵌入向量。接下来，我们将对这些嵌入向量进行细微的 调整，以编码词元在文本中的位置信息； 参见章节【2.8】。

<br>

## 【2.8】编码单词位置信息

<font color=red>嵌入层的工作机制</font>： 无论词元 ID 在输入序列中的位置如何，相同的词元 ID 始终被映射到相同的向量表示，如图 2-17 所示。

![image-20261202063220312](../study-note/pic/0217.png)

原则上，带有确定性且与位置无关的词元 ID 嵌入能够提升其可再现性。然而，由于大语言 模型的自注意力机制本质上与位置无关，因此向模型中注入额外的位置信息是有帮助的。

<font color=red>可以采用两种位置信息嵌入策略</font>：绝对位置嵌入和相对位置嵌入。

- **绝对位置嵌入（absolute positional embedding）：**直接与序列中的特定位置相关联。对于输入 序列的每个位置，该方法都会向对应词元的嵌入向量中添加一个独特的位置嵌入，以明确指示其 在序列中的确切位置。例如，序列中的第一个词元会有一个特定的位置嵌入，第二个词元则会有 另一个不同的位置嵌入，以此类推，如图 2-18 所示。
- **相对位置嵌入（relative positional embedding）：** 关注的是词元之间的相对位置或距离，而非 它们的绝对位置。这意味着模型学习的是词元之间的“距离”关系，而不是它们在序列中的“具 体位置”。这种方法使得模型能够更好地适应不同长度（包括在训练过程中从未见过的长度）的 序列。

![image-20261202063504507](../study-note/pic/0218.png)

<font color=red>以上两种位置嵌入都旨在提升大语言模型对词元顺序及其相互关系的理解能力</font>，从而实现 更准确、更具上下文感知力的预测。

<font color=red>OpenAI 的 GPT 模型使用的是绝对位置嵌入</font>，这些嵌入会在训练过程中被优化，有别于原始 Transformer 模型中的固定或预定义位置编码。

### 【2.8.1】设定参数

我们将考虑更实际、更实用的嵌 入维度，将输入的词元编码为 256 维的向量表示。

假设这些词元 ID 是由 我们之前实现的词汇量为 50 257 的 BPE 分词器创建的

```python
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
```

使用上述的 token_embedding_layer，当我们从数据加载器中采样数据时，每个批次中的每 个词元都将被嵌入为一个 <font color=red>256 维的向量</font>。如果设定批次大小为 8，且每个批次包含 4 个词元，则 <font color=red>结果将是一个 8×4×256 的张量</font>。

#### 【使用参数初始化数据加载器】

```python
# 创建嵌入层
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

max_length = 4
# 读取verdict小说
print("\n\n=== 读取verdict小说，并用自定义分词器分词")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()

print("\n\n=== create_data_loader_v1() 创建数据加载器")
data_loader = create_data_loader_v1(raw_text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False)
data_iter = iter(data_loader)
# input是第一批词元id数组，每批大小为8行
inputs, targets = next(data_iter)
print("\n inputs=", inputs)
print("\n inputs.shape=", inputs.shape)

# inputs = tensor([[40, 367, 2885, 1464],
#                  [1807, 3619, 402, 271],
#                  [10899, 2138, 257, 7026],
#                  [15632, 438, 2016, 257],
#                  [922, 5891, 1576, 438],
#                  [568, 340, 373, 645],
#                  [1049, 5975, 284, 502],
#                  [284, 3285, 326, 11]])
#
# inputs.shape = torch.Size([8, 4])
```

<font color=red>张量维度补充说明</font>：词元 ID 张量的维度为 8×4，这表明数据批次包含 8 个文本样本，每个样本由 4 个词 元组成。

#### 【使用嵌入层将这些词元 ID 嵌入 256 维的向量中】

```python
# 使用嵌入层把这些词元id嵌入256维的向量中
# 创建嵌入层
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print("\n===使用嵌入层把这些词元id嵌入256维的向量中， 批次大小=8，每个批次有4个词元，故得到8*4*256的张量（多维数组）")
# inputs: 第1批词元id数组 
token_embeddings = token_embedding_layer(inputs)
print("\ntoken_embeddings.shape = ", token_embeddings.shape)
# token_embeddings.shape =  torch.Size([8, 4, 256])
```

补充说明： 该张量的维度为 8×4×256，这意味着每个词元 ID 都已被嵌入一个 256 维的向量中。

### 【2.8.2】绝对位置嵌入 

为了获取 GPT 模型所采用的绝对位置嵌入，只需创建一个维度与 token_embedding_layer 相同的嵌入层即可：

```python
# 创建一个维度与 token_embedding_layer 相同的嵌入层（用于位置嵌入）
print("\n=== 创创建一个维度与 token_embedding_layer 相同的位置嵌入层-position_embeddings_layer")
context_length = max_length # 4
position_embeddings_layer = torch.nn.Embedding(context_length, output_dim)
position_embeddings = position_embeddings_layer(torch.arange(context_length))
print("\nposition_embeddings.shape = ", position_embeddings.shape)
# position_embeddings.shape =  torch.Size([4, 256])
```

【torch.arange()的说明】生成一个从0开始递增，直至最大输入长度减1的数值序列； 

```python
context_length = 4
temp = torch.arange(context_length)
print(type(temp)) # <class 'torch.Tensor'>
print(temp) # tensor([0, 1, 2, 3])
```

<font color=red>context_length说明</font>：表示模 型支持的输入块的最大长度。我们将其设置为与输入文本的最大长度一致。在实际情况中，输入 文本的长度可能会超出模型支持的块大小，这时需要截断文本。

### 【2.8.3】向词元嵌入张量注入位置嵌入张量（位置信息）

可以看到，位置嵌入张量由 4 个 256 维的向量组成。接下来，可以将这些向量直接添加到词元嵌 入中。PyTorch 会在每个批次中的每个 4×256 维的词元嵌入张量上都添加一个 4×256 维的  pos_embeddings 张量。【批次大小参数为8，即每个张量共8个批次】

```python
# pytorch会在每个批次中的每个 4*256 维的词元嵌入张量上都添加一个 4*256 维度的pos_embeddings张量：
print("\n=== pytorch会在每个批次中的每个 4*256 维的词元嵌入张量上都添加一个 4*256 维度的pos_embeddings张量：")
input_embeddings = token_embeddings + position_embeddings
print("\ninput_embeddings = token_embeddings + position_embeddings")
print("\ninput_embeddings.shape = ", input_embeddings.shape) # torch.Size([8, 4, 256])
print("\n备注：1.张量就是多维数组（向量或向量的向量）； 2.嵌入或embedding就是向量")
```

### 【2.8.4】输入嵌入流水线

如图 2-19 所示，我们创建的 input_embeddings 是已经可以被大语言模型核心模块处理的 嵌入输入示例。

![image-20261203071144840](../study-note/pic/0219.png)

### 【总结】处理文本数据代码汇总 

【代码-test0207_p41_dataloader_high_dim.py】

```python
import torch
from pathlib import Path
from src.utils import BusiIoUtils
from src.chapter02.test0206_p35_dataloader import create_data_loader_v1 as create_data_loader_v1

max_length = 4
# 读取verdict小说
print("\n\n=== 读取verdict小说，并用自定义分词器分词")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()

print("\n\n=== create_data_loader_v1() 创建数据加载器")
data_loader = create_data_loader_v1(raw_text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False)
data_iter = iter(data_loader)
# input是第一批词元id数组，每批大小为8行
inputs, targets = next(data_iter)
print("\n inputs=", inputs)
print("\n inputs.shape=", inputs.shape)

# inputs = tensor([[40, 367, 2885, 1464],
#                  [1807, 3619, 402, 271],
#                  [10899, 2138, 257, 7026],
#                  [15632, 438, 2016, 257],
#                  [922, 5891, 1576, 438],
#                  [568, 340, 373, 645],
#                  [1049, 5975, 284, 502],
#                  [284, 3285, 326, 11]])
#
# inputs.shape = torch.Size([8, 4])

# 使用嵌入层把这些词元id嵌入256维的向量中
# 创建嵌入层
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print("\n===使用嵌入层把这些词元id嵌入256维的向量中， 批次大小=8，每个批次有4个词元，故得到8*4*256的张量（多维数组）")
token_embeddings = token_embedding_layer(inputs)
print("\ntoken_embeddings.shape = ", token_embeddings.shape)
# token_embeddings.shape =  torch.Size([8, 4, 256])

# 创建一个维度与 token_embedding_layer 相同的嵌入层（用于位置嵌入）
print("\n=== 创创建一个维度与 token_embedding_layer 相同的位置嵌入层-position_embeddings_layer")
context_length = max_length # 4
position_embeddings_layer = torch.nn.Embedding(context_length, output_dim)
position_embeddings = position_embeddings_layer(torch.arange(context_length))
print("\nposition_embeddings.shape = ", position_embeddings.shape)
# position_embeddings.shape =  torch.Size([4, 256])

# pytorch会在每个批次中的每个 4*256 维的词元嵌入张量上都添加一个 4*256 维度的pos_embeddings张量：
print("\n=== pytorch会在每个批次中的每个 4*256 维的词元嵌入张量上都添加一个 4*256 维度的pos_embeddings张量：")
input_embeddings = token_embeddings + position_embeddings
print("\ninput_embeddings = token_embeddings + position_embeddings")
print("\ninput_embeddings.shape = ", input_embeddings.shape) # torch.Size([8, 4, 256])
print("\n备注：1.张量就是多维数组（向量或向量的向量）； 2.嵌入或embedding就是向量")
```

<br>

---

# 【3】编码注意力机制

<font color=red>构建大语言模型的3个主要阶段</font>：

- 第1阶段：实现模型架构和准备数据； 
- <font color=red>第2阶段：预训练大语言 模型以获得基础模型；【本章主要讨论第2阶段】</font>
- 第3阶段：微调基础模型以得到个人助手或文本分类器； 

![image-20261203071823004](../study-note/pic/0301.png)

本章将实现 <font color=red>4 种注意力机制的变体</font>，如图 3-2 所示。这些变体中的每一个都是在前一个的基 础上逐步建立的，最终目的是实现一种紧凑、高效的多头注意力机制，并在第 4 章中将其集成到 大语言模型的架构中。

- 简化的自注意力；
- 自注意力；
- 因果注意力；
- 多头注意力；

![image-20261204064840753](../study-note/pic/0302.png)

## 【3.1】长序列建模中的问题

问题： 在大语言模型出现之前的<font color=red>没有注意力机制的架构中所存在的问题</font>。假设我们想要开发一个将文本从一种语言翻译成另一种语 言的语言翻译模型。如图 3-3 所示，由于源语言和目标语言的语法结构不同，我们无法简单地逐 个单词进行翻译。

![image-20261204065215667](../study-note/pic/0303.png)

解决方法：为了处理这个问题，<font color=red>通常使用一个包含编码器和解码器两个子模块的深度神经网络</font>。编码器 首先读取和处理整个文本，解码器则负责生成翻译后的文本。

### 【3.1.1】循环神经网络中的编码器与解码器

在 Transformer 出现之前，<font color=red>循环神经网络（recurrent neural network，RNN）是语言翻译中最 流行的编码器-解码器架构</font>。RNN 是一种将前一步骤的输出作为当前步骤的输入的神经网络，它非常适合处理像文本这样的序列数据。

![image-20261204065900667](../study-note/pic/0304.png)

<font color=red>隐藏状态认为是一种嵌入向量</font>：编码器部分 会将整个输入文本处理成一个隐藏状态（记忆单元）。然后解码器会使用这个隐藏状态来生成输 出。你可以将这个隐藏状态视为一种嵌入向量。

<font color=red>编码器-解码器 RNN 的一个主要限制</font>：，在解码阶段，RNN 无法直接访问编码器中的早期 隐藏状态。因此，它只能依赖当前的隐藏状态，这个状态包含了所有相关信息。这可能导致上下 文丢失，特别是在复杂句子中，依赖关系可能跨越较长的距离。

- 但 编码器-解码器 RNN 存在的这个缺陷对注意力机制的设计起到了促进作用。

## 【3.2】使用注意力机制捕捉数据依赖关系

为解决RNN无法翻译复杂句子的问题， 研究人员在 2014 年为 RNN 开发了<font color=red> Bahdanau 注意力机制</font>（以该研究论文的第一作者 命名，更多信息请参见附录 B）。

- 该机制对编码器-解码器 RNN 进行了修改，使得解码器在每个 解码步骤中可以选择性地访问输入序列的不同部分，如图 3-5 所示。

![image-20261204070557905](../study-note/pic/0305.png)

<font color=red>上图重点内容总结</font>： 这 意味着对于生成一个特定的输出词元，某些输入词元比其他输入词元更重要。

### 【3.2.1】提出最初的Transformer架构

仅仅 3 年后，研究人员发现 RNN 并不是构建自然语言处理深度神经网络的必需 架构，并提出了<font color=red>最初的 Transformer 架构</font>（在第 1 章中讨论过），其中包括受 Bahdanau 注意力机 制启发的<font color=red>自注意力机制</font>。

- 在计算序列表示时，自注意力机制允许输入序列中的每个位置关注同一序列中的所有位置。<font color=red> 自注意力机制是基于 Transformer 架构的当代大语言模型（如 GPT 系列）的关键组成部分</font>。

本章的重点是编码并理解类 GPT 模型中使用的自注意力机制，如图 3-6 所示。

![image-20261204071406792](../study-note/pic/0306.png)

## 【3.3】通过自注意力机制关注输入的不同部分

自 注意力机制是所有基于 Transformer 架构的大语言模型的基石。

- <font color=red>在自注意力机制中，“自”指的是</font>：该机制通过关联单个输入序列中的不同位置来计算注意 力权重的能力。它可以评估并学习输入本身各个部分之间的关系和依赖，比如句子中的单词 或图像中的像素。

### 【3.3.1】无可训练权重的简单自注意力机制

![image-20261205071110854](../study-note/pic/0307.png)

【图片说明】图 3-7 显示了一个输入序列，记为 $\vec{x}=(x^{(1)},x^{(2)},...,x^{(T)})$，它由$T$ 个元素组成，分别表示为$x^{(1)} $  到 $x^{(T)} $ 。这个序列 通常代表文本（如一个句子），并且该文本已经被转换为词元嵌入。

<font color=red>上下文向量（context vector）定义：</font> 一种包含了序列中所有元素信息的嵌入向量；是所有输入向量的加权总和，通过将每个输入向量与其对应的注意力权重相乘获得(p53)；

- 上下文向量在自注意力机制中起着关键作用。它们的目的是通过结合序列中其他所有元素的信息，为输入序列（如一个句子）中的每个元素创建丰富表示，如图 3-7 所示。             
- 稍后我们将添加可训练的权重，以帮助大语言模型学习如何构建这些上下文向量，使它们能用于生成下一个词元。           

<font color=red>在自注意力机制中，我们的目标是</font>：为输入序列中的每个元素$x^{(i)}$ 计算上下文向量 $z^{(i)}$ 。

![image-20261205072656046](../study-note/pic/0308.png)

计算$x^{(2)}$与其他词元的点积，即计算$x^{(2)}$与其他词元的相似性，或者计算$x^{(2)}$与其他词元之间的<font color=red>注意力分数（相似性）</font>，然后做归一化，如下。

- <font color=red>归一化的主要目的</font>：是获得总和为 1 的注意力权重。这种归一化是一个惯例，有助于解释结果，并能维持 大语言模型的训练稳定性。 

【test0303_p51_compute_score.py】

```python
import torch

# 定义词元嵌入向量
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts (x^3)
     [0.22, 0.58, 0.33],  # with (x^4)
     [0.77, 0.25, 0.10],  # one (x^5)
     [0.05, 0.80, 0.55]]  # step (x^6)
)

# 计算词元x2的注意力分数， 通过计算查询词元 x_2 与其他所有输入词元的点积来确定这些分数
query = inputs[1]
print("inputs.shape = ", inputs.shape)  # torch.Size([6, 3])
print("inputs.shape[0] = ", inputs.shape[0])  # inputs.shape[0] =  6

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2) # tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])

# 归一化： 归一化的主要目的是获得总和为 1 的注意力权重。
print("\n=== 归一化")
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print("Attention weights:", attn_weights_2_tmp)
print("Sum:", attn_weights_2_tmp.sum())
# Attention weights: tensor([0.1455, 0.2278, 0.2249, 0.1285, 0.1077, 0.1656])
# Sum: tensor(1.0000)
```

![image-20261206195100899](../study-note/pic/0309.png)

$w_{21}$ 表示第1个词元对词元$x^{(2)}$ 的注意力分数或权重； 

#### 【3.3.1.1】使用softmax做归一化 

【test0303_p51_compute_score_softmax.py】

```python
import torch

# ========== 使用softmax做归一化 ==========
# 定义词元嵌入向量
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts (x^3)
     [0.22, 0.58, 0.33],  # with (x^4)
     [0.77, 0.25, 0.10],  # one (x^5)
     [0.05, 0.80, 0.55]]  # step (x^6)
)

# 计算词元x2的注意力分数， 通过计算查询词元 x_2 与其他所有输入词元的点积来确定这些分数
query = inputs[1]
print("inputs.shape = ", inputs.shape)  # torch.Size([6, 3])
print("inputs.shape[0] = ", inputs.shape[0])  # inputs.shape[0] =  6

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2)

# 基于 softmax 做归一化
print("\n=== 基于 softmax 做归一化 ")
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)
print("Attention weights:", attn_weights_2_naive)
print("Sum:", attn_weights_2_naive.sum())
# Attention weights: tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
# Sum: tensor(1.0000)
```

【<font color=red>注意</font>】这种简单的 softmax 实现（softmax_naive）在处理大输入值或小输入值时可能会 遇到数值稳定性问题，比如溢出和下溢。因此，在实践中建议使用 softmax 的 PyTorch 实现，该 实现经过了大量性能优化。

##### 【使用PyTorch库softmax函数对注意力分数归一化】

```python
import torch

# ========== 使用softmax做归一化 ==========
# 定义词元嵌入向量
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts (x^3)
     [0.22, 0.58, 0.33],  # with (x^4)
     [0.77, 0.25, 0.10],  # one (x^5)
     [0.05, 0.80, 0.55]]  # step (x^6)
)

# 计算词元x2的注意力分数， 通过计算查询词元 x_2 与其他所有输入词元的点积来确定这些分数
query = inputs[1]
print("inputs.shape = ", inputs.shape)  # torch.Size([6, 3])
print("inputs.shape[0] = ", inputs.shape[0])  # inputs.shape[0] =  6

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2)

# 基于 softmax 做归一化
print("\n=== 基于 pytorch.softmax 做归一化 ")
attn_weights_2_torch_softmax = torch.softmax(attn_scores_2, dim=0)
print("Attention weights:", attn_weights_2_torch_softmax)
print("Sum:", attn_weights_2_torch_softmax.sum())
# Attention weights: tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
# Sum: tensor(1.)
```

#### 【计算词元的上下文向量】

<font color=red>上下文向量</font>：x_i对x2的权值（注意力权重） 乘上 x_i的嵌入向量，并累加后得到对应x2的上下文向量 context_vector_2，记为 $z^{(2)}$；

【test0301_p53_compute_context_vector.py】

```python
import torch

inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

print("\n\n=== 计算注意力分数")
# 把第2个元素作为查询词元
query = inputs[1]
print("inputs.shape = ", inputs.shape) # torch.Size([6, 3])
print("inputs.shape[0] = ", inputs.shape[0]) # 6
# 使用随机数初始化注意力分数
attention_score_2 = torch.empty(inputs.shape[0])

# 计算词元x2的注意力分数， 通过计算查询词元 x_2 与其他所有输入词元的点积来确定这些分数
for i, x_i in enumerate(inputs):
    attention_score_2[i] = torch.dot(x_i, query)
print("attention_score_2 = ", attention_score_2)
# attention_score_2 =  tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])

# 使用pytorch.softmax函数进行朴素归一化
print("\n=====================使用pytorch.softmax函数对x2的注意力分数进行朴素归一化， 得到x2的注意力权重")
attention_weight_2_normalization_torch = torch.softmax(attention_score_2, dim=0)
print("attention_weight_2_normalization_torch = ", attention_weight_2_normalization_torch)
print("attention_weight_2_normalization_torch.sum() = ", attention_weight_2_normalization_torch.sum())
# attention_weight_2_normalization_torch =  tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
# attention_weight_2_normalization_torch.sum() =  tensor(1.)

print("\n\n==================== 计算x2的上下文向量z2")
# 把第2个元素作为查询词元
query = inputs[1]
context_vector_2 = torch.zeros(query.shape)
print("context_vector_2 = ", context_vector_2)
# context_vector_2 =  tensor([0., 0., 0.])

for i, x_i in enumerate(inputs):
    # x_i对x2的权值（注意力权重） 乘上 x_i的嵌入向量，并累加后得到对应x2的上下文向量 context_vector_2
    context_vector_2 += attention_weight_2_normalization_torch[i] * x_i
print("context_vector_2 = ", context_vector_2)
# context_vector_2 =  tensor([0.4419, 0.6515, 0.5683])

# ========== 我是分割线 ==========
# attention_weight_2_normalization_torch =  tensor(0.1385) , x_i =  tensor([0.4300, 0.1500, 0.8900])
```

![image-20261206201347695](../study-note/pic/0310.png)

### 【3.3.2】计算简单自注意力机制下所有输入词元的注意力权重 

简单自注意力机制：指无可训练权重的

![image-20261206201502807](../study-note/pic/0311.png)

#### 【3.3.2.1】计算所有词元的上下文向量 

计算所有词元的上下文向量的步骤：

- 计算注意力分数；
- 计算注意力权重；
- 计算上下文向量；

![image-20261207063751119](../study-note/pic/0312.png)

方法1：使用for循环；

```python
# 标题： 计算所有输入词元的注意力权重
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

# 计算所有输入词元的注意力分数
print("\n\n=== 第1步：计算所有输入词元的注意力分数： 方法1-使用for循环")
all_attention_scores_1 = torch.empty(6, 6)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        # 计算xi对xj的注意力分数（即xi对xj的相似度）
        all_attention_scores_1[i, j] = torch.dot(x_i, x_j)
print("all_attention_scores = ", all_attention_scores_1)
```

方法2：使用矩阵乘法 

```python
print("\n\n=== 第1步：计算所有输入词元的注意力分数： 方法2-使用矩阵乘法")
all_attention_scores_2 = inputs @ inputs.T
print("使用矩阵乘法计算词元间的注意力分数， all_attention_scores_2 = ", all_attention_scores_2)
# all_attention_scores_2 =  tensor([[0.9995, 0.9544, 0.9422, 0.4753, 0.4576, 0.6310],
#         [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865],
#         [0.9422, 1.4754, 1.4570, 0.8296, 0.7154, 1.0605],
#         [0.4753, 0.8434, 0.8296, 0.4937, 0.3474, 0.6565],
#         [0.4576, 0.7070, 0.7154, 0.3474, 0.6654, 0.2935],
#         [0.6310, 1.0865, 1.0605, 0.6565, 0.2935, 0.9450]])
```

对每一行进行<font color=red>softmax归一化</font>：

```python
print("\n\n 第2步：注意力分数归一化，得到所有词元的注意力权重")
all_attention_weights = torch.softmax(all_attention_scores_2, dim=-1)
print("all_attention_weights = ", all_attention_weights)
# all_attention_weights =  tensor([[0.2098, 0.2006, 0.1981, 0.1242, 0.1220, 0.1452],
#         [0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581],
#         [0.1390, 0.2369, 0.2326, 0.1242, 0.1108, 0.1565],
#         [0.1435, 0.2074, 0.2046, 0.1462, 0.1263, 0.1720],
#         [0.1526, 0.1958, 0.1975, 0.1367, 0.1879, 0.1295],
#         [0.1385, 0.2184, 0.2128, 0.1420, 0.0988, 0.1896]])
```

计算全部词元的上下文向量：

```python
# all_attention_weights[1][2] 表示词元1与词元2间的相似性度量， all_attention_weights[3][2]表示词元3与词元2的相似性度量

print("\n\n 第3步：使用注意力权重通过矩阵乘法计算所有词元的上下文向量")
all_token_context_vectors = all_attention_weights @ inputs
print("all_token_context_vectors = ", all_token_context_vectors)
# all_token_context_vectors =  tensor([[0.4421, 0.5931, 0.5790],
#         [0.4419, 0.6515, 0.5683],
#         [0.4431, 0.6496, 0.5671],
#         [0.4304, 0.6298, 0.5510],
#         [0.4671, 0.5910, 0.5266],
#         [0.4177, 0.6503, 0.5645]])
```

<br>

---

## 【3.4】实现带可训练权重的自注意力机制

接下来，我们将实现在原始 Transformer 架构、GPT 模型和大多数其他流行的大语言模型中 使用的自注意机制。<font color=red>这种自注意力机制也被称为缩放点积注意力</font>。

### 【3.4.0】自注意力机制嵌入过程 

![image-20261207064850973](../study-note/pic/0313.png)

之前，我们实现了一个简化的注意力机制，以理解注意力机制背后的基本原理。<font color=red>现在，我们将为此注意力机制添加可训练的权重。之后，我们将通过添加因果掩码和多头机制来扩展这种自注意力机制</font>。

如图 3-13 所示，带有可训练权重的自注意力机制是建立在先前概念之上的：我们希望将上下文向量计算为某个特定输入元素对于序列中所有输入向量的加权和。

#### 【3.4.0.1】带有可训练权重的自注意力机制与不可训练权重的简单自注意力机制区别

带有可训练权重的自注意力机制：引入了在模型训练期间更新的权重矩阵； 

<br>

### 【3.4.1】逐步计算注意力权重

<font color=red>本节将通过引入 3 个可训练的权重矩阵 $W_q$、$W_k$ 和 $ W_v$，一步一步地实现自注意力机制</font>。这 3 个矩阵用于将嵌入的输入词元 $x^{(i)}$分别映射为查询向量、键向量和值向量，如图 3-14 所示。

![image-20261207070927345](../study-note/pic/0314.png)

#### 【3.4.1.1】计算所有词元的上下文向量

##### 【3.4.1.1.1】计算查询向量Q，键向量K与值向量V

```python
import torch

# 标题： 计算所有输入词元的注意力权重-实现带可训练权重的自注意力机制
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55]  # x_6
    ]
)

# 3.4.1 逐步计算注意力权重
x_2 = inputs[1]
# 输入d_in的嵌入维度等于3， 输出d_out的嵌入维度等于2
d_in = inputs.shape[1]
d_out = 2
print("inputs.shape = ", inputs.shape) # torch.Size([6, 3])

# 初始化3个权重矩阵，包括查询向量 W_query， 键向量 W_key，值向量 W_value
print("\n\n===初始化3个权重矩阵，包括查询向量W_query， 键向量W_key，值向量W_value")
torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
print("W_query = ", W_query)
print("W_key = ", W_key)
print("W_value = ", W_value)

# W_query =  Parameter containing:
# tensor([[0.2961, 0.5166],
#         [0.2517, 0.6886],
#         [0.0740, 0.8665]])
# W_key =  Parameter containing:
# tensor([[0.1366, 0.1025],
#         [0.1841, 0.7264],
#         [0.3153, 0.6871]])
# W_value =  Parameter containing:
# tensor([[0.0756, 0.1966],
#         [0.3164, 0.4017],
#         [0.1186, 0.8274]])

# 计算查询向量， 键向量，值向量
print("\n\n===计算x_2的查询向量， 键向量，值向量")
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value
print("query_2 = ", query_2)
print("key_2 = ", key_2)
print("value_2 = ", value_2)
# query_2 =  tensor([0.4306, 1.4551])
# key_2 =  tensor([0.4433, 1.1419])
# value_2 =  tensor([0.3951, 1.0037])

# 通过矩阵乘法计算所有的键向量和值向量
print("\n\n===通过矩阵乘法计算所有输入向量的键向量和值向量")
keys = inputs @ W_key
values = inputs @ W_value
print("keys = ", keys)
print("values = ", values)
# 从输出可以看出，可以把三维度词元降低到二维
# keys =  tensor([[0.3669, 0.7646],
#         [0.4433, 1.1419],
#         [0.4361, 1.1156],
#         [0.2408, 0.6706],
#         [0.1827, 0.3292],
#         [0.3275, 0.9642]])
# values =  tensor([[0.1855, 0.8812],
#         [0.3951, 1.0037],
#         [0.3879, 0.9831],
#         [0.2393, 0.5493],
#         [0.1492, 0.3346],
#         [0.3221, 0.7863]])
```

【权重参数与注意力权重区别】

- 在权重矩阵 W 中，“权重”是“权重参数”的简称，表示在训练过程中优化的神经网络参数。这与注意力权重是不同的。正如我们已经看到的，注意力权重决定了上下文向量对输入的不同部分的依赖程度（网络对输入的不同部分的关注程度）。


- 总之，<font color=red>权重参数是定义网络连接的基本学习系数，而注意力权重是动态且特定于上下文的值</font>。

##### 【3.4.1.1.2】计算注意力分数

![image-20261207072649759](../study-note/pic/0315.png)

```python
# 计算注意力分数
print("\n\n===计算x_2的注意力分数")
keys_2 = keys[1] # x_2的键向量
# x_2的查询向量 点乘 x_2的键向量 得到 x_2的注意力分数
attention_score_22 = query_2.dot(keys_2)
print("attention_score_22 = ", attention_score_22)
# attention_score_22 =  tensor(1.8524)

# 通过矩阵乘法计算所有词元(x_1~x_6)对x_2的的注意力分数(向量相似性， x_2点积x_i, i~6)
attention_score_2 = query_2 @ keys.T
print("attention_score_2 = ", attention_score_2)
# attention_score_2 =  tensor([1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440])
```

<br>

##### 【3.4.1.1.3】把注意力分数转换为注意力权重并归一化

![image-20261207224341605](../study-note/pic/0316.png)



【test0304_p58_trainable_weight_self_attention.py】

```python
# 把注意力分数转换为注意力权重并归一化
print("\n===把注意力分数转换为注意力权重并归一化")
d_k = keys.shape[-1]
print("d_k = ", d_k)
# d_k =  2
attention_score_weights_2 = torch.softmax(attention_score_2 / d_k ** 0.5, dim=-1)
print("attention_score_weights_2 = ", attention_score_weights_2)
# attention_score_weights_2 =  tensor([0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820])
```

<br>

##### 【3.4.1.1.4】计算上下文向量

![image-20261207224613447](../study-note/pic/0317.png)

【test0304_p58_trainable_weight_self_attention.py】

```python
# 通过对值向量进行加权求和来计算上下文向量
# 其中， 注意力权重作为加权因子， 用于权衡每个值向量的重要性。
print("\n===通过对值向量进行加权求和来计算上下文向量")
context_vector_2 = attention_score_weights_2 @ values
print("context_vector_2 = ", context_vector_2)
# attention_score_weights_2 向量维度为：1*6； values矩阵维度为：6*2
# context_vector_2 =  tensor([0.3061, 0.8210]) ; 维度为 1*2 
```

##### 【基于QKV计算给定词元的上下文向量】

【test0304_p58_trainable_weight_self_attention.py】

```python
import torch

# 标题： 计算所有输入词元的注意力权重-实现带可训练权重的自注意力机制
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55]  # x_6
    ]
)

# 3.4.1 逐步计算注意力权重
x_2 = inputs[1]
# 输入d_in的嵌入维度等于3， 输出d_out的嵌入维度等于2
d_in = inputs.shape[1]
d_out = 2
print("inputs.shape = ", inputs.shape) # torch.Size([6, 3])

# 初始化3个权重矩阵，包括查询向量 W_query， 键向量 W_key，值向量 W_value
print("\n\n===初始化3个权重矩阵，包括查询向量W_query， 键向量W_key，值向量W_value")
torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
print("W_query = ", W_query)
print("W_key = ", W_key)
print("W_value = ", W_value)

# W_query =  Parameter containing:
# tensor([[0.2961, 0.5166],
#         [0.2517, 0.6886],
#         [0.0740, 0.8665]])
# W_key =  Parameter containing:
# tensor([[0.1366, 0.1025],
#         [0.1841, 0.7264],
#         [0.3153, 0.6871]])
# W_value =  Parameter containing:
# tensor([[0.0756, 0.1966],
#         [0.3164, 0.4017],
#         [0.1186, 0.8274]])

# 计算查询向量， 键向量，值向量
print("\n\n===计算x_2的查询向量， 键向量，值向量")
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value
print("query_2 = ", query_2)
print("key_2 = ", key_2)
print("value_2 = ", value_2)
# query_2 =  tensor([0.4306, 1.4551])
# key_2 =  tensor([0.4433, 1.1419])
# value_2 =  tensor([0.3951, 1.0037])

# 通过矩阵乘法计算所有的键向量和值向量
print("\n\n===通过矩阵乘法计算所有输入向量的键向量和值向量")
keys = inputs @ W_key
values = inputs @ W_value
print("keys = ", keys)
print("values = ", values)
# 从输出可以看出，可以把三维度词元降低到二维
# keys =  tensor([[0.3669, 0.7646],
#         [0.4433, 1.1419],
#         [0.4361, 1.1156],
#         [0.2408, 0.6706],
#         [0.1827, 0.3292],
#         [0.3275, 0.9642]])
# values =  tensor([[0.1855, 0.8812],
#         [0.3951, 1.0037],
#         [0.3879, 0.9831],
#         [0.2393, 0.5493],
#         [0.1492, 0.3346],
#         [0.3221, 0.7863]])

# 计算注意力分数
print("\n\n===计算x_2的注意力分数")
keys_2 = keys[1] # x_2的键向量
# x_2的查询向量 点乘 x_2的键向量 得到 x_2的注意力分数
attention_score_22 = query_2.dot(keys_2)
print("attention_score_22 = ", attention_score_22)
# attention_score_22 =  tensor(1.8524)

# 通过矩阵乘法计算所有词元对x2的的注意力分数(向量相似性， x_2点积x_i, i~6)
attention_score_2 = query_2 @ keys.T
print("attention_score_2 = ", attention_score_2)
# attention_score_2 =  tensor([1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440])

# 把注意力分数转换为注意力权重并归一化
print("\n===把注意力分数转换为注意力权重并归一化")
d_k = keys.shape[-1]
print("d_k = ", d_k)
# d_k =  2
attention_score_weights_2 = torch.softmax(attention_score_2 / d_k ** 0.5, dim=-1)
print("attention_score_weights_2 = ", attention_score_weights_2)
# attention_score_weights_2 =  tensor([0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820])

# 通过对值向量进行加权求和来计算上下文向量
# 其中， 注意力权重作为加权因子， 用于权衡每个值向量的重要性。
print("\n===通过对值向量进行加权求和来计算上下文向量")
context_vector_2 = attention_score_weights_2 @ values
print("context_vector_2 = ", context_vector_2)
# context_vector_2 =  tensor([0.3061, 0.8210])
```

<br>

#### 【3.4.1.2】为什么要用查询、键和值向量

在注意力机制中，“键”（key）、“查询”（query）和“值”（value）这些术语借用自信息检 索和数据库领域，这些领域使用类似的概念来进行信息存储、搜索和检索。 

- <font color=red>查询：类似于数据库中的搜索查询</font>。它代表了模型当前关注或试图理解的项（比如句子中的 一个单词或词元）。查询用于探测输入序列中的其他部分，以确定对它们的关注程度。 
- <font color=red>键：类似于用于数据库索引和搜索的键</font>。在注意力机制中，输入序列中的每个项（比如句 子中的每个单词）都有一个对应的键。这些键用于与查询进行匹配。 
- <font color=red>值：类似于数据库中键-值对中的值</font>。它表示输入项的实际内容或表示。一 旦模型确定哪些键以及哪些输入部分与查询（当前关注的项）最相关，它就会检索相应的值。

#### 【3.4.1.3】基于QKV权重矩阵计算词元2的上下文向量的diy推导

![image-20261207224613447diy](../study-note/pic/diy-0317.jpg)

---

### 【3.4.2】实现一个简化的自注意力python类 

#### 【一个简化的自注意力类】

【test0304_p63_simplified_self_attention_v1.py】

```python
import torch
import torch.nn as nn
# 标题： 实现一个简化的自注意力python类

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        # 定义 Q，K，V矩阵
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))
        # W_query/W_key/W_value.shape = (3, 2)

    # 前向传播
    # inputs表示所有词元向量(行向量)
    def forward(self, inputs):
        # 步骤1： 执行矩阵向量乘法计算查询向量， 键向量，值向量，即 QKV对给定向量x执行变换得到=> 查询，键以及值向量
        # 如 inputs.shape=(6,3), W_key.shape=(3,2), 则 (keys,queries,values).shape=(6,2)
        keys = inputs @ self.W_key  # => keys.shape = (6,2)
        queries = inputs @ self.W_query # => queries.shape = (6,2)
        values = inputs @ self.W_value # => values.shape = (6,2)
        # 通过把 词元x的查询向量queries 与 所有词元键向量矩阵 执行矩阵乘法： 得到所有词元对x的的注意力分数(向量相似性， x点积x_i, i~n)
        # attention_scores.shape=(6,6)
        attention_scores = queries @ keys.T
        # 把注意力分数转换为注意力权重并归一化
        # attention_scores_weights.shape = (6,6)
        attention_scores_weights = torch.softmax(attention_scores/keys.shape[-1] ** 0.5, dim=-1) # 归一化
        # 通过对值向量进行加权求和来计算上下文向量: 其中， 注意力权重作为加权因子， 用于权衡每个值向量的重要性。
        # 创建上下文向量： context_vector.shape = (6,2)
        context_vector = attention_scores_weights @ values
        print("\n========== 我是分割线 start ==========")
        print("inputs = ", inputs)
        print("keys.shape = ", keys.shape, "; questions.shape = ", queries.shape, "; values.shape = ", values.shape)
        print("attention_scores.shape = ", attention_scores.shape)
        print("attention_scores_weights.shape = ", attention_scores_weights.shape, "; context_vector = ", context_vector.shape)
        print("\n========== 我是分割线 end ==========\n")
        return context_vector
```

【维度打印结果】

```python
# ========== 我是分割线 start ==========
# inputs =  tensor([[0.4300, 0.1500, 0.8900],
#         [0.5500, 0.8700, 0.6600],
#         [0.5700, 0.8500, 0.6400],
#         [0.2200, 0.5800, 0.3300],
#         [0.7700, 0.2500, 0.1000],
#         [0.0500, 0.8000, 0.5500]])
# keys.shape =  torch.Size([6, 2]) ; questions.shape =  torch.Size([6, 2]) ; values.shape =  torch.Size([6, 2])
# attention_scores.shape =  torch.Size([6, 6])
# attention_scores_weights.shape =  torch.Size([6, 6]) ; context_vector =  torch.Size([6, 2])
# 
# ========== 我是分割线 end ==========
```



![image-20261208071929665](../study-note/pic/0318.png)

#### 【测试用例-简化的自注意力类】

【test0304_p63_simplified_self_attention_v1_main.py】

```python
import torch
from src.chapter03.test0304_p63_simplified_self_attention_v1 import SelfAttention_v1

## 标题： 实现一个简化的自注意力python类
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

x_2 = inputs[1]
# 输入d_in的嵌入维度等于3， 输出d_out的嵌入维度等于2
d_in = inputs.shape[1] # 3
d_out = 2

# 使用自注意力python类生成6个上下文向量
print("\n===使用自注意力python类(SelfAttention_v1)生成6个上下文向量")
torch.manual_seed(123)
self_attention_v1 = SelfAttention_v1(d_in, d_out)
print(self_attention_v1(inputs))

# tensor([[0.2996, 0.8053],
#         [0.3061, 0.8210],
#         [0.3058, 0.8203],
#         [0.2948, 0.7939],
#         [0.2927, 0.7891],
#         [0.2990, 0.8040]], grad_fn=<MmBackward0>)
#
```

小结：自注意力机制包含了可训练的权重矩阵 $W_q, W_k, W_v$。这些矩阵将输入数据转换为查询向 量、键向量和值向量，这些组件在注意力机制中至关重要。

<br>

### 【3.4.3】对简化的自注意力类进行优化

可以通过使用 PyTorch 的 nn.Linear 层来进一步优化 SelfAttention_v1 的实现，当偏置 单元被禁用时，nn.Linear 层可以有效地执行矩阵乘法。

相比手动实现 nn.Parameter(torch. rand(...))，<font color=red>使用 nn.Linear 的一个重要优势</font>是它提供了优化的权重初始化方案，从而有助 于模型训练的稳定性和有效性。

#### 【PyTorch的nn.Linear层来优化 SelfAttention_v1 的实现】

【test0304_p65_linear_self_attention_v2.py】

```python
import torch
import torch.nn as nn
# 标题： 使用Pytorch线性层的自注意力类

# 使用 PyTorch 的 nn.Linear 层来进一步优化 SelfAttention_v1 的实现
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    # 前向传播
    # inputs: 表示所有词元向量 inputs.shape=(6,3)
    def forward(self, inputs):
        keys = self.W_key(inputs)       # 使用 W_k权重矩阵 对所有词元进行线性变换得到 键矩阵 => (6,2)
        queries = self.W_query(inputs)  # 使用 W_q权重矩阵 对所有词元进行线性变换得到 查询矩阵 => (6,2)
        values = self.W_value(inputs)   # 使用 W_v权重矩阵 对所有词元进行线性变换得到 值矩阵 => (6,2)
        # 通过键矩阵对查询矩阵(所有词元的查询向量) 执行线性变量 得到 所有词元对每个词元的注意力分数 => (6,6)
        attention_scores = queries @ keys.T
        # 对注意力分数归一化得到所有词元的 注意力权重 => (6,6)
        attention_scores_weights = torch.softmax(attention_scores / keys.shape[-1] ** 0.5, dim=-1)
        # 使用值矩阵对 注意力权重执行线性变换， 得到上下文向量 => (6,2)
        context_vector = attention_scores_weights @ values
        print("\n========== 我是分割线 start ==========")
        print("inputs = ", inputs)
        print("keys.shape = ", keys.shape, "; questions.shape = ", queries.shape, "; values.shape = ", values.shape)
        print("attention_scores.shape = ", attention_scores.shape)
        print("attention_scores_weights.shape = ", attention_scores_weights.shape, "; context_vector = ",
              context_vector.shape)
        print("\n========== 我是分割线 end ==========\n")
        return context_vector

# ========== 我是分割线 start ==========
# inputs =  tensor([[0.4300, 0.1500, 0.8900],
#         [0.5500, 0.8700, 0.6600],
#         [0.5700, 0.8500, 0.6400],
#         [0.2200, 0.5800, 0.3300],
#         [0.7700, 0.2500, 0.1000],
#         [0.0500, 0.8000, 0.5500]])
# keys.shape =  torch.Size([6, 2]) ; questions.shape =  torch.Size([6, 2]) ; values.shape =  torch.Size([6, 2])
# attention_scores.shape =  torch.Size([6, 6])
# attention_scores_weights.shape =  torch.Size([6, 6]) ; context_vector =  torch.Size([6, 2])
#
# ========== 我是分割线 end ==========
```

【测试用例-优化后的自注意力类】

【test0304_p65_linear_self_attention_v2_main.py】

```python
import torch
from src.chapter03.test0304_p65_linear_self_attention_v2 import SelfAttention_v2

## 标题： 实现一个简化的自注意力python类
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

# 输入d_in的嵌入维度等于3， 输出d_out的嵌入维度等于2
d_in = inputs.shape[1] # 3
d_out = 2

# 使用自注意力python类生成6个上下文向量
print("\n===使用Pytorch线性层的自注意力python类(SelfAttention_v2)生成6个上下文向量")
torch.manual_seed(789)
self_attention_v2 = SelfAttention_v2(d_in, d_out)
print("self_attention_v2(inputs) = ", self_attention_v2(inputs))
# self_attention_v2(inputs) =  tensor([[-0.0739,  0.0713],
#         [-0.0748,  0.0703],
#         [-0.0749,  0.0702],
#         [-0.0760,  0.0685],
#         [-0.0763,  0.0679],
#         [-0.0754,  0.0693]], grad_fn=<MmBackward0>)
```

【注意】

- 请注意，SelfAttention_v1 和 SelfAttention_v2 因为使用了不同的初始权重矩阵而给出 了不同的输出，<font color=red>这是由 nn.Linear 使用了一个更复杂的权值初始化方案所导致的</font>。

接下来，我们将改进自注意力机制，<font color=red>重点是在机制中引入因果机制和多头机制</font>。

- 因果机制：因果机制的 作用是调整注意力机制，防止模型访问序列中未来的信息，这在语言建模等任务中尤为重要，因 为每个词的预测只能依赖之前出现的词。
- 多头机制：涉及将注意力机制分成多个“头”。每个头会学习数据的不同特征，使模型能够在 不同的位置同时关注来自不同表示子空间的信息。这能够提升模型在复杂任务中的性能。

<br>

---

## 【3.5】利用因果注意力隐藏未来词汇

<font color=red>因果注意力（也称为掩码注意力）是一种特殊的自注意力形式</font>。它限制模型在处理任何给定词元时，只能基于序列中的先前和当前输入来计算注意力分数，而标准的自注意力机 制可以一次性访问整个输入序列。

<font color=red>因果注意力定义</font>：序列中第 *i* 个位置只能关注第 1 到第 *i* 个位置（包括自己），不能看到之后位置的注意力。

### 【3.5.0】创建因果注意力机制的方法概述

修改标准自注意力机制来创建因果注意力机制，这是在后续章节中开发 大语言模型的<font color=red>关键步骤</font>。

- 对于每个处理的词元，需要掩码当前 词元之后的后续词元，如图 3-19 所示。我们会<font color=red>掩码对角线以上的注意力权重</font>，并归一化未掩码 的注意力权重，使得每一行的权重之和为 1。

![image-20261210063917170](/Users/rong/build_a_llm_from_scratch/study-note/pic/0319.png)

### 【3.5.1】因果注意力的掩码实现

![image-20261210064232317](../study-note/pic/0320.png)

【步骤1】生产注意力权重 

```python
# 步骤1：生成注意力权重
print("\n===步骤1：生成注意力权重")
# inputs.shape = (6,3); queries.shape=(6,2); keys.shape=(6,2)
queries = self_attention_v2.W_query(inputs)
keys = self_attention_v2.W_key(inputs)
print("========= inputs.shape = ", inputs.shape, "; queries.shape = ", queries.shape, "; keys.shape = ", keys.shape)
# 基于 查询矩阵，键矩阵生成所有词元的注意力分数
# attention_scores.shape = (6,6)
attention_scores = queries @ keys.T
attention_scores_weights = torch.softmax(attention_scores / keys.shape[-1] * 0.5, dim=-1)
print("\n attention_scores_weights = ", attention_scores_weights)
# attention_scores_weights =  tensor([[0.1754, 0.1661, 0.1663, 0.1626, 0.1687, 0.1610],
#         [0.1793, 0.1666, 0.1667, 0.1606, 0.1668, 0.1599],
#         [0.1791, 0.1666, 0.1667, 0.1607, 0.1668, 0.1600],
#         [0.1736, 0.1667, 0.1668, 0.1633, 0.1665, 0.1630],
#         [0.1723, 0.1668, 0.1668, 0.1639, 0.1664, 0.1638],
#         [0.1758, 0.1667, 0.1667, 0.1623, 0.1667, 0.1618]],
#        grad_fn=<SoftmaxBackward0>)
print("attention scores.shape = ", attention_scores.shape)
```

【步骤2】创建对角阵：使用 PyTorch 的 tril 函数来实现第(2)步，该函数可以创建一个对角线以上元素为 0 的掩码。

```python
# 步骤2： 创建掩码矩阵
print("\n===步骤2： 创建掩码矩阵（对角线以上为0的掩码）")
context_length = attention_scores.shape[0] # 6 
mask_simple = torch.tril(torch.ones(context_length, context_length))
print("\n===掩码矩阵：mask_simple = ", mask_simple)
# 掩码矩阵：mask_simple =  tensor([[1., 0., 0., 0., 0., 0.],
#         [1., 1., 0., 0., 0., 0.],
#         [1., 1., 1., 0., 0., 0.],
#         [1., 1., 1., 1., 0., 0.],
#         [1., 1., 1., 1., 1., 0.],
#         [1., 1., 1., 1., 1., 1.]])
```

【步骤3】使用掩码矩阵与注意力权重矩阵相乘，使对角线上方的值变为0

```python
# 步骤3：使用掩码矩阵与注意力权重矩阵相乘，使对角线上方的值变为0
print("\n\n===步骤3：使用掩码矩阵与注意力权重矩阵相乘，使对角线上方的值变为0")
mask_simple = attention_scores_weights * mask_simple
print("\n===mask_simple = ", mask_simple)
# ===mask_simple =  tensor([[0.1754, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.1793, 0.1666, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.1791, 0.1666, 0.1667, 0.0000, 0.0000, 0.0000],
#         [0.1736, 0.1667, 0.1668, 0.1633, 0.0000, 0.0000],
#         [0.1723, 0.1668, 0.1668, 0.1639, 0.1664, 0.0000],
#         [0.1758, 0.1667, 0.1667, 0.1623, 0.1667, 0.1618]],
#        grad_fn=<MulBackward0>)
```

【步骤4】重新归一化注意力权重， 使每一行的总和再次为1

```python
print("\n\n===步骤4： 重新归一化注意力权重， 使每一行的总和再次为1.")
row_nums = mask_simple.sum(dim=-1, keepdim=True)
mask_simple_norm = mask_simple / row_nums
print("\n=== 掩码后的归一化注意力权重矩阵 mask_simple_norm = ", mask_simple_norm)
# 归一化后的注意力权重矩阵 mask_simple_norm =  tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5183, 0.4817, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.3495, 0.3251, 0.3254, 0.0000, 0.0000, 0.0000],
#         [0.2590, 0.2487, 0.2488, 0.2435, 0.0000, 0.0000],
#         [0.2061, 0.1994, 0.1995, 0.1960, 0.1990, 0.0000],
#         [0.1758, 0.1667, 0.1667, 0.1623, 0.1667, 0.1618]],
#        grad_fn=<DivBackward0>)
```

【补充说明】信息泄露

- softmax 函数在数学上的优雅之处在于，尽管最初所有位置都在分母中，但掩码和重新归 一化之后，被掩码的位置的效果被消除——它们不会以任何实际的方式影响 softmax 分数。
- 简而言之，掩码和重新归一化之后，注意力权重的分布就像最初仅在未掩码的位置计算 一样。这保证了不会有来自未来或其他被掩码的词元的信息泄露。

<font color=red>让我们利用 softmax 函数的数学特性</font>，以更少的步骤更高效地计算掩码后的注意力权重，如图 3-21 所示。

![image-20261210071712061](../study-note/pic/0321.png)

【<font color=red>注意】比对图3-21与3-20，图3-21把掩码注意力权重从4步缩短为3步</font>，即 注意力分数 -> 掩码(基于负无穷大) -> 归一化(softmax) -> 掩码注意力权重（结果）。 

【步骤5】基于注意力分数矩阵创建掩码矩阵(对角线右上方的元素设置为负无穷大)

softmax 函数会将其输入转换为一个概率分布。当输入中出现负无穷大值（–∞）时，softmax 函数会将这些值视为零概率。（从数学角度来看，这是因为 $e^{–∞}$无限接近于 0。）

```python
## 步骤5： 基于注意力分数矩阵创建掩码矩阵(对角线右上方的元素设置为负无穷大)
## 通过创建一个对角线以上是1的掩码，并将这些1替换为负无穷大（-inf），来实现更高效的掩码方法
print("\n\n=== 步骤5： 通过创建一个对角线以上是1的掩码，并将这些1替换为负无穷大（-inf），来实现更高效的掩码方法")
mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
print("\nmask = ", mask)
# mask =  tensor([[0., 1., 1., 1., 1., 1.],
#         [0., 0., 1., 1., 1., 1.],
#         [0., 0., 0., 1., 1., 1.],
#         [0., 0., 0., 0., 1., 1.],
#         [0., 0., 0., 0., 0., 1.],
#         [0., 0., 0., 0., 0., 0.]])

# 把 attention_scores 中 mask 为 True（非 0）的位置替换成负无穷。
print("替换前的 attention_scores = ", attention_scores)
# 替换前的 attention_scores =  tensor([[ 0.2899,  0.0716,  0.0760, -0.0138,  0.1344, -0.0511],
#         [ 0.4656,  0.1723,  0.1751,  0.0259,  0.1771,  0.0085],
#         [ 0.4594,  0.1703,  0.1731,  0.0259,  0.1745,  0.0090],
#         [ 0.2642,  0.1024,  0.1036,  0.0186,  0.0973,  0.0122],
#         [ 0.2183,  0.0874,  0.0882,  0.0177,  0.0786,  0.0144],
#         [ 0.3408,  0.1270,  0.1290,  0.0198,  0.1290,  0.0078]],
#        grad_fn=<MmBackward0>)

masked = attention_scores.masked_fill(mask.bool(), -torch.inf)
print("\n 掩码矩阵 masked = ", masked)
# masked =  tensor([[0.2899,   -inf,   -inf,   -inf,   -inf,   -inf],
#         [0.4656, 0.1723,   -inf,   -inf,   -inf,   -inf],
#         [0.4594, 0.1703, 0.1731,   -inf,   -inf,   -inf],
#         [0.2642, 0.1024, 0.1036, 0.0186,   -inf,   -inf],
#         [0.2183, 0.0874, 0.0882, 0.0177, 0.0786,   -inf],
#         [0.3408, 0.1270, 0.1290, 0.0198, 0.1290, 0.0078]],
#        grad_fn=<MaskedFillBackward0>)
```

【步骤6】使用softmax函数对掩码矩阵归一化

```python
## 步骤6： 使用softmax函数对掩码矩阵归一化
print("\n\n=== 步骤6： 使用softmax函数对掩码矩阵归一化")
attention_scores_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=-1)
print("=== attention_scores_weights = ", attention_scores_weights)
# === attention_scores_weights =  tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5517, 0.4483, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.3800, 0.3097, 0.3103, 0.0000, 0.0000, 0.0000],
#         [0.2758, 0.2460, 0.2462, 0.2319, 0.0000, 0.0000],
#         [0.2175, 0.1983, 0.1984, 0.1888, 0.1971, 0.0000],
#         [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]],
#        grad_fn=<SoftmaxBackward0>)
```

步骤1-步骤6，参见 【test0305_p67_causal_attention_create_mask_matrix.py】

<br>

### 【3.5.2】利用 dropout 掩码额外的注意力权重

<font color=red>dropout定义</font>：一种防止过拟合的正则化方法； **训练时随机把一部分神经元的输出置为 0**，每次前向传播丢掉的位置都不一样。

- dropout 是深度学习中的一种技术，通过在训练过程中随机忽略一些隐藏层单元（神经元的输出）来有效地“丢 弃”它们。这种方法有助于减少模型对特定隐藏层单元的依赖，从而避免过拟合。需要强调的是， dropout 仅在训练期间使用，训练结束后会被取消。

在 Transformer 架构中，一些包括 GPT 在内的模型<font color=red>通常会在两个特定时间点使用注意力机制 中的 dropout</font>：

- 一是计算注意力权重之后；（也就是注意力分数归一化后）；
- 二是将这些权重应用于值向量之后；（也就是计算上下文向量之后）； 

如图 3-22 所示， <font color=red>我们将在计算注意力权重之后应用 dropout 掩码</font>，因为这是实践中更常见的做法。

![image-20261210071523000](../study-note/pic/0322.png)

<font color=red>图3-22说明： 可以理解为dropout掩码矩阵对注意力掩码矩阵进行线性变换，变换到 dropout掩码矩阵定义的线性空间</font>；

```python
# 步骤7： 基于pytorch的dropout实现应用于一个由1组成的6*6张量
print("\n\n=== 步骤7： 基于pytorch的dropout实现应用于一个由1组成的6*6张量")
torch.manual_seed(123)
# 选择使用50%的dropout率
dropout = torch.nn.Dropout(0.5)
# 创建一个全1的矩阵
example = torch.ones(6, 6)
print("\n dropout(example) = ", dropout(example))
# dropout(example) =  tensor([[2., 2., 0., 2., 2., 0.],
#         [0., 0., 0., 2., 0., 2.],
#         [2., 2., 2., 2., 0., 2.],
#         [0., 2., 2., 0., 0., 2.],
#         [0., 2., 0., 2., 0., 2.],
#         [0., 2., 2., 2., 2., 0.]])
```

#### 【3.5.2.1】对注意力权重矩阵进行 dropout 操作

```python
# 步骤7： 基于pytorch的dropout实现应用于一个由1组成的6*6张量
print("\n\n=== 步骤7： 基于pytorch的dropout实现应用于一个由1组成的6*6张量")
torch.manual_seed(123)
# 选择使用50%的dropout率
dropout = torch.nn.Dropout(0.5)
# 创建一个全1的矩阵
example = torch.ones(6, 6)
print("\n dropout(example) = ", dropout(example))
# dropout(example) = tensor([[2., 2., 0., 2., 2., 0.],
#                            [0., 0., 0., 2., 0., 2.],
#                            [2., 2., 2., 2., 0., 2.],
#                            [0., 2., 2., 0., 0., 2.],
#                            [0., 2., 0., 2., 0., 2.],
#                            [0., 2., 2., 2., 2., 0.]])

# 步骤8： 对注意力权重矩阵进行dropout操作
print("\n\n=== 步骤8： 对注意力权重矩阵进行dropout操作")
attention_scores_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=-1)
torch.manual_seed(123)
print("\n========== dropout之前： attention_scores_weights = ", attention_scores_weights)
# ========== dropout之后： attention_scores_weights =  tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.5517, 0.4483, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.3800, 0.3097, 0.3103, 0.0000, 0.0000, 0.0000],
#         [0.2758, 0.2460, 0.2462, 0.2319, 0.0000, 0.0000],
#         [0.2175, 0.1983, 0.1984, 0.1888, 0.1971, 0.0000],
#         [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]],
#        grad_fn=<SoftmaxBackward0>)

print("\n========== dropout之后： dropout(attention_scores_weights) = ", dropout(attention_scores_weights))
# ========== dropout之后： dropout(attention_scores_weights) = tensor([[2.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
#         [0.7599, 0.6194, 0.6206, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.4921, 0.4925, 0.0000, 0.0000, 0.0000],
#         [0.0000, 0.3966, 0.0000, 0.3775, 0.0000, 0.0000],
#         [0.0000, 0.3327, 0.3331, 0.3084, 0.3331, 0.0000]],
#        grad_fn=<MulBackward0>)
```

步骤7~步骤8，参见 【test0305_p71_causal_attention_mask_matrix_drouout.py】

---

<br>

### 【3.5.3】实现一个简化的因果注意力类（封装因果注意力+dropout）

把因果注意力和 dropout 封装到python类中。<font color=red>这个类将成为开发多头注意力的基础，而多头注意力是我们最终实现的注意力类</font>。

【test0305_p72_simple_causal_attention_module.py】

```python
import torch
import torch.nn as nn

## 标题： 实现一个简化的因果注意力类 (Causal Attention)
# 使用因果注意力与dropout修改自注意力类，修改后的类将成为开发多头注意力的基础
# 而多头注意力是我们最终实现的注意力类

class CausalAttention(torch.nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        # 定义3个权重矩阵, W_q, W_k, W_v
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        # 与之前的注意力类相比，多了一个dropout层
        self.dropout = nn.Dropout(dropout)

        # 这段代码在创建因果注意力掩码（causal mask），作用是让模型在处理某个词时看不到它后面的词。它常见于 GPT 这类自回归模型的注意力层。
        # triu 是 "triangle upper"，只保留上三角，其余置 0。diagonal=1 表示从主对角线往上一格开始保留，所以主对角线本身也是 0：
        # [[0, 1, 1, 1],
        #  [0, 0, 1, 1],
        #  [0, 0, 0, 1],
        #  [0, 0, 0, 0]]
        # self.register_buffer('mask', ...)：把矩阵注册为模块的 buffer，之后用 self.mask 访问。
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length),
            diagonal=1)
        )

    # 前向传播
    def forward(self, batch):
        # batch批量输入是三维张量，其中包含 b 个输入文本，每个文本有 num_tokens 个词元，每个词元是一个【d_in】维的嵌入向量。
        b, num_tokens, d_in = batch.shape
        print("batch.shape = ", batch.shape)

        # 计算批量输入中每个批量的所有词元的向量，包括键,查询，值向量
        keys = self.W_key(batch)
        queries = self.W_query(batch)
        values = self.W_value(batch)
        print("keys.shape = ", keys.shape, ", queries.shape = ", queries.shape, ", values.shape = ", values.shape)
        # keys.shape =  torch.Size([2, 6, 2]) , queries.shape =  torch.Size([2, 6, 2]) , values.shape =  torch.Size([2, 6, 2])

        # 将维度1与维度2转置， 将批维度（维度0）保持在第一个位置（0）
        attention_scores = queries @ keys.transpose(1, 2)
        print("keys.transpose(1, 2).shape = ", keys.transpose(1, 2).shape, ", attention_scores.shape = ", attention_scores.shape)
        # keys.transpose(1, 2).shape =  torch.Size([2, 2, 6]) , attention_scores.shape =  torch.Size([2, 6, 6])

        # 在pytorch中， 所有以下划线结尾的操作都会直接作用于原数据， 从而减少不必要的内存复制
        # 把注意力分数中"未来位置"的值改成负无穷，让当前词无法关注它后面的词。
        # self.mask 来自 self.register_buffer('mask',*) 定义
        # self.mask.bool()：把之前的 0/1 矩阵转成布尔值
        # [:num_tokens, :num_tokens]：只截取左上角和当前输入一样大的部分。比如 context_length 是 1024，但这次只输入了 3 个词，就只取 3×3。
        # masked_fill_(条件, 值)：在条件为 True 的位置填入指定值。末尾的下划线 _ 表示原地操作，直接修改 attention_scores，不用写 attention_scores = ...。
        attention_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )

        # 计算注意力权重
        attention_scores_weights = torch.softmax(
            attention_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        # 对注意力权重执行dropout， 随机忽略隐藏层单元，避免过拟合
        attention_scores_weights = self.dropout(attention_scores_weights)
        context_vector = attention_scores_weights @ values
        return context_vector
```

【测试用例-测试因果注意力类-test0305_p72_simple_causal_attention_module_main.py】

```python
import torch
from src.chapter03.test0305_p72_simple_causal_attention_module import CausalAttention
## 标题： 实现一个简化的自注意力python类
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89], # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55] # x_6
    ]
)

# 输入d_in的嵌入维度等于3， 输出d_out的嵌入维度等于2
d_in = inputs.shape[1] # 3
d_out = 2

# 步骤1：模拟批量输入 （通过复制输入文本示例来模拟批量输入，包含2个输入文本，即2个批次，每个批次有6个词元，每个词元有3维）
print("\n\n=== 步骤1：模拟批量输入")
batch_inputs = torch.stack((inputs, inputs), dim=0)
print("\nbatch.shape = ", batch_inputs.shape)
print("batch = ", batch_inputs) # torch.Size([2, 6, 3])
# batch =  tensor([[[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8500, 0.6400],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]],
#
#         [[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8500, 0.6400],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]]])

# 第2步：使用因果注意力类CausalAttention生成6个上下文向量
print("\n===第2步：使用因果注意力类CausalAttention生成6个上下文向量")
torch.manual_seed(123)
context_length = batch_inputs.shape[1]
print("context_length = ", context_length) # 6
causal_attention = CausalAttention(d_in, d_out, context_length, 0.0)
context_vectors = causal_attention(batch_inputs)
print("\n===context_vectors = ", context_vectors)
# ===context_vectors =  tensor([[[-0.5337, -0.1051],
#          [-0.5323, -0.1080],
#          [-0.5323, -0.1079],
#          [-0.5297, -0.1076],
#          [-0.5311, -0.1066],
#          [-0.5299, -0.1081]],
#
#         [[-0.5337, -0.1051],
#          [-0.5323, -0.1080],
#          [-0.5323, -0.1079],
#          [-0.5297, -0.1076],
#          [-0.5311, -0.1066],
#          [-0.5299, -0.1081]]], grad_fn=<UnsafeViewBackward0>)
```

【attention_scores.masked_fill_()方法的作用：掩码，产生因果注意力分数矩阵】

```python
#========= masked_fill_之前， attention_scores =  tensor([[[0.3111, 0.3479, 0.3471, 0.1714, 0.2350, 0.1928],
#         [0.1655, 0.2602, 0.2576, 0.1445, 0.1384, 0.1790],
#         [0.1667, 0.2602, 0.2577, 0.1443, 0.1391, 0.1784],
#         [0.0510, 0.1080, 0.1064, 0.0643, 0.0476, 0.0835],
#         [0.1415, 0.1875, 0.1863, 0.0987, 0.1121, 0.1174],
#         [0.0476, 0.1192, 0.1171, 0.0731, 0.0477, 0.0966]],
#
#        [[0.3111, 0.3479, 0.3471, 0.1714, 0.2350, 0.1928],
#         [0.1655, 0.2602, 0.2576, 0.1445, 0.1384, 0.1790],
#         [0.1667, 0.2602, 0.2577, 0.1443, 0.1391, 0.1784],
#         [0.0510, 0.1080, 0.1064, 0.0643, 0.0476, 0.0835],
#         [0.1415, 0.1875, 0.1863, 0.0987, 0.1121, 0.1174],
#         [0.0476, 0.1192, 0.1171, 0.0731, 0.0477, 0.0966]]],
#       grad_fn=<UnsafeViewBackward0>)
#========== masked_fill_之后， attention_scores =  tensor([[[0.3111,   -inf,   -inf,   -inf,   -inf,   -inf],
#         [0.1655, 0.2602,   -inf,   -inf,   -inf,   -inf],
#         [0.1667, 0.2602, 0.2577,   -inf,   -inf,   -inf],
#         [0.0510, 0.1080, 0.1064, 0.0643,   -inf,   -inf],
#         [0.1415, 0.1875, 0.1863, 0.0987, 0.1121,   -inf],
#         [0.0476, 0.1192, 0.1171, 0.0731, 0.0477, 0.0966]],
#
#        [[0.3111,   -inf,   -inf,   -inf,   -inf,   -inf],
#         [0.1655, 0.2602,   -inf,   -inf,   -inf,   -inf],
#         [0.1667, 0.2602, 0.2577,   -inf,   -inf,   -inf],
#         [0.0510, 0.1080, 0.1064, 0.0643,   -inf,   -inf],
#         [0.1415, 0.1875, 0.1863, 0.0987, 0.1121,   -inf],
#         [0.0476, 0.1192, 0.1171, 0.0731, 0.0477, 0.0966]]],
#       grad_fn=<MaskedFillBackward0>)
```

<br>

### 【3.5.4】小结：当前进展

![image-20261211071249967](../study-note/pic/0323.png)

#### 因果注意力计算步骤小结（非常重要）：

- <font color=red>步骤1-输入：</font> 把 批次  batch 送入因果注意力； batch.shape = (2, 6, 3)
- <font color=red>步骤2-计算查询,键,值张量：</font> 批次 batch（3维张量） 分别与 查询权重矩阵(shape=3,2)，键权重矩阵(shape=3,2)，值权重矩阵(shape=3,2)相乘，分别得到 查询张量（shape=2,6,2），键张量（shape=2,6,2），值张量（shape=2,6,2）；
- <font color=red>步骤3：计算注意力分数</font> 查询张量与键张量（维度1与维度2转置, shape=2,2,6）相乘， 得到注意力分数张量(shape=2,6,6)；
- <font color=red>步骤4：计算因果注意力分数</font>对注意力分数张量执行掩码，得到因果注意力分数张量(shape=2,6,6)
- <font color=red>步骤5-归一化： </font> 使用softmax计算注意力分数张量的注意力权重张量(shape=2,6,6)
- <font color=red>步骤6-dropout：</font> 使用dropout随机隐藏或丢弃部分神经元，即丢弃注意力权重张量的部分元素，得到的shape=2,6,6；
- <font color=red>步骤7-计算上下文向量：</font>  注意力权重张量与值张量相乘， 得到上下文向量矩阵（所有词元的上下文向量矩阵，shape=2,6,2）；

<br>

---

## 【3.6】将单头注意力扩展到多头注意力

### 【概述】

在本节中，我们将把先前实现的因果注意力类扩展到多个头上。这也 被称为多头注意力。 

<font color=red>“多头”定义</font>：指的是将注意力机制分成多个“头”，每个“头”独立工作。

- 在这种情况下， 单个因果注意力模块可以被看作单头注意力，因为它只有一组注意力权重按顺序处理输入。 我们将从因果注意力扩展到多头注意力。首先，我们将直观地通过堆叠多个 CausalAttention 模块来构建多头注意力模块。然后，我们将用一种更复杂但计算上更高效的方式来实现这个多头 注意力模块。

### 【3.6.1】叠加多个单头注意力层

<font color=red>在实际操作中，实现多头注意力需要构建多个自注意力机制的实例（参见图 3-18），每个实 例都有其独立的权重，然后将这些输出进行合成</font>。虽然这种方法的计算量可能会非常大，但它对 诸如基于 Transformer 的大语言模型之类的模型的复杂模式识别是非常重要的。 

- 图 3-24 展示了多头注意力模块的结构，它是由图 3-18 所示的多个单头注意力模块依次叠加 在一起组成的。

![image-20261211072558750](../study-note/pic/0324.png)

#### 【3.6.1.1】多头注意力代码实现

<font color=red>多头注意力的主要思想</font>：多次（并行）运行注意力机制，每次使用学到的 不同的线性投影。

- 这些投影是通过将输入数据（比如注意力机制中的查询向量、键向量和值向 量）乘以权重矩阵得到的（投影是线性变换的结果）。

在代码中，可以通过实现一个简单的 MultiHeadAttentionWrapper 类来达到这一目标，MultiHeadAttentionWrapper 类堆叠了多个之前实现的 CausalAttention 模块实例。

【多头注意力类-test0306_p75_multi_head_attention_wrapper_module.py】

```python
import torch
import torch.nn as nn
from src.chapter03.test0305_p72_simple_causal_attention_module import CausalAttention

# 多头注意力类
class MultiHeadAttentionWrapper(nn.Module):
    # d_in： 输入中每个token的向量维度
    # d_out： 每个头的输出维度
    # context_length： 支持的最大序列长度(词元个数)，用于构造掩码
    # dropout： 随机丢弃注意力权重的比例，防止过拟合
    # num_heads： 注意力头的数量
    # qkv_bias： 计算 Q、K、V 的线性层是否带偏置
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # 创建 num_heads 个 CausalAttention 实例。它们结构相同，但权重各自独立，
        # 因此训练后可以关注不同的信息，比如有的头关注相邻词的搭配，有的头关注较远的指代关系
        # 这里用 nn.ModuleList 而不是普通列表，是为了让 PyTorch 能识别这些子模块的参数，否则优化器拿不到它们，.to(device) 也不会移动它们。
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])

    # 前向传播： 每个头处理同一个 x，然后沿最后一个维度（特征维度）拼接。
    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)

    # forward说明：
    # 形状变化
    # 假设 x 的形状是(2, 6, 3)，即 2 个样本、每个样本 6 个 token、每个 token 3 维，并设 d_out = 2、num_heads = 2：
    # x: (2, 6, 3)
    # head 1 输出: (2, 6, 2)
    # head 2 输出: (2, 6, 2)
    # 拼接后: (2, 6, 4)
    # 最后一维 = d_out × num_heads = 4
```

如果采用这个具有两个注意力头（num_heads=2）以及 CausalAttention 输出维度为 d_out=2 的 MultiHeadAttentionWrapper 类，那么我们就会得到一个四维的上下文向量 （d_out*num_heads=4），如图 3-25 所示

![image-20261211072820594](../study-note/pic/0325.png)

【测试用例-test0306_p75_multi_head_attention_wrapper_module_main.py】

```python
import torch

from src.chapter03.test0306_p75_multi_head_attention_wrapper_module import MultiHeadAttentionWrapper

## 标题： 实现一个简化的自注意力python类
# 6个词元的嵌入向量表示
inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # x_1
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55]  # x_6
    ]
)

# 步骤1：模拟批量输入
print("\n\n=== 步骤1：模拟批量输入")
batch_inputs = torch.stack((inputs, inputs), dim=0)
print("\nbatch.shape = ", batch_inputs.shape)
print("batch = ", batch_inputs)
# batch.shape =  torch.Size([2, 6, 3])
# batch =  tensor([[[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8500, 0.6400],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]],
#
#         [[0.4300, 0.1500, 0.8900],
#          [0.5500, 0.8700, 0.6600],
#          [0.5700, 0.8500, 0.6400],
#          [0.2200, 0.5800, 0.3300],
#          [0.7700, 0.2500, 0.1000],
#          [0.0500, 0.8000, 0.5500]]])

# 步骤2： 使用多头注意力包装类创建上下文向量
print("\n\n=== 步骤2： 使用多头注意力包装类创建上下文向量")
torch.manual_seed(123)
context_length = batch_inputs.shape[1]  # 词元数量=6
d_in, d_out = 3, 2

# 实例化多头注意力对象
multi_head_attention = MultiHeadAttentionWrapper(d_in, d_out, context_length, 0.0, num_heads=2)
# 使用多头注意力对象创建上下文向量
context_vectors = multi_head_attention(batch_inputs)
print("\n===context_vectors.shape = ", context_vectors.shape)
# context_vectors.shape =  torch.Size([2, 6, 4])
print("\n===context_vectors = ", context_vectors)
# ===context_vectors =  tensor([[[-0.5337, -0.1051,  0.5085,  0.3508],
#          [-0.5323, -0.1080,  0.5084,  0.3508],
#          [-0.5323, -0.1079,  0.5084,  0.3506],
#          [-0.5297, -0.1076,  0.5074,  0.3471],
#          [-0.5311, -0.1066,  0.5076,  0.3446],
#          [-0.5299, -0.1081,  0.5077,  0.3493]],
#
#         [[-0.5337, -0.1051,  0.5085,  0.3508],
#          [-0.5323, -0.1080,  0.5084,  0.3508],
#          [-0.5323, -0.1079,  0.5084,  0.3506],
#          [-0.5297, -0.1076,  0.5074,  0.3471],
#          [-0.5311, -0.1066,  0.5076,  0.3446],
#          [-0.5299, -0.1081,  0.5077,  0.3493]]], grad_fn=<CatBackward0>)
```

【结果说明】

- 结果中的 context_vecs 张量的第0维是 2，因为我们有两个输入文本（输入文本是重复的，所 以这些上下文向量完全相同）。第1维表示每个输入中的 6 个词元。第2维表示每个词元的4维 嵌入。（维度从0开始计数）
- <font color=red> forward 方法缺点： 是通过[head(x) for head in self.heads] 依次处理的，效率低</font>。（实际项目中通常只做一次大的 Q、K、V 矩阵乘法，再用 `view` 和 `transpose` 切分成多个头并行计算，最后一般还会接一个线性层 `out_proj` 来融合各头的信息。）
  - <font color=red>我们可以通过并行处理所有的注意力头来改进这个实现</font>。一种方法是在使用矩阵乘 法的同时计算所有注意力头的输出。

#### 【拼接结果演示：2个(2,6,2)上下文张量合并为1个 (2,6,4)上下文张量 】

![图diy-121401](../study-note/pic/diy-121401.jpg) ![图diy-121402](../study-note/pic/diy-121402.jpg)



---

### 【3.6.2】通过权重划分实现多头注意力 

与其维护两个单独的类 MultiHeadAttentionWrapper 和 CausalAttention，<font color=red>不如将这 两个概念合并成一个 MultiHeadAttention 类</font>。

在 MultiHeadAttentionWrapper 中，多头机制通过创建 CausalAttention 对象的列表 （self.heads）来实现，每个对象代表一个独立的注意力头。

- CausalAttention 类单独执行注意力机制，每个头的结果会被拼接。<font color=red>相比之下，下面的 MultiHeadAttention 类会将多头功能 整合到一个类内</font>。它通过重新调整投影后的查询张量、键张量和值张量的形状，将输入分为多个 头，然后在计算注意力后合并这些头的结果。

#### 【高效的多头注意力类-test0306_p78_multi_head_attention_module】

```python
import torch
import torch.nn as nn

# 把 MultiHeadAttentionWrapper 和 CausalAttention 合并为 多头注意力类
# 高效的多头注意力类
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        # before assert: d_out =  2  num_heads =  2
        print("before assert: d_out = ", d_out, " num_heads = ", num_heads)
        super().__init__()
        assert ((d_out % num_heads == 0), "d_out must be divisible by num_heads")

        self.d_out = d_out
        self.num_heads = num_heads

        # 减少投影维度以匹配所需的输出维度， 计算注意力头的维度
        # //：Python 的整数除法/向下取整除法
        self.head_dim = d_out // num_heads
        print("self.d_out = ", self.d_out, " self.num_heads = ", self.num_heads, " self.head_dim = ", self.head_dim)
        # self.d_out =  2  self.num_heads =  2  self.head_dim =  1

        # 初始化查询，键，值权重线性变换层, shape=(d_in,d_out)=(3,2)
        # 定义一个线性变换层，通常用于注意力机制中把输入特征投影成 Query（查询向量）， Key(键向量)， Value(值向量)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # 使用一个线性层来组合头的输出
        self.out_proj = nn.Linear(d_out, d_out)
        # 参数dropout，指丢弃比例，如0.5，丢弃50%
        self.dropout = nn.Dropout(dropout)

        # 它在模块中注册一个名为 mask 的缓冲区，内容是一个上三角矩阵，用来做因果掩码（causal mask），防止注意力“看到未来的 token”。
        # torch.triu:  表示保留主对角线右上方（不含主对角线）的元素(1)，其余置 0;
        # [[0, 1, 1, 1],
        #  [0, 0, 1, 1],
        #  [0, 0, 0, 1],
        #  [0, 0, 0, 0]]
        self.register_buffer("mask",
                             torch.triu(torch.ones(context_length, context_length), diagonal=1)
                             )
    # 前向传播
    def forward(self, batch_input):
        # 张量形状： (size_batch, num_tokens, d_in)=(2,6,3)
        # size_batch:批次个数(一次处理的样本个数), num_tokens:每个样本的token数, d_in:每个token的嵌入维度
        # batch_inputs.shape =  torch.Size([2, 6, 3])
        size_batch, num_tokens, d_in = batch_input.shape
        print("batch_input.shape = ", batch_input.shape)

        # 通过线性变换层(W_key,W_query,W_value) 计算键，查询，值向量矩阵
        keys = self.W_key(batch_input)
        queries = self.W_query(batch_input)
        values = self.W_value(batch_input)
        print("view操作前： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)
        # view操作前： keys.shape =  torch.Size([2, 6, 2])  queries.shape =  torch.Size([2, 6, 2])  values.shape =  torch.Size([2, 6, 2])

        # 通过添加一个 num_heads 维度来隐式分割矩阵
        # 然后展开最后一个维度(d_out 展开为2个维度 num_heads, head_dim)：
        #       (size_batch, num_tokens, d_out) -> (size_batch, num_tokens, num_heads, head_dim)
        #       (2, 6, 2) -> (2, 6, 2, 1)
        # view 是 PyTorch 中不改变数据、只改变形状的操作(类似 NumPy 的 reshape)。它把 keys 从原来的形状重新解释为一个 4 维张量:
            # size_batch	: batch大小(一次处理的样本个数)=2
            # num_tokens: 序列长度(每个样本的token数)=6
            # self.num_heads: 注意力头数量=2
            # self.head_dim: 每个头的向量维度=1
        keys = keys.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(size_batch, num_tokens, self.num_heads, self.head_dim)
        print("view操作后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ", values.shape)
        # view操作后： keys.shape = torch.Size([2, 6, 2, 1])
        # queries.shape = torch.Size([2, 6, 2, 1])
        # values.shape = torch.Size([2, 6, 2, 1])

        # 转置： 从形状 (size_batch, num_tokens, num_heads, head_dim) -> (size_batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        print("transpose(1, 2)转置后： keys.shape = ", keys.shape, " queries.shape = ", queries.shape, " values.shape = ",
              values.shape)
        # transpose(1, 2)
        # 转置后： keys.shape = torch.Size([2, 2, 6, 1])
        # 转置后：queries.shape = torch.Size([2, 2, 6, 1])
        # 转置后： values.shape = torch.Size([2, 2, 6, 1])

        # 使用张量乘法, 计算每个头的点积(注意力分数)
        attention_score = queries @ keys.transpose(2, 3) # (2,2,6,1) @ (2,2,1,6) => (2,2,6,6)
        print("attention_score.shape = ", attention_score.shape) # torch.Size([2, 2, 6, 6])

        # 被截断为词元数量的掩码
        #  把之前的 0/1 矩阵转成布尔值，1 变 True（要遮住），0 变 False（保留）。
        # [:num_tokens,:num_tokens]：只截取左上角和当前输入一样大的部分。
        #   比如 context_length 是1024，但这次只输入了3个词，就只取3×3。
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        print("mask_bool = ", mask_bool)
        # mask_bool = tensor([[False, True, True, True, True, True],
        #                     [False, False, True, True, True, True],
        #                     [False, False, False, True, True, True],
        #                     [False, False, False, False, True, True],
        #                     [False, False, False, False, False, True],
        #                     [False, False, False, False, False, False]])

        # 使用掩码来填充注意力分数
        attention_score.masked_fill_(mask_bool, -torch.inf)
        print("掩码后的attention_score = ", attention_score) # attention_score.shape=(2,2,6,6)
        # 掩码后的attention_score = tensor([[[[0.2029, -inf, -inf, -inf, -inf, -inf],
        #                                     [0.1734, 0.2631, -inf, -inf, -inf, -inf],
        #                                     [0.1730, 0.2625, 0.2601, -inf, -inf, -inf],
        #                                     [0.0777, 0.1179, 0.1168, 0.0648, -inf, -inf],
        #                                     [0.1178, 0.1787, 0.1770, 0.0983, 0.0973, -inf],
        #                                     [0.0885, 0.1343, 0.1330, 0.0738, 0.0731, 0.0908]],
        #
        #                                    [[0.1081, -inf, -inf, -inf, -inf, -inf],
        #                                     [-0.0079, -0.0029, -inf, -inf, -inf, -inf],
        #                                     [-0.0063, -0.0023, -0.0025, -inf, -inf, -inf],
        #                                     [-0.0267, -0.0099, -0.0104, -0.0005, -inf, -inf],
        #                                     [0.0237, 0.0088, 0.0092, 0.0004, 0.0148, -inf],
        #                                     [-0.0409, -0.0151, -0.0159, -0.0008, -0.0254, 0.0058]]],
        #
        #                                   [[[0.2029, -inf, -inf, -inf, -inf, -inf],
        #                                     [0.1734, 0.2631, -inf, -inf, -inf, -inf],
        #                                     [0.1730, 0.2625, 0.2601, -inf, -inf, -inf],
        #                                     [0.0777, 0.1179, 0.1168, 0.0648, -inf, -inf],
        #                                     [0.1178, 0.1787, 0.1770, 0.0983, 0.0973, -inf],
        #                                     [0.0885, 0.1343, 0.1330, 0.0738, 0.0731, 0.0908]],
        #
        #                                    [[0.1081, -inf, -inf, -inf, -inf, -inf],
        #                                     [-0.0079, -0.0029, -inf, -inf, -inf, -inf],
        #                                     [-0.0063, -0.0023, -0.0025, -inf, -inf, -inf],
        #                                     [-0.0267, -0.0099, -0.0104, -0.0005, -inf, -inf],
        #                                     [0.0237, 0.0088, 0.0092, 0.0004, 0.0148, -inf],
        #                                     [-0.0409, -0.0151, -0.0159, -0.0008, -0.0254, 0.0058]]]],
        #                                  grad_fn= < MaskedFillBackward0 >)
        # 对注意力分数做归一化并做丢失dropout处理
        attention_score_weights = torch.softmax(attention_score / keys.shape[-1] ** 0.5, dim=-1)
        print("掩码后的注意力分数权重-attention_score_weights = ", attention_score_weights)
        # 掩码后的注意力分数权重 - attention_score_weights = tensor([[[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #                                                              [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #                                                              [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #
        #                                                             [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4988, 0.5012, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3325, 0.3338, 0.3337, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2463, 0.2505, 0.2504, 0.2528, 0.0000, 0.0000],
        #                                                              [0.2025, 0.1995, 0.1996, 0.1978, 0.2007, 0.0000],
        #                                                              [0.1625, 0.1667, 0.1666, 0.1691, 0.1650, 0.1702]]],
        #
        #                                                            [[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #                                                              [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #                                                              [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #
        #                                                             [[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.4988, 0.5012, 0.0000, 0.0000, 0.0000, 0.0000],
        #                                                              [0.3325, 0.3338, 0.3337, 0.0000, 0.0000, 0.0000],
        #                                                              [0.2463, 0.2505, 0.2504, 0.2528, 0.0000, 0.0000],
        #                                                              [0.2025, 0.1995, 0.1996, 0.1978, 0.2007, 0.0000],
        #                                                              [0.1625, 0.1667, 0.1666, 0.1691, 0.1650,
        #                                                               0.1702]]]],
        #                                                           grad_fn= < SoftmaxBackward0 >)

        attention_score_weights = self.dropout(attention_score_weights)
        print("掩码后的注意力分数权重执行dropout后： attention_score_weights = ", attention_score_weights)
        # 掩码后的注意力分数权重dropout后： attention_score_weights = tensor(
        #     [[[[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        #        [0.4776, 0.5224, 0.0000, 0.0000, 0.0000, 0.0000],
        #        [0.3140, 0.3434, 0.3426, 0.0000, 0.0000, 0.0000],
        #        [0.2458, 0.2559, 0.2556, 0.2427, 0.0000, 0.0000],
        #        [0.1967, 0.2090, 0.2087, 0.1929, 0.1927, 0.0000],
        #        [0.1649, 0.1726, 0.1724, 0.1625, 0.1624, 0.1653]],
        #        ..........共6个

        # (2,2,6,6) @ (2,2,6,1) => (2,2,6,1)
        # (2,2,6,1).transpose(1,2) => (2,6,2,1) ; 即 context_vector.shape => (2,6,2,1)
        context_vector = (attention_score_weights @ values).transpose(1, 2)
        print("contiguous().view()之前： context_vector = ", context_vector)
        # contiguous().view()
        # 之前： context_vector = tensor(
        #     [
        #         [
        #             [
        #                 [-0.4519],
        #                 [0.2216]
        #             ],
        #
        #             [[-0.5889],
        #              [0.0122]],
        #
        #             [[-0.6313],
        #              [-0.0576]],
        #
        #             [[-0.5685],
        #              [-0.0832]],
        #
        #             [[-0.5541],
        #              [-0.0964]],
        #
        #             [[-0.5311],
        #              [-0.1077]]
        #         ],
        #
        #         [
        #             [[-0.4519],
        #              [0.2216]],
        #
        #             [[-0.5889],
        #              [0.0122]],
        #
        #             [[-0.6313],
        #              [-0.0576]],
        #
        #             [[-0.5685],
        #              [-0.0832]],
        #
        #             [[-0.5541],
        #              [-0.0964]],
        #
        #             [[-0.5311],
        #              [-0.1077]]
        #         ]
        #     ], grad_fn= < TransposeBackward0 >
        # )

        # context_vector.contiguous().view(size_batch, num_tokens, self.d_out) :
        #   把 `context_vector` 变成连续内存，再重新塑形为 `[batch 大小, token 数量, 输出维度]` 这个三维张量 (2,6,2)。
        #   .contiguous(): PyTorch 的张量可能逻辑上是某个形状，但内存不是一整块连续的（比如经过转置、切片后）。
        #       `contiguous()` 会返回一份内存排布连续的张量；后面 `view` 要求张量内存连续，否则报错。
        #   .view(): 是重塑（reshape）操作，不拷贝数据（前提是连续），只是改张量的形状视图：

        # 组合头： 其中 self.d_out = self.num_heads * self.head_dim
        # contiguous().view()之前： context_vector.shape => (2,6,2,1)
        context_vector = context_vector.contiguous().view(size_batch, num_tokens, self.d_out)
        print("contiguous().view()之后： context_vector = ", context_vector)
        # contiguous().view()之后： context_vector.shape => (2,6,2)

        # contiguous().view()之后： context_vector = tensor([[[-0.4519, 0.2216],
        #                                 [-0.5889, 0.0122],
        #                                 [-0.6313, -0.0576],
        #                                 [-0.5685, -0.0832],
        #                                 [-0.5541, -0.0964],
        #                                 [-0.5311, -0.1077]],
        #
        #                                [[-0.4519, 0.2216],
        #                                 [-0.5889, 0.0122],
        #                                 [-0.6313, -0.0576],
        #                                 [-0.5685, -0.0832],
        #                                 [-0.5541, -0.0964],
        #                                 [-0.5311, -0.1077]]], grad_fn= < ViewBackward0 >)

        # 添加一个可选的线性投影
        context_vector = self.out_proj(context_vector)
        print("添加一个可选的线性投影后, context_vector = ", context_vector) # (2,6,2)
        return context_vector

    # 添加一个可选的线性投影后, context_vector = tensor([[[0.3190, 0.4858],
    #                                                     [0.2943, 0.3897],
    #                                                     [0.2856, 0.3593],
    #                                                     [0.2693, 0.3873],
    #                                                     [0.2639, 0.3928],
    #                                                     [0.2575, 0.4028]],
    #
    #                                                    [[0.3190, 0.4858],
    #                                                     [0.2943, 0.3897],
    #                                                     [0.2856, 0.3593],
    #                                                     [0.2693, 0.3873],
    #                                                     [0.2639, 0.3928],
    #                                                     [0.2575, 0.4028]]], grad_fn= < UnsafeViewBackward0 >)
```

尽管 MultiHeadAttention 类中的张量重塑（.view）和转置（.transpose）在数学上看起来 很复杂，但 MultiHeadAttention 类实现的概念仍与之前的 MultiHeadAttentionWrapper 类 相同。

![image-20261213085230897](../study-note/pic/0326.png)

 PyTorch 中，通过使用.view 方法进行张量重塑以及使用.transpose 方法进行张量转置， 我们实现了对查询张量、键张量和值张量的分割。

- 输入首先经过线性层进行变换（针对查询矩阵、 键矩阵和值矩阵），然后被重塑为多个头。 
- 关键操作是将 d_out 维度分割为 num_heads 和 head_dim，其中 head_dim = d_out / num_heads。
  - 此分割通过.view 方法来实现：维度为(b, num_tokens, d_out)的张量被重塑后的维度为(b, num_tokens, num_heads, head_dim)。 
  - 然后转置张量，使 num_heads 维度置于 num_tokens 维度之前，从而形成一个(b, num_heads, num_tokens, head_dim)的形状。这种转置对于正确对齐不同头的查询矩阵、键矩阵和值矩阵， 以及有效地执行批处理矩阵乘法至关重要。

#### 【多头注意力类计算步骤总结】

- 步骤1：初始化：
  - 查询，键，值权重线性变换层($W_{query},W_{key},W_{value}$), shape=(d_in,d_out)=(3,2)
  - 一个线性层(投影-proj_out)来组合头的输出， shape=(d_out, d_out)=(3,3)
- 步骤2：送入批量样本 batch_inputs, shape=(2,6,3);  
  - size_batch:批次个数(一次处理的样本个数); =2
  - num_tokens:每个样本的token数; =6
  - d_in:每个token的嵌入维度;  =3
- <font color=red>步骤3-计算键，查询，值向量矩阵：</font> 通过线性变换层($W_{query},W_{key},W_{value}$)计算批量样本batch_inputs的键，查询，值向量矩阵=>(keys, queries,values)；

  - keys.shape =  torch.Size([2, 6, 2])  ; queries.shape =  torch.Size([2, 6, 2])  ; values.shape =  torch.Size([2, 6, 2])
- <font color=red>步骤4-执行view()操作对键，查询，值向量矩阵展开维度（3维变4维）：</font> 通过添加一个 num_heads 维度来隐式分割矩阵, 然后展开最后一个维度(d_out 展开为2个维度 num_heads, head_dim); 

  - 即 (size_batch, num_tokens, d_out) -> (size_batch, num_tokens, num_heads, head_dim) ，  keys|queries|values.shape=(2, 6, 2) -> (2, 6, 2, 1) 

  ```python
  # 通过添加一个 num_heads 维度来隐式分割矩阵，然后展开最后一个维度(d_out 展开为2个维度 num_heads, head_dim)
  keys = keys.view(size_batch, num_tokens, self.num_heads, self.head_dim)
  values = values.view(size_batch, num_tokens, self.num_heads, self.head_dim)
  queries = queries.view(size_batch, num_tokens, self.num_heads, self.head_dim)
  ```
- <font color=red>步骤5-对4维的键，查询，值向量矩阵转置：</font> 对其第1维与第2维<font color=red>转置</font>；得到   keys|queries|values.shape=(2, 2, 6, 1)

  - <font color=red>作用</font>：实际是把 num_heads维度向上提，由第2维提升到第1维（注意：维度从0开始计数）；
  - <font color=red>转置后，使 num_heads 维度置于 num_tokens 维度之前</font>，从而形成一个(b, num_heads, num_tokens, head_dim)的形状。这种转置对于正确对齐不同头的查询矩阵、键矩阵和值矩阵， 以及有效地执行批处理矩阵乘法至关重要； 

```python
# 转置： 从形状 (size_batch, num_tokens, num_heads, head_dim) -> (size_batch, num_heads, num_tokens, head_dim)
keys = keys.transpose(1, 2)
queries = queries.transpose(1, 2)
values = values.transpose(1, 2)
```

- <font color=red>步骤6-计算注意力分数</font>：使用张量乘法, 计算每个头的点积(注意力分数)；

```python
attention_score = queries @ keys.transpose(2, 3) # (2,2,6,1) @ (2,2,1,6) => (2,2,6,6)
```

- <font color=red>步骤7-使用掩码填充注意力分数：</font> 注意力分数矩阵对角线右上方设置为 $-inf$；

- <font color=red>步骤8-归一化：</font> 对注意力分数执行softmax归一化，得到注意力权重矩阵; shape=(2,2,6,6)
- <font color=red>步骤9-dropout随机丢弃：</font> dropout随机丢弃注意力权重; shape=(2,2,6,6)
- <font color=red>步骤10-计算上下文向量并转置：</font> 注意力权重矩阵 乘以 值向量矩阵，对乘积结果的第1维与第2维进行<font color=red>转置（步骤5的转置的逆操作，即num_heads从维度1又回到维度2，即回到步骤4的张量形状或维度状态）</font>；

```python
context_vector = (attention_score_weights @ values).transpose(1, 2)
# (2,2,6,6) @ (2,2,6,1) => (2,2,6,1)
# (2,2,6,1).transpose(1,2) => (2,6,2,1) ; 即 context_vector.shape => (2,6,2,1)
```

- <font color=red>步骤11-对上下文向量矩阵执行contiguous()与view()操作合并维度：</font> context_vector维度从(2,6,2,1)，合并后的维度=(2,6,2)，即第3维的多头上下文元素合并到第2维（也可以理解为合并多头为一头，维度从0开始计数），即总共3个维度；

```python
context_vector = context_vector.contiguous().view(size_batch, num_tokens, self.d_out)
# 把 `context_vector` 变成连续内存，再重新塑形为 `[batch 大小, token 数量, 输出维度]` 这个三维张量 (2,6,2)
# .contiguous(): PyTorch 的张量可能逻辑上是某个形状，但内存不是一整块连续的（比如经过转置、切片后）。
#       `contiguous()` 会返回一份内存排布连续的张量；后面 `view` 要求张量内存连续，否则报错。
#   .view(): 是重塑（reshape）操作，不拷贝数据（前提是连续），只是改张量的形状视图：
```

- <font color=red>步骤12-对上下文向量矩阵执行线性投影</font>：对合并维度后的上下文向量矩阵执行线性投影变换；

```python
context_vector = self.out_proj(context_vector) 
return context_vector
# out_proj为(2,2)线性变换层
# 即context_vector形状为 (2,6,2) -> (2,6,2)
```

<br>

#### 【queries,keys,values执行(1,2)转置前后的形状比对：(2,6,2,1)=>(2,2,6,1)】

![image-20261215070120809](../study-note/pic/diy-121501.jpg) ![image-20261215070534505](../study-note/pic/diy-121502.jpg)

#### 【注意力分数矩阵.shape=>(2,2,6,6)】

![image-20261214211813404](/Users/rong/build_a_llm_from_scratch/study-note/pic/diy-121403.jpg)

#### 【注意力权重矩阵.shape=>(2,2,6,6)】

![image-20261214211713786](../study-note/pic/diy-121404.jpg)

#### 【上下文向量矩阵张量.shape=>(2,6,2,1)】

![image-20261214212716542](../study-note/pic/diy-121405.jpg)

#### 【contiguous().view()之后的上下文向量.shape=(2,6,2)】

```python
# contiguous().view()之后的上下文向量.shape=(2,6,2)
# [
#         [
#                 [-0.4519,  0.2216],
#                 [-0.5889,  0.0122],
#                  [-0.6313, -0.0576],
#                  [-0.5685, -0.0832],
#                  [-0.5541, -0.0964],
#                  [-0.5311, -0.1077]
#          ],
# 
#         [
#                 [-0.4519,  0.2216],
#                  [-0.5889,  0.0122],
#                  [-0.6313, -0.0576],
#                  [-0.5685, -0.0832],
#                  [-0.5541, -0.0964],
#                  [-0.5311, -0.1077]
#          ]
#  ]
```

##### 关于 contiguous()与view()操作

1. **`.contiguous()`** PyTorch 的张量可能逻辑上是某个形状，但内存不是一整块连续的（比如经过转置、切片后）。`contiguous()` 会返回一份内存排布连续的张量；后面 `view` 要求张量内存连续，否则报错。
2. **`.view(a, b, c)`** 是重塑（reshape）操作，不拷贝数据（前提是连续），只是改张量的形状视图：
   - 第 0 维：`size_batch` → 批次大小
   - 第 1 维：`num_tokens` → 序列里 token 的数量
   - 第 2 维：`self.d_out` → 每一个 token 对应的向量维度（模型隐藏维度 / 输出维度）

等价理解： 原本 `context_vector` 是一维 / 其他形状，现在整理成：`(batch, seq_len, hidden_dim)`，也就是 Transformer 里最常见的「一批样本，每个样本一串 token，每个 token 一个向量」格式。

#### 【添加一个可选的线性投影后, context_vector.shape=(2,6,2)】

```python
添加一个可选的线性投影后, context_vector.shape=(2,6,2)
[
        [
                [0.3190, 0.4858],
                [0.2943, 0.3897],
                 [0.2856, 0.3593],
                 [0.2693, 0.3873],
                 [0.2639, 0.3928],
                 [0.2575, 0.4028]
         ],

        [
                [0.3190, 0.4858],
                 [0.2943, 0.3897],
                 [0.2856, 0.3593],
                 [0.2693, 0.3873],
                 [0.2639, 0.3928],
                 [0.2575, 0.4028]
         ]
 ]
```

<br>

#### 【3.6.2.1】批处理矩阵乘法举例

【test0306_p80_multi_head_attention_module_main_1.py】

```python
import torch
import torch.nn as nn

# 批处理矩阵乘法
a = torch.tensor([
                    [
                        [
                            [0.2745, 0.6584, 0.2775, 0.8573],
                            [0.8993, 0.0390, 0.9268, 0.7388],
                            [0.7179, 0.7058, 0.9156, 0.4340]
                        ],
                        [
                            [0.0772, 0.3565, 0.1479, 0.5331],
                            [0.4066, 0.2318, 0.4545, 0.9737],
                            [0.4606, 0.5159, 0.4220, 0.5786]
                        ]
                    ]
                 ]
)
# a.shape =  torch.Size([1, 2, 3, 4])
print("a.shape = ", a.shape)

# 在原始张量与转置后的张量之间执行批处理矩阵乘法， 其中我们转置了最后两个维度， 即 num_tokens 和 head_dim
print("\n=== 在原始张量与转置后的张量之间执行批处理矩阵乘法")
print("\na.transpose(2, 3) = ", a.transpose(2, 3)) # shape=(1,2,4,3)
# a.transpose(2, 3) =  tensor(
# [
#   [
#     [
#       [0.2745, 0.8993, 0.7179],
#       [0.6584, 0.0390, 0.7058],
#       [0.2775, 0.9268, 0.9156],
#       [0.8573, 0.7388, 0.4340]
#     ],
#     [
#       [0.0772, 0.4066, 0.4606],
#       [0.3565, 0.2318, 0.5159],
#       [0.1479, 0.4545, 0.4220],
#       [0.5331, 0.9737, 0.5786]
#      ]
#    ]
#  ]
#)

# (1,2,3,4) * (1,2,4,3) => (1,2,3,3)
result = a @ a.transpose(2, 3)
# result.shape =  torch.Size([1, 2, 3, 3])
print("\n result.shape = ", result.shape, "乘法结果:\n result = ", result)
# result =  tensor(
# [
#   [
#     [
#       [1.3208, 1.1631, 1.2879],
#       [1.1631, 2.2150, 1.8424],
#       [1.2879, 1.8424, 2.0402]
#     ],
#     [
#      [0.4391, 0.7003, 0.5903],
#      [0.7003, 1.3737, 1.0620],
#      [0.5903, 1.0620, 0.9912]
#     ]
#   ]
# ]
#)

# 单独计算每个头的矩阵乘法
print("\n\n=== 单独计算每个头的矩阵乘法（最终结果与批处理矩阵乘法结果完全相同）")
first_head = a[0, 0, :, :]
first_result = first_head @ first_head.T
print("first_head.shape = ", first_head.shape, " first_head = ", first_head, "\nfirst_result = ", first_result)
# torch.Size([3, 4])
# first_head =  tensor([[0.2745, 0.6584, 0.2775, 0.8573],
#         [0.8993, 0.0390, 0.9268, 0.7388],
#         [0.7179, 0.7058, 0.9156, 0.4340]])
#
# first_result =  tensor([[1.3208, 1.1631, 1.2879],
#         [1.1631, 2.2150, 1.8424],
#         [1.2879, 1.8424, 2.0402]])

second_head = a[0, 1, :, :]
print("second_head = ", second_head)
second_result = second_head @ second_head.T
print("\nsecond_result = ", second_result)
```

<br>

## 【3.7】小结

我们已经实现了将在实现和训练大语言模型时使用的 MultiHeadAttention 类。需要注 意的是，尽管代码功能齐全，但为了保持输出的可读性，我们使用了相对较小的嵌入维度和注意 力头数量。 

- <font color=red>相比之下，最小的 GPT-2 模型（参数量为 1.17 亿）有 12 个注意力头，上下文向量嵌入维度 为 768</font>，而最大的 GPT-2 模型（参数量为 15 亿）有 25 个注意力头，上下文向量嵌入维度为 1600。 请注意，在 GPT 模型中，词元输入和上下文嵌入的嵌入维度是相同的（d_in = d_out）。

<br>

---

# 【4】从头实现GPT模型进行文本生成

现在，<font color=red>我们 将实现大语言模型的其他构建块，并将它们组装成一个类 GPT 模型</font>，然后在第 5 章中训练它来 生成类似人类语言的文本。 图 4-1 展示的大语言模型架构包含多个构建块。

![image-20261216062352929](../study-note/pic/0401.png)

## 【4.1】构建一个大语言模型架构 

<font color=red>大语言模型定义</font>：比如 GPT（生成式预训练 Transformer），是旨在一次生成一个词（或词元） 的大型深度神经网络架构。

![image-20261216062605486](../study-note/pic/0402.png)

在深度学习和像 GPT 这样的大语言模型中，<font color=red>“参数”指的是模型的可训练权重</font>。这些权重本 质上是模型的内部变量，在训练过程中通过调整和优化来最小化特定的损失函数。这种优化使模 型能够从训练数据中学习。 

- 例如，在一个由 2048 维×2048 维的权重矩阵（或张量）表示的神经网络层中，矩阵中的 每个元素都是一个参数。由于矩阵有 2048 行和 2048 列，因此该层的参数总数为 2048×2048， 即 4 194 304。

可以通过以下 Python 字典指定小型 GPT-2 模型的配置，稍后我们将在代码示例中使用它。

```python
GPT_CONFIG_124M = {
 "vocab_size": 50257, # 词汇表大小
 "context_length": 1024, # 上下文长度（单句子长度，或单句子的词元数）
 "emb_dim": 768, # 嵌入维度
 "n_heads": 12, # 注意力头的数量
 "n_layers": 12, # 层数
 "drop_rate": 0.1, # dropout 率
 "qkv_bias": False # 查询-键-值偏置
}
```

参数说明： 

- vocab_size：表示会被 BPE 分词器使用的由 50 257 个单词组成的词汇表（参见第 2 章）。
- context_length： 指模型通过位置嵌入能够处理的最大输入词元数量（参见第 2 章）
- emb_dim 表示嵌入维度大小，可以将每个词元转化为 768 维的向量。
- n_heads 表示多头注意力机制中注意力头的数量（参见第 3 章）。
- n_layers 表示模型中的 Transformer 块数量，接下来的讨论中将介绍。
- drop_rate 表示 dropout 机制的强度（0.1 表示有 10%的隐藏单元被随机丢弃），以防止 过拟合（参见第 3 章）。
- qkv_bias 指的是是否在多头注意力机制的线性层中添加一个偏置向量，用于查询、键和 值的计算。

<font color=red>通过该配置，我们将实现一个 GPT 占位架构（DummyGPTModel，占位GPT模型，Dummy表示占位），如图 4-3 所示</font>。这将帮助 我们从全局上理解各个部分如何协同工作，以及构建完整的 GPT 模型架构还需要编写哪些其他 组件。

![image-20261216063438377](../study-note/pic/0403.png)

### 【4.1.1】 一个包含占位符的GPT模型架构类(Dummy-占位)

【GPT占位模型-test0401_p86_dummy_gpt_model.py】

```python
import torch
import torch.nn as nn

# 占位GPT模型
class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # nn.Embedding() 是 PyTorch 里的嵌入层，作用是把整数编号变成向量。
        # 它本质上是一张可以训练的查找表：给它一个编号，它返回表里对应的那一行。
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # 词汇表嵌入, shape=(50257,768)
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # 如 单个句子的位置嵌入， shape=(1024,768)
        self.drop_emb = nn.Dropout(cfg["drop_rate"]) # 随意隐藏率

        # 这行代码的意思是：把 n_layers 个 Transformer 块按顺序串起来，存为 self.trf_blocks。
        #  nn.Sequential 要求模块一个个传进去，不能直接传列表：
        #  nn.Sequential(*[a, b, c])   # 等价于 nn.Sequential(a, b, c)
        #  nn.Sequential：按顺序执行；
        #    之后只需写一行：x = self.trf_blocks(x) ; 就等价于
        #     for block in self.trf_blocks:
        #       x = block(x)  # 上一层的输出是下一层的输入; 数据流向是：x → 块1 → 块2 → 块3 → 输出
        # 使用占位符替换 DummyTransformerBlock

        # 创建 n_layers 个Transformer块
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg)
              for _ in range(cfg["n_layers"])
              ]
        )
        # 使用占位符替换 DummyLayerNorm-层归一化
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    # forward 方法描述了数据在模型中的处理流程：
    #   它首先计算输入索引的词元和位置嵌入，
    #   然后应用 dropout，
    #   接着通过 Transformer 块处理数据，再应用归一化，
    #   最后使用线性输出层生 成 logits。

    ## 这是 GPT 模型的前向传播函数：输入一批词的编号，输出每个位置上"下一个词"的打分。
    def forward(self, input_batch):
        batch_size, seq_len = input_batch.shape #  batch_size=句子数 ,seq_len=句子长度(单句子的词元数)
        print("input_batch = ", input_batch)
        # input_batch = tensor([[6109, 3626, 6100, 345],
        #                   [6109, 1110, 6622, 257]])

        tok_embeds = self.tok_emb(input_batch) # 词编号 → 词向量（词元嵌入向量） => 类似于查找
        print("tok_embeds.shape = ", tok_embeds.shape) # torch.Size([2, 4, 768])
        print("tok_embeds = ", tok_embeds)
        # tok_embeds = tensor([[[1.6146, 2.1622, 1.2770, ..., 0.0111, -1.1353, -0.2450],
        #                       [-1.6020, -1.3996, 0.4308, ..., 0.0913, -0.0614, -0.0538],
        #                       [0.7265, 1.0869, -0.2251, ..., -0.0742, 0.1081, 0.9774],
        #                       [-0.4047, -0.0914, -1.5747, ..., -1.5130, 0.4232, 0.5841]],
        #
        #                      [[1.6146, 2.1622, 1.2770, ..., 0.0111, -1.1353, -0.2450],
        #                       [-0.7858, 0.0101, 1.2537, ..., -0.2667, -0.7853, 1.3047],
        #                       [1.8873, 0.7559, -0.1797, ..., -0.0418, -0.4365, -0.3167],
        #                       [1.2758, -0.2896, 0.9539, ..., 0.3405, -1.0636, -0.0674]]],
        #                     grad_fn= < EmbeddingBackward0 >)

        # 位置编号 0 到 seq_len-1 → 位置向量（在第几个位置）
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=input_batch.device)
        )
        print("pos_embeds.shape = ", pos_embeds.shape)
        print("pos_embeds = ", pos_embeds) # torch.Size([4, 768])
        # pos_embeds = tensor([[0.8769, 0.2550, 0.8441, ..., -1.0354, 1.3085, 1.7957],
        #         [-1.0029, 0.0995, 1.2459, ..., 1.5453, -0.1126, -1.5197],
        #         [1.3317, 0.7561, 0.9077, ..., 0.0830, 1.8336, -2.2225],
        #         [-1.2565, -2.0294, -1.3685, ..., 1.8521, 0.5519, 0.8279]],
        #        grad_fn= < EmbeddingBackward0 >)

        # 广播相加： 词向量与位置向量相加
        # pos_embeds 会通过广播机制自动加到 batch 中每个样本上,
        x = tok_embeds + pos_embeds # shape=(2,4,768)

        # Dropout：训练时随机置零一部分值，防止过拟合
        x = self.drop_emb(x)
        # 依次通过多个 Transformer 块
        x = self.trf_blocks(x)

        # 层归一化，让数值稳定， 得到注意力权重
        x = self.final_norm(x)

        # 线性层，把向量映射到整个词表(词汇表所有词元的权重矩阵对目标向量执行线性变换)
        logits = self.out_head(x) # shape=(2,4,768) => (2,4,50257)
        return logits
         # 补充：生成文本时，通常只取最后一个位置的打分来预测下一个词：
         #   next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)   # [batch_size, 1]

# 一个简单的占位符类，稍后将被真正的 TransformerBlock 替换
class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        return x

# 一个简单的占位符类，稍后将被真正的 层归一化 替换
class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()

    def forward(self, x):
        return x
```



<font color=red>DummyGPTModel 类中的模型架构包括：</font>词元和位置嵌入、dropout、一系列 Transformer 块（DummyTransformerBlock）、最终层归一化（DummyLayerNorm）和线性输 出层（out_head）。配置信息通过一个 Python 字典（比如我们之前创建的 GPT_CONFIG_124M） 传入。

<font color=red>forward 方法描述了数据在模型中的处理流程：</font> 它首先计算输入索引的词元和位置嵌入， 然后应用 dropout，接着通过 Transformer 块处理数据，再应用归一化，最后使用线性输出层生 成 logits。

<br>

### 【4.1.2】初始化新的GPT模型及分词器实现

接下来，我们将准备输入数据并初始化一个新的 GPT 模型，以展示其使用方法。

<font color=red>基于对分 词器的实现（参见第 2 章），现在我们将宏观地概述数据在 GPT 模型中的流入和流出过程</font>，如 图 4-4 所示。

![image-20261216070417854](../study-note/pic/0404.png)

#### 【测试用例-测试GPT占位模型-DummyGPTModel】

【test0401_p86_dummy_gpt_model_main.py】

```python
import tiktoken
import torch

from src.chapter04.test0401_p86_dummy_gpt_model import DummyGPTModel

print("\n===使用python字典指定小型GPT-2模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,  # 词汇表大小
    "context_length": 1024, # 上下文长度(模型通过位置嵌入能够处理的最大输入词元数量，或单个句子的词元数量)
    "emb_dim": 768, # 嵌入向量维度，可以把每个词元转为768维向量
    "n_heads": 12, # 注意力头个数
    "n_layers": 12, # 模型中的 Transformer块数量
    "drop_rate": 0.1, # 丢弃率
    "qkv_bias": False # 是否偏置项
}

print("\n=== 使用第2章介绍的tiktoken分词器对包含两个文本输入的批次进行分词处理， 以供GPT模型使用")
tokenizer = tiktoken.get_encoding("gpt2")
input_batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"

print("\n=== tiktoken分词器分词结果")
print("tokenizer.encode(txt1) = ", tokenizer.encode(txt1))
print("tokenizer.encode(txt2) = ", tokenizer.encode(txt2))
# tokenizer.encode(txt1) =  [6109, 3626, 6100, 345]
# tokenizer.encode(txt2) =  [6109, 1110, 6622, 257]

# 构建批量输入 input_batch，包含多个输入样本
input_batch.append(torch.tensor(tokenizer.encode(txt1)))
input_batch.append(torch.tensor(tokenizer.encode(txt2)))
input_batch = torch.stack(input_batch, dim=0)
print("\ninput_batch = ", input_batch)
# input_batch =  tensor([[6109, 3626, 6100,  345],
#         [6109, 1110, 6622,  257]])

# 接下来， 初始化一个参数为1.24亿的 DummyGPTModel 实例，并将分词后的批次数据传递给DummyGPTModel得到logits
# (logits：模型输出的原始预测值，尚未经过softmax等归一化处理)
print("\n\n=== 初始化一个参数为1.24亿的 DummyGPTModel 实例，并将分词后的批次数据传递给DummyGPTModel 得到logits")
torch.manual_seed(123)
dummy_gpt_model = DummyGPTModel(GPT_CONFIG_124M)
logits = dummy_gpt_model(input_batch)
print("\n=== logits.shape = ", logits.shape)
print("\n=== logits = ", logits)
# === logits.shape =  torch.Size([2, 4, 50257])
# === logits =  tensor([
#	[
#   [-1.2034,  0.3201, -0.7130,  ..., -1.5548, -0.2390, -0.4667],
#   [-0.1192,  0.4539, -0.4432,  ...,  0.2392,  1.3469,  1.2430],
#   [ 0.5307,  1.6720, -0.4695,  ...,  1.1966,  0.0111,  0.5835],
#   [ 0.0139,  1.6754, -0.3388,  ...,  1.1586, -0.0435, -1.0400]
# ],
#
# [
#		[-1.0908,  0.1798, -0.9484,  ..., -1.6047,  0.2439, -0.4530],
#   [-0.7860,  0.5581, -0.0610,  ...,  0.4835, -0.0077,  1.6621],
#   [ 0.3567,  1.2698, -0.6398,  ..., -0.0162, -0.1296,  0.3717],
#   [-0.2407, -0.7349, -0.5102,  ...,  2.0057, -0.3694,  0.1814]
# ]
#],
#        grad_fn=<UnsafeViewBackward0>)
```

【输出说明】

- 输出张量包含两行，对应于两个文本样本。每个文本样本由 4 个词元组成。每个词元是一个 50 257 维的向量，与分词器的词汇表大小一致。
- 嵌入的维度为 50 257，因为这些维度中的每一维代表词汇表中的一个唯一词元。在我们实现 后处理代码时，将把这些 50 257 维的向量转换回词元 ID，然后将它们解码为单词。

接下来，实现 真正的层归一化类，以此来替换之前代码中的 DummyLayerNorm。

<br>

## 【4.2】使用层归一化进行归一化激活

<font color=red>问题：由于梯度消失或梯度爆炸等问题，训练深层神经网络有时会变得具有挑战性</font>。

- 换句话说，网络难以学习数据中的潜在模式，从而无法进行准确预测或决策。

[层归一化介绍](https://blog.csdn.net/PacosonSWJTU/article/details/172816145?spm=1011.2415.3001.5331)

<font color=red>层归一化作用</font>：最终 Transformer 块的输出会经过最后一步的层归一化处理，然后传递到线性输出层。这 个层会将 Transformer 的输出映射到一个高维空间（在本例中为 50 257 维，对应模型的词汇表 大小），以预测序列中的下一个词元。

<br>

### 【4.2.1】层归一化介绍

<font color=red>层归一化：</font>主要思想是调 整神经网络层的激活（输出），使其均值为 0 且方差（单位方差）为 1。

- 这种调整有助于加速权 重的有效收敛，并确保训练过程的一致性和可靠性。

![image-20261220103638461](../study-note/pic/0405.png)

我们实现了一个具有 5 个输入和 6 个输出的神经网 络层，并将其应用于两个输入示例：

```python
print("\n\n=== 层归一化")
torch.manual_seed(123)
# 步骤1： 创建2个训练样本，每个样本包含5个维度或特征
batch_example = torch.randn(2, 5)
print("batch_example = ", batch_example)
# batch_example =  tensor([[-0.1115,  0.1204, -0.3696, -0.2404, -1.1969],
#         [ 0.2093, -0.9724, -0.7550,  0.3239, -0.1085]])

# nn.Sequential多个转换器按顺序执行：用 PyTorch 搭建了一个两步串联的小网络层:先做线性变换,再过 ReLU 激活。
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
layer_out = layer(batch_example)
print("层处理（输出）结果-layer_out = ", layer_out)
# 层处理（输出）结果-layer_out =  tensor([[0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
#         [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000]],
#        grad_fn=<ReluBackward0>)
```

【代码说明】

- nn.Sequential(nn.Linear(5, 6), nn.ReLU())： 我们编写的神经网络层包括一个线性层和一个非线性激活函数 ReLU（修正线性单元），ReLU 是 神经网络中的一种标准激活函数。
- <font color=red>激活函数ReLU：</font> 它只是简单地将负输 入值设为 0，从而确保层的输出值都是正值；

<br>

### 【4.2.2】检查均值与方差

对这些输出应用层归一化之前，先检查一下均值和方差：

```python
print("\n=== 层归一化前，检查层处理结果的均值与方差")
# layer_out.shape = (2,6)
layer_out_mean = layer_out.mean(dim=-1, keepdim=True)    # layer_out_mean.shape=(2,6)
layer_out_variance = layer_out.var(dim=-1, keepdim=True) # layer_out_variance.shape=(2,6)
print("均值mean = ", layer_out_mean, "\n方差variance = ", layer_out_variance)
# 均值mean =  tensor([[0.1324],
#         [0.2170]], grad_fn=<MeanBackward1>)
# 方差variance =  tensor([[0.0231],
#         [0.0398]], grad_fn=<VarBackward0>)
```

【代码说明】

- 在进行均值或方差等运算时，使用 keepdim=True 可以确保输出张量与输入张量具有相同 的维度<font color=red>（layer_out, layer_out_mean, layer_out_variance，三者的维形状都是(2,6)）</font>，尽管这类运算是沿指定的维度 dim 减少张量的。

#### 【4.2.2.1】dim参数的作用

![image-20261220105337006](../study-note/pic/0406.png)

### 【4.2.3】执行层归一化

```python
# 步骤3：层归一化操作：具体方法是减少均值，并将结果除以方差的平方根（即标准差）
print("\n===步骤3：层归一化操作：具体方法是减少均值，并将结果除以方差的平方根（即标准差）")
layer_out_norm = (layer_out - layer_out_mean) / torch.sqrt(layer_out_variance)
layer_out_norm_mean = layer_out_norm.mean(dim=-1, keepdim=True)
layer_out_norm_variance = layer_out_norm.var(dim=-1, keepdim=True)
print("层归一化结果 layer_out_norm = ", layer_out_norm) # layer_out_norm.shape=(2,6)
print("层归一化结果均值 layer_out_norm_mean = ", layer_out_norm_mean) # layer_out_norm_mean.shape=(2,1)
print("层归一化结果方差 layer_out_norm_variance = ", layer_out_norm_variance) # layer_out_norm_variance.shape=(2,1)
# 层归一化结果 layer_out_norm =  tensor([[ 0.6159,  1.4126, -0.8719,  0.5872, -0.8719, -0.8719],
#         [-0.0189,  0.1121, -1.0876,  1.5173,  0.5647, -1.0876]],
#        grad_fn=<DivBackward0>)
# 层归一化结果均值 layer_out_norm_mean =  tensor([[9.9341e-09],
#         [0.0000e+00]], grad_fn=<MeanBackward1>)
# 层归一化结果方差 layer_out_norm_variance =  tensor([[1.0000],
#         [1.0000]], grad_fn=<VarBackward0>)
```

其中 $9.9341e^{-9}$ 采用科学计数法， 非常小，接近于0； 为了提高可读性，可以通过将 sci_mode 设置为 False 来关闭科学记数法，从而在打印张 量值时避免使用科学记数法：

```python
# 为提高可读性， 通过将sci_mode设置为False来关闭科学计数法，从而在打印张量值时避免使用科学计数法
print("\n\n=== 通过将sci_mode设置为False来关闭科学计数法")
torch.set_printoptions(sci_mode=False)
print("层归一化结果均值 layer_out_norm_mean = ", layer_out_norm_mean)
print("层归一化结果方差 layer_out_norm_variance = ", layer_out_norm_variance)
# 层归一化结果均值 layer_out_norm_mean =  tensor([[    0.0000],
#         [    0.0000]], grad_fn=<MeanBackward1>)
# 层归一化结果方差 layer_out_norm_variance =  tensor([[1.0000],
#         [1.0000]], grad_fn=<VarBackward0>)
```

【代码说明】

- 归一化后，均值都是0，方差都是1，即层输出的注意力分数权重满足正态分布；

<br>

### 【4.2.4】整合到层归一化类

【test0402_p90_layer_norm_module.py】

```python
import torch
import torch.nn as nn

# 层归一化类
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 # 小常数, epsilon
        # 这两行定义了 LayerNorm(层归一化)里两个可学习的参数:缩放系数 scale 和平移系数 shift。
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, batch_example):
        print("batch_example.shape = ", batch_example.shape) # batch_example.shape=(2,5)
        print("batch_example = ", batch_example)
        # batch_example.shape = torch.Size([2, 5])
        # batch_example = tensor([[-0.1115, 0.1204, -0.3696, -0.2404, -1.1969],
        #             [0.2093, -0.9724, -0.7550, 0.3239, -0.1085]])
        mean = batch_example.mean(dim=-1, keepdim=True) # 计算注意力分数矩阵的均值
        variance = batch_example.var(dim=-1, keepdim=True, unbiased=False) # 计算注意力分数矩阵的方差
        norm_batch_example = (batch_example - mean) / torch.sqrt(variance + self.eps) # 执行归一化
        return self.scale * norm_batch_example + self.shift
```

【测试用例-test0402_p90_layer_norm_module_main.py】

```python
import torch

from src.chapter04.test0402_p90_layer_norm_module import LayerNorm

print("\n\n=== 层归一化")
torch.manual_seed(123)
# 步骤1： 创建2个训练样本，每个样本包含5个维度或特征
batch_example = torch.randn(2, 5)

layer_norm = LayerNorm(emb_dim=5)
layer_norm_result = layer_norm(batch_example)

layer_norm_result_mean = layer_norm_result.mean(dim=-1, keepdim=True)
layer_norm_result_variance = layer_norm_result.var(dim=-1, keepdim=True, unbiased=False)
# 关闭科学计数法
torch.set_printoptions(sci_mode=False)
print("层归一化结果均值mean = ", layer_norm_result_mean)
print("层归一化结果方差variance = ", layer_norm_result_variance)
# 层归一化结果均值mean =  tensor([[    -0.0000],
#         [     0.0000]], grad_fn=<MeanBackward1>)
# 层归一化结果方差variance =  tensor([[1.0000],
#         [1.0000]], grad_fn=<VarBackward0>)
```

【代码说明】

- 这个层归一化的具体实现作用在输入张量 x（x是输入的批量样本） 的最后一个维度上，该维度对应于嵌入维度 （emb_dim）；
- 变量 eps 是一个小常数（epsilon），在归一化过程中会被加到方差上以防止除零错误。
- scale 和 shift 是两个可训练的参数（与输入维度相同），如果在训练过程中发现调整它们 可以改善模型的训练任务表现，那么大语言模型会自动进行调整。这使得模型能够学习适合其数 据处理的最佳缩放和偏移；

<br>

<font color=red>接下来，我们将 研究 GELU 激活函数</font>，它是大语言模型中使用的激活函数之一，而不是前面用过的传统 ReLU 函数。

![image-20261220111817220](../study-note/pic/0407.png)

## 【4.3】实现具有GELU激活函数的前馈神经网络

<font color=red>我们将实现一个作为大语言模型 Transformer 块一部分的小型神经网络子模块</font>。首先要实现的是 GELU 激活函数，该函数在这个神经网络子模块中非常重要。

- <font color=red>在大语言模型中，除了传统的 ReLU，还有其他几种激活函数，其中两个值得 注意的例子是 GELU（Gaussian Error Linear Unit）和 SwiGLU（Swish-gated Linear Unit）</font>。GELU 和 SwiGLU 是更为复杂且平滑的激活函数，分别结合了高斯分布和 sigmoid 门控线性 单元。与较为简单的 ReLU 激活函数相比，它们能够提升深度学习模型的性能。

### 【4.3.1】GELU激活函数定义

<font color=red>GELU激活函数定义</font>：GELU(Gaussian Error Linear Unit,高斯误差线性单元)由 Hendrycks 和 Gimpel 于 2016 年提出，定义如下：
$$
GELU(x) =x \cdot \Phi(x), 其中 \Phi(x) 是标准高斯分布的累积分布函数
$$
其中 Φ(x) 是标准正态分布的累积分布函数(CDF):

$$\Phi(x) = \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

所以精确形式为:

$$\text{GELU}(x) = \frac{x}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

**直观理解:** 它相当于用输入值 x 乘以"该输入被保留的概率"Φ(x)。x 越大,越接近完全保留(近似 ReLU 的恒等部分); x 越负,越接近被置零;在 0 附近则平滑过渡,而不是像 ReLU 那样有拐点。

**<font color=red>然而，在实际操作中，通常我们会使用一种计算量较小的近似实 现（原始的 GPT-2 模型也是使用这种通过曲线拟合得到的近似方法进行训练的），即常用的近似形式(tanh 近似):</font>**
$$
\text{GELU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}\left(x + 0.044715x^3\right)\right]\right)
$$
另一种更简单的近似是 x·σ(1.702x),其中 σ 为 sigmoid 函数。

**性质:**

- 光滑、处处可导,非单调(在 x 为负的一小段区间内会略低于 0)
- 在 BERT、GPT 系列等 Transformer 模型中被广泛使用

**PyTorch 用法:**

```python
import torch.nn as nn
gelu = nn.GELU()                    # 精确版本
gelu_tanh = nn.GELU(approximate='tanh')  # tanh 近似
```

<br>

### 【4.3.2】GELU激活函数的实现

【GELU激活函数-test0403_p95_gelu_module.py】

```python
import torch
import torch.nn as nn

# GELU激活函数的实现
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # tanh 近似的GELU激活函数
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))
```



#### 【4.3.2.1】比较GELU与ReLU函数的图像

【test0403_p95_gelu_relu_compare.py】

```python
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from src.chapter04.test0403_p95_gelu_module import GELU
import torch.nn as nn
import torch

print("\n\n=== 比较GELU与ReLU函数的图像")
gelu, relu = GELU(), nn.ReLU()

# 在-3和3之间创建100个样本数据点
x = torch.linspace(-3, 3, 100)
# 执行 GELU， RELU激活函数
y_gelu, y_relu = gelu(x), relu(x)

# 画图
plt.figure(figsize=(8, 3))
for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
    plt.subplot(1, 2, i)
    plt.plot(x, y)
    plt.title(f"{label} activation function")
    plt.xlabel("x")
    plt.ylabel(f"{label}(x)")
    plt.grid(True)
plt.tight_layout()
plt.show()
```

【比对结果】

![image-20261220134710547](../study-note/pic/0408.png)

![image-20261220134837942](../study-note/pic/0408_b.png)

【图片说明】

- <font color=red>GELU（左）：</font>  是一个平滑的非线性函数，它近似 ReLU，但在几乎所有负值 （除了在 x 约等于-0.75 的位置外）上都有非零梯度。
- <font color=red>ReLU（右）：</font> 是一个分段线性函数，当输入为正数时直接输出输入 值，否则输出 0。

【<font color=red>GELU与RELU比对说明</font>】

- GELU 的平滑特性可以在训练过程中带来更好的优化效果，因为它允许模型参数进行更细微 的调整。相比之下，ReLU 在零点处有一个尖锐的拐角（参见图 4-8 的右图），有时会使得优化过 程更加困难，特别是在深度或复杂的网络结构中。
- 此外，ReLU 对负输入的输出为 0，而 GELU 对负输入会输出一个小的非零值。这意味着在训练过程中，接收到负输入的神经元仍然可以参与 学习，只是贡献程度不如正输入大。

<br>

### 【4.3.3.】实现前馈神经网络FeedForward

使用 GELU函数来实现小型神经网络模块 FeedForward， 该模块将在大语言模型的 Transformer 块中使用。

【前馈神经网络模块-test0403_p96_feed_forward_module.py】

```python
import torch.nn as nn
from src.chapter04.test0403_p95_gelu_module import GELU

# 前馈神经网络模块
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # 定义一个小型神经网络，包括3层，2个线性层，1个GELU激活层
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        # 输入经过3层神经网络， 得到输出
        return self.layers(x)
```

【代码解说】

- <font color=red>FeedForward 模块是一个小型神经网络，由两个线性层和一个 GELU 激活函数组成</font>。 
- 在参数量为 1.24 亿的 GPT 模型中，该模块通过 GPT_CONFIG_124M 字典接收输入批次，其中每 个词元的嵌入维度为 768，即 ``` GPT_CONFIG_124M["emb_dim"] = 768```。

![image-20261220140127727](../study-note/pic/0409.png)

#### 【前馈神经网络测试用例】

【test0403_p96_feed_forward_module_main.py】

```python
import torch
from src.chapter04.test0403_p96_feed_forward_module import FeedForward

print("\n\n===使用python字典指定小型GPT-2模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

# 创建前馈神经网络实例
feed_forward = FeedForward(GPT_CONFIG_124M)

# 创建批次维度为2的样本输入( 每批2个样本，每个样本3个词元，每个词元的嵌入维度为768 )
batch_inputs = torch.rand(2, 3, 768)
# 通过前馈神经网络处理输入样本
feed_forward_result = feed_forward(batch_inputs)
print("\n\n===feed_forward_result.shape = ", feed_forward_result.shape)
# ===feed_forward_result.shape =  torch.Size([2, 3, 768])
print("\nfeed_forward_result = ", feed_forward_result)
# ffeed_forward_result =  tensor([[[-0.1190,  0.0430, -0.1174,  ..., -0.0706, -0.0469,  0.1185],
#          [-0.0381, -0.0049, -0.0023,  ..., -0.0143, -0.0321,  0.0842],
#          [ 0.0006,  0.0920, -0.0800,  ..., -0.0872, -0.0275,  0.1451]],
#
#         [[ 0.0026,  0.0888, -0.1051,  ...,  0.0077, -0.0346,  0.0587],
#          [-0.0164,  0.0680, -0.0986,  ..., -0.1227, -0.0268, -0.0614],
#          [ 0.0482,  0.0467, -0.1651,  ...,  0.0179,  0.0443,  0.0024]]],
#        grad_fn=<ViewBackward0>)
```

#### 【前馈神经网络作用总结】

<font color=red>FeedForward 模块在提升模型学习和泛化能力方面非常关键。</font> 虽然该模块的输入和输出维 度保持一致，但它通过第一个线性层将嵌入维度扩展到了更高的维度，如图 4-10 所示。扩展之 后，应用非线性 GELU 激活函数，然后通过第二个线性变换将维度缩回原始大小。这种设计允许 模型探索更丰富的表示空间。

![image-20261220141006485](../study-note/pic/0410.png)

此外，输入维度和输出维度的一致性简化了架构，使我们在后续堆叠多个层时无须调整维 度，从而增强了模型的扩展能力。

<br>

接下来，我们将<font color=red>介绍插入在神经网络不同层之间的快捷连接的概念</font>，这对于提升深度神经网络架构的训练性能非常 重要。

![image-20261220141226128](../study-note/pic/0411.png)

<br>

---

## 【4.4】添加快捷连接 

<font color=red>快捷连接定义：</font> **快捷连接（Shortcut Connection，常称为残差连接 Residual Connection）**： 在神经网络中，将某一层的输入，**跳过一层或多层网络运算**，直接传递到后续层，与该位置主干分支的输出进行融合（ResNet 中是逐元素相加）的一种跨层连接结构。

- <font color=red>快捷连接的目的：</font> 最初用 于计算机视觉中的深度网络（特别是残差网络），目的是缓解梯度消失问题。梯度消失问题指的 是在训练过程中，梯度在反向传播时逐渐变小，导致早期网络层难以有效训练。

### 【4.4.1】快捷连接的实现 

<font color=red>如图 4-12 所示，快捷连接通过跳过一个或多个层，为梯度在网络中的流动提供了一条可替代 且更短的路径 </font>。这是通过将一层的输出添加到后续层的输出中实现的。这也是为什么这种连接被 称为跳跃连接。在反向传播训练中，它们在维持梯度流动方面扮演着至关重要的角色。

![image-20261220143045506](../study-note/pic/0412.png)

#### 【基于快捷连接的神经网络代码实现】

```python
import torch.nn as nn

from src.chapter04.test0403_p95_gelu_module import GELU

# 4.4 基于快捷连接的神经网络
class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        # 定义具有5层的深度神经网络，每层由一个线性层和一个GELU激活函数组成
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])

    def forward(self, x):
        for layer in self.layers:
            # 计算当前层的输出
            layer_output = layer(x)
            # 检查是否可以使用快捷连接，是则执行残差相加
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x
```

#### 【没有快捷连接与有快捷连接的神经网络比对】

【test0404_p99_shortcut_connection_module_main.py】

```python
import torch
import torch.nn as nn
from src.chapter04.test0404_p99_shortcut_connection_module import ExampleDeepNeuralNetwork

# 实现没有快捷连接的神经网络（以便与快捷连接的神经网络做比对）
layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([[1., 0., -1.]])

# 指定随机种子用于初始化权重，以确保结果可复现
torch.manual_seed(123)

# ========== 【1】 创建神经网络实例, use_shortcut=False，表示没有快捷连接的神经网络
model_without_shortcut = ExampleDeepNeuralNetwork(layer_sizes, use_shortcut=False)

# 定义在模型的反向传播过程中计算梯度的函数
def print_gradient(model, x):
    # 前向传播
    output = model(x)
    target = torch.tensor([[0.]])

    # 基于目标和输出之间的差距来计算损失
    loss = nn.MSELoss()
    loss = loss(output, target)

    # 使用反向传播来计算梯度
    loss.backward()

    # 打印梯度
    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient name of {param.grad.abs().mean().item()}")

print("\n===使用print_gradient函数打印没有快捷连接模型的梯度")
print_gradient(model_without_shortcut, sample_input)
# layers.0.0.weight has gradient name of 0.00020173587836325169
# layers.1.0.weight has gradient name of 0.0001201116101583466
# layers.2.0.weight has gradient name of 0.0007152041653171182
# layers.3.0.weight has gradient name of 0.001398873864673078
# layers.4.0.weight has gradient name of 0.005049646366387606

# ========== 【2】创建神经网络实例, use_shortcut=True，表示基于快捷连接的神经网络
torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(layer_sizes, use_shortcut=True)
print("\n===使用print_gradient函数打印基于快捷连接的模型的梯度")
print_gradient(model_with_shortcut, sample_input)
# layers.0.0.weight has gradient name of 0.22169792652130127
# layers.1.0.weight has gradient name of 0.20694106817245483
# layers.2.0.weight has gradient name of 0.32896995544433594
# layers.3.0.weight has gradient name of 0.2665732502937317
# layers.4.0.weight has gradient name of 1.3258541822433472
```

【代码说明】

- 这段代码定义了一个损失函数，用于计算模型输出与用户指定目标（为简化处理，这里设为 0） 的接近程度。然后，当调用 loss.backward()时，PyTorch 会计算模型中每一层的损失梯度。 我们可以通过 model.named_parameters()迭代权重参数。
- <font color=red>.backward()方法是 PyTorch 中的一个便捷方法，它可以在模型训练中计算所需的损失梯度</font>，而无须我们自己手动实现复杂的梯度计算过程，这极大地简化了深度神经网络的 使用。

【包含快捷连接与否的梯度比对】

- <font color=red>不包含快捷连接的print_gradients 函数的输出显示： </font> 梯度在从最后一层（layers.4）到第 1 层（layers.0） 的过程中逐渐变小，这种现象称为<font color=red>梯度消失问题</font>。
- <font color=red>快捷连接在解决深度神经网络中梯度消失问题的限制方面非常重要</font>。快捷连接是诸如 大语言模型等超大规模模型的核心构建块，它们将通过确保各层之间梯度的稳定流动来帮助实现 更有效的训练。

<br>

接下来，**我们会把之前讨论的所有概念（层归一化、GELU 激活函数、前馈神经网络和快捷 连接）连接在一个 Transformer 块**中，这是构建 GPT 架构所需的最后一个构建块。

<br>

---

## 【4.5】连接 Transformer块中的注意力层和线性层

现在，我们将实现 Transformer 块，这是 GPT 和其他大语言模型架构的基本构建块。

- Transformer块：结合了我们之前提及的多个概念，包括 多头注意力、层归一化、dropout、前馈层和 GELU 激活函数。

图 4-13 展示了一个 Transformer 块，它结合了多个组件，包括掩码多头注意力模块（参见 第 3 章）和我们之前实现的 FeedForward 模块（参见 4.3 节）。当 Transformer 块处理输入序 列时，序列中的每个元素（如单词或子词）都被表示为一个固定大小的向量（此处为 768 维）。

- <font color=red>Transformer 块内的操作，包括多头注意力和前馈层，旨在以保持这些向量维度的方式来转换它们</font>。

<font color=red>Transformer 块的核心思想：</font> 自注意力机制在多头注意力块中用于识别和分析输入序列中 元素之间的关系。相比之下，前馈神经网络则在每个位置上对数据进行单独的修改。

- <font color=red>这种多头注意力+前馈层的组合</font> 不 仅提供了对输入更细致的理解和处理，而且提升了模型处理复杂数据模式的整体能力，如图4-13所示。

![image-20261220153548837](/Users/rong/build_a_llm_from_scratch/study-note/pic/0413.png)

### 【4.5.1】Transformer块组件实现（包含层归一化+掩码多头注意力+前馈层+dropout）

【注意力块-test0405_p103_transformer_block_module.py】

```python
import torch.nn as nn

from src.chapter03.test0306_p78_multi_head_attention_module import MultiHeadAttention
from src.chapter04.test0402_p90_layer_norm_module import LayerNorm
from src.chapter04.test0403_p96_feed_forward_module import FeedForward

# 定义Transformer块类
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = MultiHeadAttention(
            d_in=cfg["emb_dim"], # 词元嵌入维度
            d_out=cfg["emb_dim"], # 词元嵌入维度
            context_length=cfg["context_length"], # 单句子的词元数
            num_heads=cfg["n_heads"], # 注意力头数
            dropout=cfg["drop_rate"], # 随机丢弃率
            qkv_bias=cfg["qkv_bias"] # 是否有偏置
        )
        self.feed_forward = FeedForward(cfg) # 前馈神经网络
        self.layer_norm1 = LayerNorm(cfg["emb_dim"]) # 归一化层1
        self.layer_norm2 = LayerNorm(cfg["emb_dim"]) # 归一化层2
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"]) # dropout丢弃层

    def forward(self, batch_inputs):
        # 在注意力块中添加快捷连接
        shortcut = batch_inputs
        # 1. 层归一化
        batch_inputs = self.layer_norm1(batch_inputs)
        # 2. 多头注意力机制
        batch_inputs = self.attention(batch_inputs)
        # 3. 丢弃部分权值，防止过拟合
        batch_inputs = self.drop_shortcut(batch_inputs)
        # 把原始输入添加回来
        batch_inputs = batch_inputs + shortcut

        # 在前馈层中添加快捷连接
        shortcut = batch_inputs
        # 1. 层归一化
        batch_inputs = self.layer_norm2(batch_inputs)
        # 2. 前馈神经网络
        batch_inputs = self.feed_forward(batch_inputs)
        # 3. 丢弃部分权值，防止过拟合
        batch_inputs = self.drop_shortcut(batch_inputs)
        # 把原始输入添加回来
        batch_inputs = batch_inputs + shortcut
        return batch_inputs
```

【代码说明】

- <font color=red>这段代码定义了一个 TransformerBlock 类：</font> 该类在 PyTorch 中实现了一个多头注意力机制 （MultiHeadAttention）和一个前馈神经网络（FeedForward）。 
- <font color=red>层归一化与dropout：</font> 层归一化（LayerNorm）应用于这两个组件之前，而 dropout 应用于这两个组件之后，以便 对模型进行正则化并防止过拟合。
- <font color=red>前向传播+快捷连接：</font>  TransformerBlock 类还实现了前向传播，其中每个组件后面都跟着一个快捷连接，将块 的输入加到其输出上。这个关键特性有助于在训练过程中使梯度在网络中流动，并改善深度模型 的学习效果； 

【测试用例-Transformer块组件】

```python
import torch
from src.chapter04.test0405_p103_transformer_block_module import TransformerBlock

# Transformer块测试案例

print("\n\n===使用python字典指定小型GPT-2模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

print("\n\n=== Transformer块测试案例")
torch.manual_seed(123)
x = torch.rand(2, 4, 768)
print("\nx.shape = ", x.shape)
# x.shape =  torch.Size([2, 4, 768])

transformer_block = TransformerBlock(GPT_CONFIG_124M)
transformer_block_output = transformer_block(x)
print("\ntransformer_block_output.shape = ", transformer_block_output.shape)
print("\ntransformer_block_output = ", transformer_block_output)
# transformer_block_output.shape =  torch.Size([2, 4, 768])
# transformer_block_output =  tensor([[[ 0.3628,  0.2068,  0.1378,  ...,  1.6130,  0.6834,  0.9405],
#          [ 0.2828, -0.1074,  0.0276,  ...,  1.3251,  0.3856,  0.7150],
#          [ 0.5910,  0.4426,  0.3541,  ...,  1.5575,  0.7260,  1.2165],
#          [ 0.2230,  0.7529,  0.9257,  ...,  0.9274,  0.7475,  0.9625]],
#
#         [[ 0.3897,  0.8890,  0.6291,  ...,  0.4641,  0.3794,  0.1366],
#          [ 0.0259,  0.4077, -0.0179,  ...,  0.7759,  0.5887,  0.7169],
#          [ 0.8902,  0.2369,  0.1605,  ...,  0.9420,  0.8058,  0.5586],
#          [ 0.4029,  0.4937,  0.4106,  ...,  1.7933,  1.3422,  0.6940]]],
#        grad_fn=<AddBackward0>)
```

【代码说明】

- 在整个 Transfromer 块架构中保持形状不变并非偶然，而是其设计的一个重要方面。这种设 计使其能有效应用于各种序列到序列的任务，其中每个输出向量直接对应一个输入向量，保持一 一对应的关系。
- 然而，正如我们在第 3 章中所学到的，输出是一个包含整个输入序列信息的上下 文向量。这意味着，<font color=red>虽然序列的物理维度（长度和特征尺寸）在通过 Transformer 块时保持不变， 但每个输出向量的内容都要重新编码，以整合来自整个输入序列的上下文信息</font>。

<br>

在实现了 Transformer 块之后，我们现在具备了构建 GPT 架构所需的所有构建块。如图 4-14 所示，<font color=red>Transformer 块结合了层归一化、前馈神经网络、GELU 激活函数和快捷连接 </font>。

![image-20261220152628645](../study-note/pic/0414.png)

<br>

---

## 【4.6】实现GPT模型

我们将把 DummyTransformerBlock 占位符和 DummyLayerNorm 占位符替换为 之前编写的真正的 TransformerBlock 类和 LayerNorm 类，从而组装出一个完全可用且参数 量为 1.24 亿的 GPT-2 模型。

- 补充：在第 5 章中，我们将对 GPT-2 模型进行预训练。在第 6 章中，我们 将从 OpenAI 加载预训练的权重。

### 【4.6.1】GPT模型架构概览

<font color=red>GPT模型架构概览，如图 4-15 所示，其中包括了我们到 目前为止讨论的所有概念</font>。

- <font color=red>可以看到，Transformer 块在 GPT 模型架构中被多次重复。</font>  在参数量为 1.24 亿的 GPT-2 模型中，这个 Transformer 块被重复使用了 12 次，这可以通过 GPT_CONFIG_124M 字典中的 n_layers 条目进行指定。在最大规模的 GPT-2 模型（参数量为 15.42 亿）中，这个 Transformer 块被重复了 48 次。
- <font color=red>最终 Transformer 块的输出会经过最后一步的层归一化处理，然后传递到线性输出层。</font>  这 个层会将 Transformer 的输出映射到一个高维空间（在本例中为 50 257 维，对应模型的词汇表 大小），以预测序列中的下一个词元。

![image-20261220154047564](../study-note/pic/0415.png)

【<font color=red>GPT模型的目标</font>】

- GPT模型的目标：将这些嵌入转换成文本，使最后一行代表模型应该生成的单词；

### 【4.6.2】GPT模型架构的实现

#### 【GPT模型架构类-test0406_p107_gpt_model_module.py】

```python
import torch
import torch.nn as nn
from src.chapter04.test0405_p103_transformer_block_module import TransformerBlock
from src.chapter04.test0402_p90_layer_norm_module import LayerNorm

# GPT模型架构的实现
class DiyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # 词汇表嵌入层，每个词元对应一个行嵌入向量
        self.token_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"]) # shape=(50257, 768)

        # 上下文词元嵌入层（或单句子嵌入层），每个位置对应一个行嵌入向量
        # context_length 表示单样本（或单句子）的词元数，是固定的
        # 若单句子长度超过上下文固定长度，则对句子进行截取，也可以理解为把单句子词元划分为长度固定的多个句子向量或数组，每个元素或每个行向量代表一个词元
        self.position_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"]) # shape=(1024, 768)
        # 随机失活嵌入层或dropout层
        self.dropout_emb = nn.Dropout(cfg["drop_rate"])

        # Transformer块的顺序栈，其层数与cfg指定的层数相同
        # 堆叠 n_layers 个 Transformer块
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        # 层归一化
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # 无偏置的线性输出头，把Transformer的输出投射到分词器的词汇空间，为词汇中的每个词元生成分数
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    # 前向传播
    def forward(self, batch_inputs):
        batch_size, sequence_length = batch_inputs.shape
        # 输入的批量句子，通过词汇表嵌入层转为嵌入向量
        token_embs = self.token_emb(batch_inputs)
        print("batch_inputs", batch_inputs)

        # 计算位置嵌入
        # 生成位置嵌入：torch.arrange()生成整数序列张量 [0, 1, 2, ..., seq_len-1],代表输入序列中每个 token 的位置编号 pos_sequence;
        # 传入pos_sequence，使用位置嵌入层生成 每个序列元素的位置嵌入向量
        # sequence_length 是单句子词元个数，需要小于等于context_length，否则报错
        position_embs = self.position_emb(
            torch.arange(sequence_length, device=batch_inputs.device)
        )
        # pos_embeds 会通过广播机制自动加到 batch 中每个样本上
        x = token_embs + position_embs
        x = self.dropout_emb(x)

        # 执行 n_layers 个 Transformer块(每个Transformer块包括：掩码多头注意力+前馈层)
        x = self.transformer_blocks(x)

        # 最终层归一化，计算注意力分数权重
        x = self.final_norm(x)

        # logits表示下一个词元的非归一化概率
        logits = self.out_head(x)
        return logits
```

【代码说明】

- \__init__方法：
  - 通过 Python 字典 cfg 传递的配置来初始化词元嵌 入层和位置嵌入层。这些嵌入层负责将输入的词元索引转换为稠密向量，并添加位置信息；
  - 接下来，__init__方法会创建一个 TransformerBlock 模块的顺序栈，其层数与 cfg 中 指定的层数相同。
  - Transformer 块之后会应用一个 LayerNorm 层，将 Transformer 块的输出标准 化，以稳定学习过程。
  - 最后，定义一个无偏置的线性输出头，将 Transformer 的输出投射到分词 器的词汇空间，为词汇中的每个词元生成分数（logits）。
- forward方法-前向传播方法：
  - 首先接收一批输入的词元索引；
  - 然后计算它们的嵌入表示；
  - 接着应用位置嵌入，将序列通过一系列 Transformer 块传递，并对最终输出进行归一化处理；
  - <font color=red>最后一步是计算 logits，这些 logits代表了下一个词元的非归一化概率（选择最后一行概率最大的索引对应的词元作为预测的下一个词元）</font>。我们将在 4.7节中把这些 logits转换为词元和文本输出。

<br>

#### 【测试用例-GPT模型架构类】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel

print("\n\n===使用python字典指定小型GPT-2模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

print("\n=== 使用第2章介绍的tiktoken分词器对包含两个文本输入的批次进行分词处理， 以供GPT模型使用")
tokenizer = tiktoken.get_encoding("gpt2")
input_batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"

print("\n=== tiktoken分词器分词结果")
print("tokenizer.encode(txt1) = ", tokenizer.encode(txt1))
print("tokenizer.encode(txt2) = ", tokenizer.encode(txt2))
# tokenizer.encode(txt1) =  [6109, 3626, 6100, 345]
# tokenizer.encode(txt2) =  [6109, 1110, 6622, 257]

input_batch.append(torch.tensor(tokenizer.encode(txt1)))
input_batch.append(torch.tensor(tokenizer.encode(txt2)))
input_batch = torch.stack(input_batch, dim=0)
print("\ninput_batch = ", input_batch)
# input_batch =  tensor([[6109, 3626, 6100,  345],
#         [6109, 1110, 6622,  257]])

print("\n\n===使用GPT模型处理输入词元")
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model_result = diy_gpt_model(input_batch)
print("\ndiy_gpt_model_result.shape = ", diy_gpt_model_result.shape)
print("\nGPT模型处理结果, diy_gpt_model_result = ", diy_gpt_model_result)
# diy_gpt_model_result.shape =  torch.Size([2, 4, 50257])
# diy_gpt_model_result =  tensor([[[ 0.3613,  0.4222, -0.0711,  ...,  0.3483,  0.4661, -0.2838],
#          [-0.1792, -0.5660, -0.9485,  ...,  0.0477,  0.5181, -0.3168],
#          [ 0.7120,  0.0332,  0.1085,  ...,  0.1018, -0.4327, -0.2553],
#          [-1.0076,  0.3418, -0.1190,  ...,  0.7195,  0.4023,  0.0532]],
#
#         [[-0.2564,  0.0900,  0.0335,  ...,  0.2659,  0.4454, -0.6806],
#          [ 0.1230,  0.3653, -0.2074,  ...,  0.7705,  0.2710,  0.2246],
#          [ 1.0558,  1.0318, -0.2800,  ...,  0.6936,  0.3205, -0.3178],
#          [-0.1565,  0.3926,  0.3288,  ...,  1.2630, -0.1858,  0.0388]]],
#        grad_fn=<UnsafeViewBackward0>)

```

#### 【粗略估算模型架构及其规模】

通过 <font color=red>numel()（“number of elements”的缩写）方法</font> 可以统计模型参数张量的总参数量：

```python
print("\n\n===统计DiyGPT模型参数张量的总参数量")
total_params = sum(p.numel() for p in diy_gpt_model.parameters())
print(f"总参数量={total_params:,}")
# 总参数量=163,009,536

print("\n\n===计算GPTModel中1.63亿个参数的内存大小")
# 假设每个参数占用4个字节
total_size_bytes = total_params * 4
total_size_mb = total_size_bytes / (1024 * 1024)
print(f"模型所需内存大小={total_size_mb:.2f} MB")
# 模型所需内存大小=621.83 MB
```

### 【4.6.3】权重共享

前面我们提到要初始化一个参数量为 1.24 亿的 GPT 模型，那为什么上面代码实际输出的参数量是 1.63 亿呢？

- <font color=red>原因在于原始 GPT-2 架构中使用了一个叫作权重共享（weight tying）的概念 </font>。也就是说，原 始 GPT-2 架构是将词元嵌入层作为输出层重复使用的。

```python
print("\n========== 权重共享 ==========")
# 让我们来看看前面通过 GPTModel 在模型上初始化的词元嵌入层和线性输出层的形状
print("Token embedding layer shape:", diy_gpt_model.token_emb.weight.shape)
print("Output layer shape:", diy_gpt_model.out_head.weight.shape)
# Token embedding layer shape: torch.Size([50257, 768])
# Output layer shape: torch.Size([50257, 768])

# 根据权重共享的概念，我们需要从总的 GPT-2 模型参数计数中减去输出层的参数量：
# numel()（“number of elements”的缩写）
total_params_gpt2 = (
 total_params - sum(p.numel()  for p in diy_gpt_model.out_head.parameters())
)
print(f"Number of trainable parameters", f"considering weight tying: {total_params_gpt2:,}")
# Number of trainable parameters considering weight tying: 124,412,160
# 现在模型只有 1.24 亿个参数，与 GPT-2 模型的原始大小相当。
```

#### 【小结】

- 权重共享可以减少模型的总体内存占用和计算复杂度。不过，根据我的经验，使用单独的词 元嵌入层和输出层可以获得更好的训练效果和模型性能。因此，我们在 GPTModel 实现中使用了 单独的层。这一点在现代大语言模型中同样适用。<font color=red>不过，我们将在第 6 章中再次回顾并实现权重 共享的概念，到时会加载来自 OpenAI 的预训练权重 </font>。
- 我们已经实现了 GPTModel 架构，并看到它输出了形状为[batch_size, num_tokens, vocab_size]的数值张量。接下来，我们将编写代码，将这些输出张量转换为文本。

<br>

---

## 【4.7】生成文本

### 【4.7.1】大模型逐步生成文本的过程

 4-16 展示了 GPT 模型如何根据输入上下文（比如“Hello, I am”）逐步生成文本的过程。

![image-20261220195209987](../study-note/pic/0416.png)

### 【4.7.2】大模型把输出张量转为生成文本的过程

GPT 模型将输出张量转化为生成文本的过程涉及多个步骤，如图 4-17 所示。<font color=red>这些步骤包括 解码输出张量、根据概率分布选择词元，以及将这些词元转换为人类可读的文本 </font>。

![image-20261220195423536](../study-note/pic/0417.png)

【图片说明】

- <font color=red>注意第3步：</font> 提取最后一个向量（最后一行），它对应于GPT模型应该生成的下一个词元； 
- 图 4-17 中展示的下一词元生成过程说明了 GPT 模型如何在给定输入的情况下生成下一个词 元。
- 在每一步中，模型输出一个矩阵，其中的向量表示有可能的下一个词元。
- 将与下一个词元对 应的向量提取出来，并通过 softmax 函数转换为概率分布。
- <font color=red>在包含这些概率分数的向量中，找到 最高值的索引，这个索引对应于词元 ID（这就是我们要预测的下一个词元）</font>。
- <font color=red>然后将这个词元 ID 解码为文本，生成序列中的下一个 词元</font>。
- 最后，将这个词元附加到之前的输入中，形成新的输入序列，供下一次迭代使用。
- 小结：这个逐 步的过程使得模型能够按顺序生成文本，从最初的输入上下文中构建连贯的短语和句子。

<font color=red>在实际操作中，我们会多次重复这一过程（参见图 4-16），直到生成预定数量的词元</font>。

在代 码中，可以按照代码清单 4-8 所示的步骤实现文本生成过程。

<br>

### 【4.7.3】GPT模型生成文本代码实现

#### 【GPT模型中用于生成文本的函数】

【test0406_p112_gpt_model_generate_text_module.py】

```python
import torch

# 生成文本（index_array是当前文本的索引数组，形状为(batch, n_tokens)）
# gpt_model:已经训练好(或初始化好)的 GPT 模型
# index_array:当前文本对应的词元 id 张量,形状为 (batch, n_tokens); 如shape=(2,4)
# max_new_tokens:要生成多少个新词元; 如 max_new_tokens=6
# context_size:模型支持的最大上下文长度; 如 context_size=1024=1k 
def generate_text_simple(gpt_model, index_array, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        # 模型一次只能处理有限长度的输入。如果当前文本比 context_size 长,就只保留最后 context_size 个词元。
        # 第一个 `:`：所有行全部保留;
        # 第二个 `-context_size:`：在列维度上取：从倒数第 `context_size` 列开始，一直到最后一列。
        #   如果 `context_size = 5`，那就是取每一行的最后 5 列。
        # 总结： 取出 `index_array` 每一行末尾的 `context_size` 个元素，赋值给 `sub_input_index_array`
        sub_input_index_array = index_array[:, -context_size:] # shape=(batch, context_size)

        # torch.no_grad() 表示不计算梯度,因为这里只是推理,不是训练,可以省内存、提速。
        # 输出 logits 的形状是 (batch, context_size, vocab_size)=(2,1024,50276),即输入中每个位置对下一个词元的打分(覆盖整个词表)。
        # logits表示词汇表每个token对上下文向量（原始输入，或原始输入+预测的第1个词元，或原始输入+预测的第1个词元+第2个词元+..）的注意力分数；后面通常再过 softmax 转为概率，用来选择词汇表中概率最大的词元作为预测的下一个 token。
        with torch.no_grad():
            logits = gpt_model(sub_input_index_array)

        # 这行代码的作用是：取出序列中最后一个位置的输出，通常出现在语言模型（如 GPT、LLaMA等）生成下一个 token 的时候。
        # 各部分含义 logits 的原始形状通常是(batch_size, seq_len, vocab_size)：
        # 第 0 维:：保留所有 batch
        # 第 1 维 - 1：只取序列的最后一个位置
        # 第 2 维:：保留词表上的所有 logit
        # 执行后形状变为(batch_size, vocab_size)。
        logits = logits[:, -1, :]

        # 执行softmax归一化： 使用softmax函数把logits转为概率分布
        probability_distribution = torch.softmax(logits, dim=-1)

        # 选概率最大的词元(贪心解码)： 确定最大概率的位置，该位置就是预测的下一个词元id
        # 取概率最高的词元 id,keepdim=True 使形状保持为 (batch, 1),方便后面拼接。
        index_next = torch.argmax(probability_distribution, dim=-1, keepdim=True)
        # 把计算出的下一个词元的索引（词元id）追加到索引数组中，index_array会变为(batch, n_tokens+1)
        index_array = torch.cat((index_array, index_next), dim=1)
    return index_array

```

【代码解说】

- https://blog.csdn.net/PacosonSWJTU/article/details/172794027?spm=1011.2415.3001.5331
- generate_text_simple方法，我们使用 softmax 函数将 logits 转换为概率分布， 并通过 torch.argmax 确定最大值的位置，<font color=red>这一过程被称为贪心解码</font>。
  - 关于贪心解码介绍，参见 [GPT模型中的贪心解码](https://blog.csdn.net/PacosonSWJTU/article/details/173083482)

图 4-18 进一步展示了如何通过 generate_text_simple 函数逐步生成一个词元 ID 并将其 附加到上下文中的过程。（每次迭代的词元 ID 生成过程已在图 4-17 中详细描述。）我们通过迭代 的方式生成了词元 ID。

![image-20261220211625146](../study-note/pic/0418.png)

#### 【测试用例-生成文本函数】

【test0406_p112_gpt_model_generate_text_module_main.py】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter04.test0406_p112_gpt_model_generate_text_module import generate_text_simple

print("\n\n===使用python字典指定小型GPT-2模型的配置")
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

# 测试案例-使用generate_text_simple生成文本（生成下一个词元）
start_context = "Hello, I am"

print("\n=== 使用第2章介绍的tiktoken分词器对包含两个文本输入的批次进行分词处理， 以供GPT模型使用")
tokenizer = tiktoken.get_encoding("gpt2")
encoded_token_ids = tokenizer.encode(start_context)
print("编码后的词元id = ", encoded_token_ids)
# 编码后的词元id =  [15496, 11, 314, 716]

# 添加batch维度
encoded_tensor = torch.tensor(encoded_token_ids).unsqueeze(0)
print("编码后的张量形状，encoded_tensor.shape = ", encoded_tensor.shape)
# encoded_tensor.shape =  torch.Size([1, 4])
print("encoded_tensor = ", encoded_tensor)
# encoded_tensor =  tensor([[15496,    11,   314,   716]])

print("\n\n===使用GPT模型处理输入词元")
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
# 模型设置为 .eval()模式， 这将禁用诸如 dropout 等只在训练期间使用的随机组件。
diy_gpt_model.eval() # 关闭 dropout

# 对编码后的输入张量使用 generate_text_simple 函数
next_token_predict_result = generate_text_simple(
    gpt_model=diy_gpt_model,
    index_array=encoded_tensor,
    max_new_tokens=6,
    context_size=GPT_CONFIG_124M["context_length"]
)
print("next_token_predict_result = ", next_token_predict_result)
print("next_token_predict_result.shape = ", next_token_predict_result.shape) # shape=(1,10)
# next_token_predict_result =  tensor([[15496,    11,   314,   716, 27018, 24086, 47843, 30961, 42348,  7267]])
# next_token_predict_result.shape =  torch.Size([1, 10])

# 使用分词器的解码方法.decode()把id转为文本
decoded_text = tokenizer.decode(next_token_predict_result.squeeze(0).tolist())
print("解密后的文本， decoded_text = ", decoded_text)
# decoded_text =  Hello, I am Featureiman Byeswickattribute argue
```

【代码解说】

- <font color=red>可以看到，模型生成了无意义的内容，完全不像连贯的文本“Hello, I am a model ready to help.” 发生了什么 </font>？模型不能生成连贯文本的原因是我们还没有对其进行训练。到目前为止，我们只是 实现了 GPT 架构，并用初始随机权重初始化了 GPT 模型实例。

<br>

### 【补充】关于GPT生成文本函数的步骤剖析

```python
# 生成文本（index_array是当前文本的索引数组，形状为(batch, n_tokens)）
# gpt_model:已经训练好(或初始化好)的 GPT 模型
# index_array:当前文本对应的词元 id 张量,形状为 (batch, n_tokens)
# max_new_tokens:要生成多少个新词元
# context_size:模型支持的最大上下文长度
def generate_text_simple(gpt_model, index_array, max_new_tokens, context_size):
    for i in range(max_new_tokens):

        print(f"\n========== 第{i}次计算下一个词元")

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
```

#### 【预测第1个词元】

```python
# logits.shape =  torch.Size([1, 50257])
#   执行softmax归一化后, probability_distribution =  tensor([[2.1873e-05, 1.5924e-05, 4.5939e-05,  ..., 1.3786e-05, 1.0276e-05,
#          2.3296e-05]])
#   index_next =  tensor([[7267]])
#   index_array =  tensor([[15496,    11,   314,   716, 27018, 24086, 47843, 30961, 42348,  7267]])
```



---

# 【5】在无标签数据上进行预训练

构建大模型的3个主要阶段，本章主要关注第2个阶段：预训练大模型。

![image-20261223201422912](../study-note/pic/0501.png)

## 【5.1】评估文本生成模型 

图 5-2 展示了本章节涵盖的 主题，并突出显示了上述 3 个步骤：

- 回顾文本生成；
- 讨论基本模型评估技术；
- 计算训练集损失和验证集损失；

![image-20261223201718126](../study-note/pic/0502.png)

### 【5.1.1】使用GPT来生成文本

图 5-3 展示了<font color=red>使用 GPT 模型的三步文本生成过程</font>：

- 首先，分词器将输入文本转换为一系列词 元 ID（参见第 2 章）；
- 然后，模型接收这些词元 ID 并生成相应的 logits，<font color=red>这些 logits（未归一化分数，或原始分数） 是表示词汇 表中每个词元的概率分布的向量（参见第 4 章）</font>；
  - <font color=red>即 logits表示 词汇表每个词元对前文的注意力分数或原始分数；GPT模型把分数最大的词元作为前文的下一个预测词元（贪心解码），并把预测词元追加到前文末尾作为下一次预测的前文，以此迭代直到预测足够数量的词元；</font>

- 最后，这些 logits 被转换回词元 ID，分词器会 将其解码为人类可读的文本，这样就完成了从文本输入到文本输出的循环。

![image-20261223202014044](../study-note/pic/0503.png)

#### 【代码实现-用于文本到词元ID转换的工具函数-test0501_p119_text_to_token_transfer_util_module.py】

```python
import torch

# 文本到词元id转换的工具函数
def text_to_tokens_ids(text, tokenizer):
    # 编码，词元化
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    # 使用 .unsqueeze(0) 添加batch维度（新增维度）如 shape=[1,2,3] => [[1,2,3]]
    encoded_tensor = torch.tensor(encoded)
    print("encoded_tensor = ", encoded_tensor)
    unsqueeze_encoded_tensor = encoded_tensor.unsqueeze(0)
    print("after .unsqueeze(0), unsqueeze_encoded_tensor = ", unsqueeze_encoded_tensor)
    return unsqueeze_encoded_tensor

# encoded_tensor =  tensor([6109, 3626, 6100,  345])
# after .unsqueeze(0), unsqueeze_encoded_tensor =  tensor([[6109, 3626, 6100,  345]])

# 词元id到文本转换的工具函数
def token_ids_to_text(token_ids, tokenizer):
    # 移除batch维度（删除维度） 如 shape=[[1,2,3]] => [1,2,3]
    print("token_ids = ", token_ids)
    flat = token_ids.squeeze(0)
    print("after token_ids.squeeze(0), flat = ", flat)
    # tensor.tolist() 的作用是把 PyTorch 张量转换成普通的 Python 列表。
    # 可以理解为"拆掉张量的外壳，只留下里面的数字"。张量有几个维度，列表就嵌套几层。
    print("flat.tolist() = ", flat.tolist())
    return tokenizer.decode(flat.tolist())

# token_ids =  tensor([16657,   339, 42826])
# after token_ids.squeeze(0), flat =  tensor([16657,   339, 42826])
# flat.tolist() =  [16657, 339, 42826]

# 预测的文本，predict_text =   Armed heNetflix

# token_ids =  tensor([3626, 6100,  345])
# after token_ids.squeeze(0), flat =  tensor([3626, 6100,  345])
# flat.tolist() =  [3626, 6100, 345]
```

补充-unsqueeze示例：

```python
encoded = [15496, 11, 995]        # 假设是 "Hello, world" 的 token ID

t = torch.tensor(encoded)
print(t)         # tensor([15496,    11,   995])
print(t.shape)   # torch.Size([3])

encoded_tensor = t.unsqueeze(0)
print(encoded_tensor)         # tensor([[15496,    11,   995]])
print(encoded_tensor.shape)   # torch.Size([1, 3])
```

pytorch#unsqueeze() 与 pytorch#squeeze() ，参见： [pytorch.unsqueeze(0)解缩与squeeze压缩](https://blog.csdn.net/PacosonSWJTU/article/details/172949678)

pytorch.tensor.tolist()方法-方法名全小写： [pytorch.tensor.tolist()方法-方法名全小写](https://blog.csdn.net/PacosonSWJTU/article/details/173128824)

<br>

#### 【测试用例-test0501_p119_text_to_token_transfer_util_module_main.py】

```python
import torch
import tiktoken
from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter04.test0406_p112_gpt_model_generate_text_module import generate_text_simple
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import text_to_tokens_ids, token_ids_to_text

# 文本到词元id转换的工具函数-测试案例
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

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
gpt_model = DiyGPTModel(GPT_CONFIG_124M)
gpt_model.eval()

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")
# 使用文本到词元id转换的工具函数，生成文本
start_context = "Every effort moves you"
init_token_ids = text_to_tokens_ids(start_context, tokenizer)
# 根据输入的前文词元id列表预测下一个词元，以实现文本生成
token_ids = generate_text_simple(
    gpt_model=gpt_model,
    index_array=init_token_ids,
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"]
)
print("init_token_ids = ", init_token_ids)  # tensor([[6109, 3626, 6100,  345]])
print("token_ids = ", token_ids) 
# token_ids =  tensor([[ 6109,  3626,  6100,   345, 34245,  5139,  2492, 25405, 17434, 17853,
#           5308,  3398, 13174, 43071]])
print("词元转换为文本工具函数结果 = ", token_ids_to_text(token_ids, tokenizer))
# 词元转换为文本工具函数结果 =  Every effort moves you rentingetic wasnم refres RexMeCHicular stren
```

【代码说明】

- 显然，由于尚未经过训练，模型还无法生成连贯的文本。<font color=red>要定义什么是“连贯”或“高质量”的 文本，必须采用一种数值方法来评估生成的内容</font>。这种方法使得我们能够在整个训练过程中监测 和增强模型的性能。 


- <font color=red>接下来，我们将计算生成的输出结果的损失函数大小</font>。这个损失值将作为训练进展和成功的 衡量标准。

<br>

### 【5.1.2】计算文本生成损失

接下来，让我们探讨在训练过程中 <font color=red>通过计算文本生成损失 </font> 来对生成的文本质量进行数值评估 的技术。

- 图 5-4 通过一个 5 步过程展示了从输入文本到大语言模型生成文本的整体流程。

![image-20261223203657004](../study-note/pic/0504.png)

图 5-4 概述了文本生成过程。为了简化展示，图 5-4 仅显示了一个文本示例（"every effort moves"）。图5-4的文本生成步骤的代码实现如下。

【文本生成步骤实现-test0501_p120_text_generate_process_main.py】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import token_ids_to_text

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

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model.eval()

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 文本生成过程-测试案例
inputs = torch.tensor(
    [
        [16833, 3626, 6100],  # every effort moves
        [40, 1107, 588]  # I really like
    ]
)
# 与输入匹配，targets是我们期待生成的词元id
expect_targets = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1：为2个输入示例计算logits向量（logits表示非归一化分数或原始分数，由词汇表每个token与上下文向量计算得到每个token的注意力分数）
with torch.no_grad():
    logits = diy_gpt_model(inputs)
# 步骤2： 计算每个词元对上下文向量的注意力分数概率
probability_score = torch.softmax(logits, dim=-1)
print("probability_score.shape = ", probability_score.shape)
print("probability_score = ", probability_score)
# probability_score.shape =  torch.Size([2, 3, 50257])
# probability_score =  tensor(
# [
#   [
#       [1.8849e-05, 1.5172e-05, 1.1687e-05,  ..., 2.2409e-05, 6.9776e-06, 1.8776e-05],
#          [9.1569e-06, 1.0062e-05, 7.8786e-06,  ..., 2.9090e-05, 6.0103e-06, 1.3571e-05],
#          [2.9877e-05, 8.8507e-06, 1.5741e-05,  ..., 3.5456e-05, 1.4094e-05, 1.3526e-05]
#   ],
#   [
#        [1.2561e-05, 2.0537e-05, 1.4332e-05,  ..., 1.0389e-05, 3.4784e-05, 1.4239e-05],
#        [7.2731e-06, 1.7864e-05, 1.0565e-05,  ..., 2.1206e-05, 1.1390e-05, 1.5559e-05],
#        [2.9496e-05, 3.3605e-05, 4.1029e-05,  ..., 6.5249e-06, 5.8203e-05, 1.3698e-05]
#    ]
#])

# 步骤3+步骤4： 使用argmax函数计算概率值最高的索引位置(索引位置就是token的id)
token_ids = torch.argmax(probability_score, dim=-1, keepdim=True)
print("token_ids = ", token_ids)
print("token_ids.shape = ", token_ids.shape)
# token_ids =  tensor(
# [
#   [
#       [16657],
#       [  339],
#       [42826]
#    ],
#    [
#       [49906],
#       [29669],
#       [41751]
#    ]
#])
# token_ids.shape =  torch.Size([2, 3, 1])

# 步骤5：把词元id转换回文本
predict_token_ids = token_ids[0].flatten()
predict_text = token_ids_to_text(predict_token_ids, tokenizer)
print("predict_token_ids = ", predict_token_ids)
print("预测的文本，predict_text = ", predict_text)
expect_target_text = token_ids_to_text(expect_targets[0], tokenizer)
print("期待的文本， expect_target_text = ", expect_target_text)
# predict_token_ids =  tensor([16657,   339, 42826])
# 预测的文本，predict_text =   Armed heNetflix
# 期待的文本， expect_target_text =   effort moves you

# ============ 打印logits张量与 expect_targets 张量的形状(logits有3个维度：批处理大小，词元数量，词汇表大小)
# expect_targets 张量有2个维度： 批处理大小与词元数量
print("logits = ", logits) # logits指词汇表每个词元对上下文向量(输入句子)的注意力分数
print("logits.shape = ", logits.shape)
print("expect_targets.shape = ", expect_targets.shape)
# logits =  tensor(
# [
#   [
#       [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#       [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#       [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217]
#   ],
#   [
#       [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#       [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#       [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#    ]
# ])
# logits.shape =  torch.Size([2, 3, 50257])
# expect_targets.shape =  torch.Size([2, 3]) 
# expect_token_ids =  tensor([[ 3626,  6100,   345],
#         [ 1107,   588, 11311]])

# 在批处理维度上把logits的维度进行展平（logits的3个维度转为2个维度，targets的2个维度转为1个维度）
logits_flat_predict = logits.flatten(0, 1)
targets_flat = expect_targets.flat
print("logits_flat_predict.shape = ", logits_flat_predict.shape)
print(" after logits.flatten(0, 1)， logits_flat_predict = ", logits_flat_predict)
print("targets_flat = ", targets_flat)
# logits_flat_predict.shape =  torch.Size([6, 50257])
# after logits.flatten(0, 1)， logits_flat_predict =  tensor([[ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#         [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#         [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217],
#         [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#         [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#         [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]])

# targets_flat =  tensor([ 3626,  6100,   345,  1107,   588, 11311])
```

【代码说明】

- pytorch.flatten() 参见： [pytorch.flatten()函数](https://blog.csdn.net/PacosonSWJTU/article/details/172949660?spm=1011.2415.3001.5331)
- 我们发现这些输出词元与我们希望模型生成的目标词元非常不同；<font color=red>模型生成的随机文本与目标文本不同的原因是它尚未经过训练</font>。

#### 【5.1.2.1】基于损失指标评估模型生成文本的性能

<font color=red>我们希望通过损失指标（参见图 5-5）来量化评估模型生成的文本的性能</font>。这不仅有 助于衡量生成的文本的质量，同时也是实现训练函数的一个构建块，我们将使用它来更新模型的 权重，从而改善生成的文本。

![image-20261223220250507](../study-note/pic/0505.png)

<font color=red>如图 5-5 所示，文本评估过程的一部分是衡量生成词元与正确预测（期望目标）之间的偏差程度</font>。 我们稍后实现的训练函数将使用这些信息来调整模型权重，以生成更接近（或理想情况下更匹配） 目标文本的文本。

<br>

<font color=red>模型训练的目标：</font> 增大与正确目标词元 ID 对应的索引位置的 softmax 概率，如图 5-6 所示。 这个 softmax 概率也将用于我们接下来要实现的评估指标中，以量化评估模型生成的输出：正确 位置的概率越高，效果越好。

![image-20261223220501875](../study-note/pic/0506.png)

对于两个输入文本中的每一个，可以使用以下代码打印与期望目标词元对应的初始<font color=red>softmax概率分数</font>。

【test0501_p123_text_generate_process_main.py】

```python
# 与输入匹配，targets是我们期待生成的词元id
expect_targets = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

print("===== 打印与期望目标词元对应的初始 softmax 概率 分数 ===== ")
text_idx = 0
target_probas_1 = probability_score[text_idx, [0, 1, 2], expect_targets[text_idx]]
print("Text 1:", target_probas_1)

text_idx = 1
target_probas_2 = probability_score[text_idx, [0, 1, 2], expect_targets[text_idx]]
print("Text 2:", target_probas_2)

# Text 1: tensor([7.4541e-05, 3.1061e-05, 1.1563e-05])
# Text 2: tensor([1.0337e-05, 5.6776e-05, 4.7559e-06])

# ========== 关键点是后两个索引是一一配对的，而不是两两组合。假设 expect_targets[0] = [3626, 6100, 345]，那么：
# probability_score[0, [0, 1, 2], [3626, 6100, 345]]
# 等价于：
# [
#     probability_score[0, 0, 3626],  # 位置0上，token 3626 的概率
#     probability_score[0, 1, 6100],   # 位置1上，token 6100 的概率
#     probability_score[0, 2, 345],  # 位置2上，token 345 的概率
# ]
# 结果是一个形状为 (3,) 的一维张量，而不是 (3, 3)。
```

【代码说明】

- **批量按索引取值**参见：[批量按索引取值](https://blog.csdn.net/PacosonSWJTU/article/details/172975277)
- <font color=red>训练大语言模型的目标是最大化正确词元的可能性，这涉及增大其相对于其他词元的概率 </font>。通过 这种方式，可以确保大语言模型始终选择目标词元（实质上是句子中的下一个单词）作为它生成 的下一个词元。

#### 【补充-反向传播】

- <font color=red>如何最大化与目标词元对应的 softmax概率值呢？</font> 大致思路是，更新模型权重，以便模型 为我们想要生成的相应词元 ID 输出更高的值。
- <font color=red>权重更新是通过一种称为反向传播的过程完成的</font>，这是训练深度神经网络的标准技术； 
  - <font color=red>反向传播需要一个损失函数，它会计算模型的预测输出（在这里是与目标词元 ID 对应的 概率）与实际期望输出之间的差异</font>。这个损失函数衡量的是模型的预测与期望目标值之间的偏差。

#### 【5.1.2.2】计算损失的步骤

![image-20261224071938311](../study-note/pic/0507.png)

- 步骤1-计算logits：计算词汇表每个词元对上下文向量的注意力分数或相似性分数 ，记为logits;
- 步骤2-计算概率：通过 pytorch.softmax层归一化把相似性分数转为概率分布（每个词元对上下文向量的概率），记为 probability_score；
- <font color=red>步骤3-计算期望目标概率</font>：根据期望词元id(expect_target_ids) 从 probability_score 找出对应期望目标概率，记为 expect_target_probability； 【<font color=red>训练目标就是最大化期望目标概率</font>】
- 步骤4-计算期望目标概率的对数（对数概率,log probability）：通过 pytorch.log() 计算期望目标概率的对数，记为 expect_target_log_probalibity；
- 步骤5-计算对数概率均值：通过 pytorch.mean() 计算对数概率的均值，记为 expect_target_log_probability_mean；
- 步骤6-计算负平均对数概率，即对数概率均值的负值：因为概率小于1，其对数小于0，为负数；为便于计算和理解，对对数概率（或其均值）取负得到正值， 记为 neg_avg_log_probas；（<font color=red>负平均对数概率就是需要计算的损失（即模型生成文本的性能评估指标）</font>）

补充： 计算对数概率的意义（<font color=red> 在数学优化中，使用概率分数的对数比直接处理分数更容易操作。 </font>），详情参见 [GPT模型评估的损失指标-对数概率](https://blog.csdn.net/PacosonSWJTU/article/details/173150433)

补充： pytorch.flatten()函数，参见 [ pytorch.flatten()函数](https://blog.csdn.net/PacosonSWJTU/article/details/172949660)

<br>

##### 【上述6步计算负平均对数概率的代码实现-test0501_p123_manual_compute_cross_entropy.py】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import token_ids_to_text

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

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model.eval()

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 文本生成过程-测试案例
inputs = torch.tensor(
    [
        [16833, 3626, 6100],  # every effort moves
        [40, 1107, 588]  # I really like
    ]
)
# 与输入匹配，targets是我们期待生成的词元id
expect_target_ids = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1-计算logits：计算词汇表每个词元对上下文向量的注意力分数或相似性分数 ，记为logits
with torch.no_grad():
    logits = diy_gpt_model(inputs)

# 步骤2-计算概率：通过 pytorch.softmax层归一化把相似性分数转为概率分布（每个词元对上下文向量的概率），记为 probability_score
probability_score = torch.softmax(logits, dim=-1)

# 步骤3-计算期望目标概率：根据期望词元id(expect_target_ids) 从 probability_score 找出对应期望目标概率，记为 expect_target_probability
print("probability_score = ", probability_score)
text_idx = 0
expect_target_probas_1 = probability_score[text_idx, [0, 1, 2], expect_target_ids[text_idx]]
print("expect_target_probas_1 = ", expect_target_probas_1)
# expect_target_probas_1 =  tensor([7.4541e-05, 3.1061e-05, 1.1563e-05])

text_idx = 1
expect_target_probas_2 = probability_score[text_idx, [0, 1, 2], expect_target_ids[text_idx]]
print("expect_target_probas_2 = ", expect_target_probas_2)
# expect_target_probas_2 = tensor([1.0337e-05, 5.6776e-05, 4.7559e-06])

# 步骤4-计算期望目标概率的对数（对数概率,log probability）：通过 pytorch.log() 计算期望目标概率的对数，记为 expect_target_log_probalibity；
expect_log_probas = torch.log(torch.cat((expect_target_probas_1, expect_target_probas_2)))
print("expect_log_probas = ", expect_log_probas)
# expect_log_probas =  tensor([ -9.5042, -10.3796, -11.3677, -11.4798,  -9.7764, -12.2561])

# 步骤5-计算对数概率均值：通过 pytorch.mean() 计算对数概率的均值，记为 expect_target_log_probability_mean；
expect_target_log_probability_mean = torch.mean(expect_log_probas)
print("expect_target_log_probability_mean = ", expect_target_log_probability_mean)
# expect_target_log_probability_mean =  tensor(-10.7940)

# 步骤6-计算负平均对数概率，即对数概率均值的负值：因为概率小于1，其对数小于0，为负数；为便于计算和理解，对对数概率（或其均值）取负得到正值，
# 记为 neg_avg_log_probas；负平均对数概率就是需要计算的损失（即模型生成文本的性能评估指标）
neg_avg_log_probas = expect_target_log_probability_mean * -1
print("neg_avg_log_probas = ", neg_avg_log_probas)
# neg_avg_log_probas =  tensor(10.7940)
```

【代码解说】

- <font color=red>neg_avg_log_probas-负平均对数概率，就是需要计算的损失（即模型生成文本的性能评估指标）</font>，上述是通过手工来一步步计算的；
- 计算负平均对数概率：有更简单的方法，即使用 <font color=red>torch.nn.functional.cross_entropy函数</font> 来计算，即计算交叉熵损失；如下。

<br>

#### 【5.1.2.3】我们的目标

<font color=red>我们的目标</font>： 通过在训练过程中更新模型的权重，使平均对数概率尽可能接近 0。然而，在深度 学习中，通常的做法不是将平均对数概率升至 0，<font color=red>而是将负平均对数概率降至 0； 因为平均对数概率降至0，等价于概率分数升至1（或接近1）</font>。

#### 【5.1.2.4】交叉熵损失

在深度学习中，将  对数概率均值 这个负值转换为 负平均对数概率(正值)  的过程称为 <font color=red>交叉熵损失</font>。PyTorch 在这里派上了用场，因为它有一个内置的 cross_entropy 函数，该函数 可以为我们处理图 5-7 中的所有步骤。

<font color=red>交叉熵损失定义：</font> 

- 在机器学习和深度学习中，<font color=red>交叉熵损失是一种常用的度量方式，用于衡量两个概率分布 之间的差异——通常是标签（在这里是数据集中的词元）的真实分布和模型生成的预测分布 （例如，由大语言模型生成的词元概率）之间的差异</font>。
- 在机器学习的背景下，特别是在像 PyTorch 这样的框架中，交叉熵函数可以对离散的结 果进行度量，类似于给定模型生成的词元概率时目标词元的负平均对数概率。因此，<font color=red>在实践 中，“交叉熵”和“负平均对数概率”这两个术语是相关的，且经常可以互换使用</font>。

【使用 torch.nn.functional.cross_entropy计算交叉熵损失-test0501_p125_pytorch_compute_cross_entropy_main.py】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel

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

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
diy_gpt_model.eval()

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 文本生成过程-测试案例
inputs = torch.tensor(
    [
        [16833, 3626, 6100],  # every effort moves
        [40, 1107, 588]  # I really like
    ]
)
# 与输入匹配，targets是我们期待生成的词元id
expect_token_ids = torch.tensor(
    [
        [3626, 6100, 345],  # effort moves you
        [1107, 588, 11311]  # really like chocolate
    ]
)

# 步骤1：为2个输入示例计算logits向量
# logits： 表示非归一化分数或原始分数，由词汇表每个token与上下文向量计算得到每个token对上下文向量的注意力分数或相似性；
with torch.no_grad():
    logits = diy_gpt_model(inputs)

# 打印logits张量与 expect_text 张量的形状(logits有3个维度：批处理大小，词元数量，词汇表大小)
# expect_token_ids 张量有2个维度： 批处理大小与词元数量
print("flatten()之前，logits = ", logits)
print("flatten()之前，logits.shape = ", logits.shape)
print("----------------------------------------")
print("flatten()之前，expect_token_ids.shape = ", expect_token_ids.shape)
print("flatten()之前，expect_token_ids = ", expect_token_ids)
# flatten()之前，logits =  tensor(
# [
#   [
#       [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#       [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#       [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217]
#    ],
#    [
#       [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#       [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#       [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#    ]
#])
# flatten()之前，logits.shape =  torch.Size([2, 3, 50257])
# ----------------------------------------
# flatten()之前，expect_token_ids.shape =  torch.Size([2, 3])
# flatten()之前，expect_token_ids =  tensor(
# [
#   [ 3626,  6100,   345],
#   [ 1107,   588, 11311]
#])

print("\n===== 在批处理维度上把logits的维度进行展平 =====")
# logits.flatten(0, 1)：把第 0 维到第 1 维合并成一维，词表维保持不变。
# (batch_size, seq_len, vocab_size) → (batch_size × seq_len, vocab_size)
logits_flat_predict = logits.flatten(0, 1)
print("logits_flat_predict.shape = ", logits_flat_predict.shape)
print(" after logits.flatten(0, 1)， logits_flat_predict = ", logits_flat_predict)
# logits_flat_predict.shape =  torch.Size([6, 50257])
# after logits.flatten(0, 1)， logits_flat_predict =  tensor(
# [
#   [ 0.1113, -0.1057, -0.3666,  ...,  0.2843, -0.8824,  0.1074],
#   [-0.6109, -0.5167, -0.7613,  ...,  0.5450, -1.0319, -0.2175],
#   [ 0.5707, -0.6459, -0.0701,  ...,  0.7419, -0.1806, -0.2217],
#   [-0.2968,  0.1949, -0.1649,  ..., -0.4867,  0.7218, -0.1714],
#   [-0.8375,  0.0612, -0.4641,  ...,  0.2327, -0.3889, -0.0770],
#   [ 0.5614,  0.6919,  0.8915,  ..., -0.9472,  1.2411, -0.2056]
#])

# expect_target_token_ids 的2个维度转为1个维度
# expect_token_ids.flatten()：不带参数，把所有维度压成一维。(batch_size, seq_len) → (batch_size × seq_len,)
flat_expect_target_token_ids = expect_token_ids.flatten()
print("flat_expect_target_token_ids.shape = ", flat_expect_target_token_ids.shape)
print("flat_expect_target_token_ids = ", flat_expect_target_token_ids)
# flat_expect_target_token_ids.shape =  torch.Size([6])
# flat_expect_target_token_ids =  tensor([ 3626,  6100,   345,  1107,   588, 11311])

print("\n=== 使用torch.cross_entropy函数计算交叉熵损失")
cross_entropy_loss = torch.nn.functional.cross_entropy(logits_flat_predict, flat_expect_target_token_ids)
print("交叉熵损失, cross_entropy_loss = ", cross_entropy_loss)
# 交叉熵损失, cross_entropy_loss =  tensor(10.7940)

```

<br>

#### 【5.1.2.5】困惑度介绍

<font color=red>困惑度通常与交叉熵损失一起用来评估模型在诸如语言建模等任务中的性能。</font> 它可以提 供一种更易解释的方式来理解模型在预测序列中的下一个词元时的不确定性。

- 困惑度可以衡量模型预测的概率分布与数据集中实际词汇分布的匹配程度。与损失类 似，较低的困惑度表明模型的预测更接近实际分布。 
- 困惑度可以通过 perplexity = torch.exp(loss)计算得出，在先前计算的损失上应 用该公式会得到 tensor(48725.8203)。 
- <font color=red>困惑度通常被认为比原始损失值更易于解释</font>，因为它表示模型在每一步中对于有效词汇 量的不确定性。在给定的示例中，这意味着模型不确定在词汇表的 48 725 个词元中应该生成 哪个来作为下一个词元。

<br>

---

### 【5.1.3】计算训练集和验证集的损失

<font color=red>首先，需要准备用于训练大语言模型的训练数据集和验证数据集。</font>  然后，如图 5-8 的突出显 示部分所示，我们将计算训练集和验证集的交叉熵，这是模型训练过程中的重要组成部分。

![image-20261227171646825](../study-note/pic/0508.png)

为了计算训练数据集和验证数据集上的损失，<font color=red>我们使用了一个非常小的文本数据集，即 Edith Wharton 的短篇小说 The Verdict（第 2 章中使用过）</font>。

使用如此小的数据集，即使没有高端的 GPU，也可以在几分 钟内在标准笔记本电脑上执行代码示例，这将有利于教学。

【补充-预训练大语言模型的代价】

- 为了使项目规模更具体，可以考虑训练参数量为 70 亿的 Llama 2 模型，这是一个相对流 行且公开可用的大语言模型。该模型预训练时处理了 2万亿个词元，在昂贵的 A100 GPU上训 练了 184 320 GPU 小时。在撰写本书时，在 AWS 上运行一个 8×A100 云服务器的成本约为每 小时 30 美元。粗略估计，这样一个大语言模型的总训练成本约为 690 000 美元（计算方法为 184 320 小时除以 8，然后乘以 30）。

【加载了短篇小说 The Verdict-test0501_p127_compute_train_test_loss_module_main.py】

```python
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
```

<br>

#### 【5.1.3.1】 加载划分训练集与验证集 

<font color=red>接下来，我们将数据集分成训练集和验证集</font>，并使用第 2 章中的数据加载器来准备大语言模 型训练所需的批次数据。这个过程在图 5-9 中进行了可视化展示。

![image-20261227182421622](../study-note/pic/0509.png)

【注意】

- <font color=red>为了简化操作并提高效率，我们使用以大小相似的块呈现的训练数据来训练模型。</font> 然而，在实践中，使用不同长度的输入来训练大语言模型也是有益的，因为这有助于大语 言模型在使用中更好地概括不同类型的输入。

【代码-test0501_p127_compute_train_test_loss_module_main.py】划分训练集与验证集

```python
# 把数据分为训练集与验证集，并使用第2章的数据加载器来准备大模型训练所需的批次数据
train_ratio = 0.90
split_index = int(train_ratio * len(raw_text))
train_data = raw_text[:split_index]
validate_data = raw_text[split_index:]
print("train_data.__len__() = ", train_data.__len__())
print("validate_data.__len__() = ", validate_data.__len__())
# train_data.__len__() =  18431
# validate_data.__len__() =  2048
```

【代码-利用训练集与验证集创建相应的数据加载器-test0501_p127_compute_train_test_loss_module_main.py】

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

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
```

【代码解说】

- <font color=red>x 表示 输入的词元张量， y表示期望目标的词元张量</font>；
  - 如  x=tensor([[  40,  367, 2885, 1464]]), y=tensor([[ 367, 2885, 1464, 1807]]) 
- 根据上面的代码输出，我们有 9 个训练集批次，其中每个批次包含两个样本，每个样本包含 256 个词元。由于我们仅将 10%的数据用于验证，因此只有一个包含两个输入示例的验证批次。

- 正如预期的那样，输入数据（x）和目标数据（y）具有相同的形状（批次大小×每个批次中的词元数）， 因为 expect_targets(期望目标) 是将输入向后移动一个位置得到的，正如第 2 章中所述。

<br>

#### 【5.1.3.2】计算训练集与验证集损失的函数-compute_loss_batch()

1)实现一个工具函数，用于<font color=red>计算通过训练集加载器和验证集加载器返回的给定批次（单批次）的交叉熵损失</font>。

【test0501_p127_compute_train_test_loss_module.py】

```python
# 计算训练集加载器与验证集加载器返回的给定批次的交叉熵损失函数
# input_batch： 训练集批次
# expect_target_batch： 验证集，期望目标词元
def compute_loss_batch(single_input_batch, single_expect_batch, diy_gpt_model, device):
    # to(device) 可以把输入数据转移到GPU上
    single_input_batch = single_input_batch.to(device)
    single_expect_batch = single_expect_batch.to(device)
    logits = diy_gpt_model(single_input_batch)
    print("logits.shape =", logits.shape)
    print("single_expect_batch.shape =", single_expect_batch.shape)
    # compute_loss_batch(): logits.shape = torch.Size([2, 256, 50257])
    # compute_loss_batch(): single_expect_batch.shape = torch.Size([2, 256])
    # 计算注意力分数logits 与 展开的期望目标词元的交叉熵损失
    # logits.flatten(0, 1).shape() = (512, 50257)
    # single_expect_batch.flatten().shape() = (512, )
    cross_entropy_loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), single_expect_batch.flatten()
    )
    return cross_entropy_loss
```

2)基于compute_loss_batch()实现计算训练集与验证集损失的函数（<font color=red>即计算训练集所有批次与验证集所有批次的交叉熵损失</font>）

```python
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

    # 遍历整个训练集与验证集的所有批次
    for i, (input_batch, expect_target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = compute_loss_batch(input_batch, expect_target_batch, diy_gpt_model, device)
            # 累加每个批次的损失
            total_loss += loss.item()
        else:
            break
    # 计算损失均值          
    return total_loss / num_batches
```

【测试用例-测试compute_loss_loader()】

```python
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
```

【代码解说】

- 由于模型尚未经过训练，因此损失值相对较高。相比之下，如果模型学会按照训练集和验证集中 词元的出现顺序生成下一个词元，那么损失将接近于 0。

 <font color=red>现在我们有了一种衡量生成文本质量的方法，我们将训练大语言模型以减少这种损失，使其 在生成文本方面变得更好</font>，如图 5-10 所示。

![image-20261227195821595](../study-note/pic/0510.png)

<br>

## 【5.2】训练大语言模型 

### 【5.2.1】概述 

 5-11 描述了一个典型的 PyTorch 神经网络训练工作流程，我们将使用它来训练一个大语 言模型。

- <font color=red>它概述了 8 个步骤， </font> 从遍历每个训练轮次开始，处理批次，重置梯度，计算损失和新梯 度，更新权重，最后以监控步骤（包括打印损失、生成文本样本等操作）结束。

![image-20261227201425246](../study-note/pic/0511.png)

### 【5.2.2】大模型训练8个步骤的代码实现

代码参见：  test0502_p133_train_model_module.py

#### 【5.2.2.1】预训练大模型的主函数

【test0502_p133_train_model_module.py】

```python
# 预训练大模型的主函数
# diy_gpt_model 要训练的模型
# train_loader / validate_loader    训练集和验证集加载器，按批次提供数据
# optimizer 优化器（如 AdamW），负责更新权重
# device    在 CPU 还是 GPU 上计算
# num_epochs    把训练集完整学几遍-训练轮次
# eval_frequency    每训练多少步评估一次
# eval_iter 评估时抽取多少个批次来算平均损失
# start_context 生成示例文本时用的开头
# tokenizer 分词器： 文字与 token ID 之间的转换器
def train_model_simple(diy_gpt_model, train_loader, validate_loader, optimizer, device, num_epochs, eval_frequency,
                       eval_iter, start_context, tokenizer):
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
            # 步骤4： 计算当前批次的损失；即前向传播，算出预测有多不准
            loss = compute_loss_batch(input_batch, expect_target_batch, diy_gpt_model, device)
            # 步骤5：反向传播（计算损失梯度），算出每个参数的梯度
            loss.backward()
            # 步骤6： 使用损失梯度更新模型权重；即按梯度调整参数
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            # 步骤7（可选）：打印训练集和验证集损失； 即定期评估：每隔 eval_frequency 步，分别计算训练集和验证集的损失并打印。
            if global_step % eval_frequency == 0:
                # 计算训练集与验证集损失，评估模型性能
                train_loss, validate_loss = evaluate_model(diy_gpt_model, train_loader, validate_loader, device, eval_iter)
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
```

#### 【5.2.2.2】模型评估（打印训练集与验证集损失）

```python
# 这是评估函数：暂停训练，测一下模型当前在训练集和验证集上的损失。它相当于“模拟考试”，只打分，不更新参数。
def evaluate_model(diy_gpt_model, train_loader, validate_loader, device, eval_iter):
    # 切换到评估模式：关闭 dropout。dropout 在训练时会随机丢弃一部分神经元，评估时如果开着，同样的数据每次算出的结果会不一样。
    diy_gpt_model.eval()

    # 关闭梯度跟踪：评估不需要反向传播，不记录梯度可以省内存、提速度。
    with torch.no_grad():
        # compute_loss_loader 从数据加载器里取若干批次，算出平均损失。
        # num_batches=eval_iter 表示只取 eval_iter 个批次来估算，不必跑完整个数据集。
        train_loss = compute_loss_loader(train_loader, diy_gpt_model, device, num_batches=eval_iter)
        validate_loss = compute_loss_loader(validate_loader, diy_gpt_model, device, num_batches=eval_iter)
    # 切回训练模式： 评估完会恢复 dropout，后续训练不受影响。
    diy_gpt_model.train()
    return train_loss, validate_loss
```

#### 【5.2.2.3】生成文本样本用于可视化

生成文本样本用于可视化； 即每轮结束生成一段文本：直观地看模型写得有没有进步。

```python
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
```

【代码解说】

- <font color=red>evaluate_model 函数提供了模型训练进度的数值估计</font>；  对应于图 5-11 中的第(7)步。它会在每次模型更新后打印训练集和验 证集的损失，以便我们可以评估训练是否改善了模型性能。具体而言，evaluate_model 函数在 计算训练集和验证集的损失时会确保模型处于评估模式，同时会禁用梯度跟踪和 Dropou；
- <font color=red>generate_and_print_sample 文本 函数提供了由模型生成的具体文本样本，以评估其在训练期间的能力</font>;
  - 用来跟踪模型在训练过程中是否有所改进。具体而言，generate_and_print_sample 函数 以文本片段（start_context）作为输入，先将其转换为词元 ID，然后将其提供给大语言模型， 最后使用我们之前使用的 generate_text_simple 函数生成一个文本样本；

#### 【5.2.2.4】AdamW优化器 

<font color=red>Adam 优化器是训练深度神经网络的一种常见选择。</font>然而，我们的训练循环中选择了 AdamW 优化器。AdamW 是 Adam 的一个变体，它改进了权重衰减方法，旨在通过对较大的 权重进行惩罚来最小化模型复杂性并防止过拟合。这种调整使得 AdamW 能够实现更有效的 正则化和更好的泛化能力。因此，在大语言模型的训练中经常使用 AdamW。

<br>

#### 【5.2.2.5】验证预训练大模型的主函数 

让我们通过使用之前定义的 AdamW 优化器和 train_model_simple 函数，对一个 GPTModel 实例进行 10 轮的训练，来看看这一切是如何运作的：

【test0502_p133_train_model_module_main.py】

```python
from pathlib import Path

import tiktoken
import torch

from src.chapter02.test0206_p35_dataloader import create_data_loader_v1
from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0502_p133_train_model_module import train_model_simple
from src.utils import BusiIoUtils

# 读取verdict小说
print("\n\n=== 读取verdict小说")
with open(Path(BusiIoUtils.get_root_dir(), "..", "file", "the-verdict.txt")) as f:
    raw_text = f.read()

# 把数据分为训练集与测试集，并使用第2章的数据加载器来准备大模型训练所需的批次数据
train_ratio = 0.9
split_index = int(train_ratio * len(raw_text))
train_data = raw_text[:split_index]
test_data = raw_text[split_index:]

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

# 使用AdamW优化器和train_model_simple函数对 DiyGPTModel进行10次训练

# 创建数据加载器
torch.manual_seed(123)
train_data_loader = create_data_loader_v1(train_data,
                                          batch_size=2,
                                          max_length=GPT_CONFIG_124M["context_length"],
                                          stride=GPT_CONFIG_124M["context_length"],
                                          drop_last=True,
                                          shuffle=True,
                                          num_workers=0)
test_data_loader = create_data_loader_v1(test_data,
                                         batch_size=2,
                                         max_length=GPT_CONFIG_124M["context_length"],
                                         stride=GPT_CONFIG_124M["context_length"],
                                         drop_last=False,
                                         shuffle=False,
                                         num_workers=0)

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")
# 创建自定义gpt模型实例
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
diy_gpt_model.to(device)

# 使用AdamW优化器和train_model_simple函数，对模型实例diy_gpt_model进行10轮训练
# .parameters()方法返回模型的所有可训练权重参数
optimizer = torch.optim.AdamW(
    diy_gpt_model.parameters(), lr=0.0004, weight_decay=0.1)
num_epochs = 10

# 训练模型
train_losses, validate_losses, tokens_seen = train_model_simple(
    diy_gpt_model, train_data_loader, test_data_loader, optimizer, device, num_epochs, eval_frequency=5, eval_iter=5,
    start_context="Every effort moves you", tokenizer=tokenizer
)
# Ep 1 (step 000000) :train_loss = 9.781, validate_loss = 9.933
# Ep 1 (step 000005) :train_loss = 8.111, validate_loss = 8.339
# decoded_text =  Every effort moves you,,,,,,,,,,,,.
# Ep 2 (step 000010) :train_loss = 6.661, validate_loss = 7.048
# Ep 2 (step 000015) :train_loss = 5.961, validate_loss = 6.616
# decoded_text =  Every effort moves you, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and,, and, and,
# Ep 3 (step 000020) :train_loss = 5.726, validate_loss = 6.600
# Ep 3 (step 000025) :train_loss = 5.201, validate_loss = 6.348
# decoded_text =  Every effort moves you, and I had been.
# Ep 4 (step 000030) :train_loss = 4.417, validate_loss = 6.278
# Ep 4 (step 000035) :train_loss = 4.069, validate_loss = 6.226
# decoded_text =  Every effort moves you know the                          "I he had the donkey and I had the and I had the donkey and down the room, I had
# Ep 5 (step 000040) :train_loss = 3.732, validate_loss = 6.160
# decoded_text =  Every effort moves you know it was not that the picture--I had the fact by the last I had been--his, and in the            "Oh, and he said, and down the room, and in
# Ep 6 (step 000045) :train_loss = 2.850, validate_loss = 6.179
# Ep 6 (step 000050) :train_loss = 2.427, validate_loss = 6.141
# decoded_text =  Every effort moves you know," was one of the picture. The--I had a little of a little: "Yes, and in fact, and in the picture was, and I had been at my elbow and as his pictures, and down the room, I had
# Ep 7 (step 000055) :train_loss = 2.104, validate_loss = 6.134
# Ep 7 (step 000060) :train_loss = 1.882, validate_loss = 6.233
# decoded_text =  Every effort moves you know," was one of the picture for nothing--I told Mrs.  "I was no--as! The women had been, in the moment--as Jack himself, as once one had been the donkey, and were, and in his
# Ep 8 (step 000065) :train_loss = 1.320, validate_loss = 6.238
# Ep 8 (step 000070) :train_loss = 0.985, validate_loss = 6.242
# decoded_text =  Every effort moves you know," was one of the axioms he had been the tips of a self-confident moustache, I felt to see a smile behind his close grayish beard--as if he had the donkey. "strongest," as his
# Ep 9 (step 000075) :train_loss = 0.717, validate_loss = 6.293
# Ep 9 (step 000080) :train_loss = 0.541, validate_loss = 6.393
# decoded_text =  Every effort moves you?"  "Yes--quite insensible to the irony. She wanted him vindicated--and by me!"  He laughed again, and threw back the window-curtains, I had the donkey. "There were days when I
# Ep 10 (step 000085) :train_loss = 0.391, validate_loss = 6.452
# decoded_text =  Every effort moves you know," was one of the axioms he laid down across the Sevres and silver of an exquisitely appointed luncheon-table, when, on a later day, I had again run over from Monte Carlo; and Mrs. Gis
```

【代码解说】

- 如你所见，训练集损失有了显著的改善，从 9.781 的初始值收敛到了 0.391。模型的语言能力 得到了相当大的提升。
- 与训练集损失类似，验证集损失在训练过程中从较高值（9.933）开始逐渐降低。然而，它 永远不会像训练集损失那样变得很小，在第 10 轮之后其值为 6.452。

#### 【5.2.2.6】比对训练集和验证集的损失

在更详细地讨论验证集损失之前，让我们创建一张简单的图表，<font color=red>比对训练集和验证集随训练轮次的损失变化，观察模型训练效果</font>。 

【 test0502_p135_train_model_train_loss_validate_loss_plot_main.py 】

```python
# 生成训练集与验证集随轮次的损失变化图
def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(
    epochs_seen, val_losses, linestyle="-.", label="Validation loss"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2 = ax1.twiny()

    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    plt.show()

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
plot_losses(epochs_tensor, tokens_seen, train_losses, validate_losses)
```

![image-20270101103530436](../study-note/pic/0512a.png)

![image-20270101103653601](../study-note/pic/0512.png)

【训练效果说明】

- 生成的训练集和验证集的损失图如图 5-12 所示。可以看到，训练集损失和验证集损失在第 一轮开始改善。
- 然而，损失在第二轮后开始发散。这种发散以及验证集损失远大于训练集损失的 事实表明<font color=red>模型对训练数据过拟合</font>。
- 这种记忆现象其实是可以预料到的，因为我们使用了一个非常非常小的训练数据集，并且对 模型进行了多轮训练。<font color=red>通常，在更大的数据集上训练模型时，只训练一轮是很常见的做法 </font>。

<br>

---

## 【5.3】控制随机性的解码策略 

首先，我 们将简要回顾之前在 generate_and_print_sample 函数中使用的 generate_text_simple 函数。然后，<font color=red>我们将介绍两种技术（温度缩放和 Top-k 采样）来改进这个函数 </font>。

### 【5.3.1】温度缩放

概述：

- 在之前的 generate_text_simple 函数中，我们总是使用 torch.argmax（也称为贪婪解码）来 采样具有最高概率的词元作为下一个词元。
- <font color=red>为了生成更多样化的文本，可以用一个从概率分布 （这里是大语言模型在每个词元生成步骤为每个词汇条目生成的概率分数）中采样的函数来取 代 argmax</font>。

#### 【5.3.1.1】概率采样

<font color=red>torch.multinomial()函数定义：按照给定的权重随机抽样，返回抽中元素的下标（不是元素的值）</font>。权重越大，对应下标越容易被抽中。

为了用一个具体的例子来说明<font color=red>概率采样</font>，让我们使用一张非常小的词汇表来简要讨论下一个 词元生成过程。

【概率采样示例代码-test0503_p138_temprature_scale_background.py】

```python
import torch

# 温度缩放背景

# 定义一个小型词汇表
small_vocabulary = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8
}
# 反向词汇表：key为词元id， value为词元（对调kv）
inverse_vocabulary = {v: k for k, v in small_vocabulary.items()}
print("inverse_vocabulary = ", inverse_vocabulary)
# inverse_vocabulary =  {0: 'closer', 1: 'every', 2: 'effort', 3: 'forward', 4: 'inches', 5: 'moves', 6: 'pizza', 7: 'toward', 8: 'you'}

# 假设起始上下文为 every effort moves you，并生成下一个词元的 logits ，如下
# logits表示词汇表中每个词元对上下文的注意力分数的概率分布的向量
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)

print("\n=== 转换为概率分数，并选择概率最大的词汇条目id作为预测的下一个词元id")
probabilities = torch.softmax(next_token_logits, dim=-1)
print("probabilities = ", probabilities)
# probabilities =  tensor([6.0907e-02, 1.6313e-03, 1.0019e-04, 5.7212e-01, 3.4190e-03, 1.3257e-04, 1.0120e-04, 3.5758e-01, 4.0122e-03])

next_token_id = torch.argmax(probabilities).item()
print("next_token_id = ", next_token_id) # 3
print("inverse_vocabulary[next_token_id] = ", inverse_vocabulary[next_token_id])
# inverse_vocabulary[next_token_id] =  forward

print("\n=== 使用概率采样，用PyTorch.multinomial替换argmax")
torch.manual_seed(123)
next_token_id_multinomial = torch.multinomial(probabilities, num_samples=1).item()
print("next_token_id_multinomial = ", next_token_id_multinomial) # 3
print("inverse_vocabulary[next_token_id_multinomial] = ", inverse_vocabulary[next_token_id_multinomial])
# inverse_vocabulary[next_token_id_multinomial] =  forward

# torch.multinomial函数按照其概率分数采样下一个词元，重复1000次执行torch.multinomial进行采样，结果如下。
def print_tokens_using_multinomial_sample(probabilities):
    torch.manual_seed(123)
    sample = [ torch.multinomial(probabilities, num_samples=1).item() for _ in range(1_000) ]
    sampled_ids = torch.bincount(torch.tensor(sample), minlength=len(probabilities))
    for i, frequency in enumerate(sampled_ids):
        print(f"{inverse_vocabulary[i]} 出现 {frequency}次")

print("\n=== 重复1000次执行torch.multinomial进行采样")
print_tokens_using_multinomial_sample(probabilities)
# closer 出现 73次
# every 出现 0次
# effort 出现 0次
# forward 出现 582次
# inches 出现 2次
# moves 出现 0次
# pizza 出现 0次
# toward 出现 343次
# you 出现 0次

# 这意味着并不是每次都会选择 forward作为下一个词元，有可能选择 closer 或 inches 或 toward


```

原始概率为： probabilities =  tensor([6.0907e-02, 1.6313e-03, 1.0019e-04, 5.7212e-01, 3.4190e-03, 1.3257e-04, 1.0120e-04, 3.5758e-01, 4.0122e-03])

转为浮点数为： 

| 词元id | 词元    | 科学计数法 | 小数表示   |
| ------ | ------- | :--------- | :--------- |
| 0      | closer  | 6.0907e-02 | 0.060907   |
| 1      | every   | 1.6313e-03 | 0.0016313  |
| 2      | effort  | 1.0019e-04 | 0.00010019 |
| 3      | forward | 5.7212e-01 | 0.57212    |
| 4      | inches  | 3.4190e-03 | 0.00341905 |
| 5      | moves   | 1.3257e-04 | 0.00013257 |
| 6      | pizza   | 1.0120e-04 | 0.00010120 |
| 7      | toward  | 3.5758e-01 | 0.35758    |
| 8      | you     | 4.0122e-03 | 0.0040122  |

也就是说，<font color=red>词元id=3的概率最大(0.57212), 其次是词元7的概率0.35758 ，接着是词元0； 这解释了如下采样结果</font>。

```python
# 0-> closer 出现 73次
# 1-> every 出现 0次
# 2-> effort 出现 0次
# 3-> forward 出现 582次  # 其概率分数为 0.57212， 是最大的
# 4-> inches 出现 2次
# 5-> moves 出现 0次
# 6-> pizza 出现 0次
# 7-> toward 出现 343次
# you 出现 0次
```

<br>

#### 【5.3.1.2】温度缩放 

<font color=red>温度缩放定义</font>：指将 logits 除以一个大于 0 的数的计算过程：

- 这可以进一步控制概率分布和选择下一个预测词元的过程。

```python
# 温度缩放函数
def softmax_with_temperature(logits, temperature):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)
```

温度大于 1 会导致词元概率更加均匀分布，而小于 1 的温度将导致更加自信（更尖锐或更陡峭） 的分布。让我们通过绘制原始概率以及使用不同温度值缩放的概率来说明这一点。

```python
# 温度缩放效果画图
print("温度缩放效果画图: 温度大于 1 会导致词元概率更加均匀分布，而小于 1 的温度将导致更加自信（更尖锐或更陡峭） 的分布")
temperatures = [1, 0.1, 5]
scaled_probabilities = [softmax_with_temperature(next_token_logits, T)
                        for T in temperatures]
x = torch.arange(len(small_vocabulary)) # 生成数组 [0,1,2,3,4,5,6,7,8]
bar_width = 0.15
fig, ax = plt.subplots(figsize=(5, 3))
for i, T in enumerate(temperatures):
    rects = ax.bar(x + i * bar_width, scaled_probabilities[i], bar_width, label=f'Temperature = {T}')
ax.set_ylabel('Probability')
ax.set_xticks(x)
ax.set_xticklabels(small_vocabulary.keys(), rotation=90)
ax.legend()
plt.tight_layout()
plt.show()
```

【不同温度下的概率分布效果图】

![image-20270101113013275](../study-note/pic/0514a.png)

![image-20270101113123020](../study-note/pic/0514.png)

#### 优缺点：

- 优点：较高的温度值会导致下一个词元的概率分布更均匀，<font color=red>从而产生更多样化的输出，因为它 降低了模型重复选择最可能词元的可能性</font>。这种方法允许探索概率较低但可能更具创造性和趣味 性的生成路径。
- 缺点：它有时会导致语法不正确或完全无意义的输出， 比如 every effort moves you pizza。

<br>

### 【5.3.2】top_k 采样 

<font color=red>Top_k采样定义</font>：将采样的词元限制在前 k 个最可能的词元上，并通过掩码概率分数的方式来排除其他词元的采样方法； 

- 通过与概率采样和温度缩放相结合，Top-k 采样可以改善文本生成结果。在 Top-k 采样中， 可以将采样的词元限制在前 k 个最可能的词元上，并通过掩码概率分数的方式来排除其他词元， 如图 5-15 所示。
- Top-k 方法用负无穷值（-inf）替换所有未选择的 logits，因此在计算 softmax 值时，非前 k 词元的概率分数为 0，剩余的概率总和为 1。

![image-20270101153619845](../study-note/pic/0515.png)

#### 【5.3.2.1】top_k采样代码实现

【test0503_p141_top_k_main.py】

```python
import torch

# top-k采样-测试案例

# 假设起始上下文为 every effort moves you，并生成下一个词元的 logits ，如下
# logits表示词汇表中每个词元的概率分布的向量
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)

# 使用 Top-k 采样
print("\n===使用 Top-k(Top-3) 采样")
print("\n 步骤1：选择logits最高的3个词元")
top_k = 3
top_logits, top_positions = torch.topk(next_token_logits, top_k)
print("top_logits = ", top_logits)
print("top_positions = ", top_positions)
# top_logits =  tensor([6.7500, 6.2800, 4.5100])
# top_positions =  tensor([3, 7, 0])

print("top_logits[-1] = ", top_logits[-1], "next_token_logits = ", next_token_logits)
# top_logits[-1] =  tensor(4.5100)
# next_token_logits  = tensor([ 4.5100,  0.8900, -1.9000,  6.7500,  1.6300, -1.6200, -1.8900,  6.2800,
#          1.7900])

print("\n 步骤2：把非logits非最高的3个词元的logits值设置为负无穷-inf")
print("next_token_logits < top_logits[-1] = ", next_token_logits < top_logits[-1])
# next_token_logits < top_logits[-1] =  tensor([False,  True,  True, False,  True,  True,  True, False,  True])

# top_logits[-1] 是最后一个维度
new_logits = torch.where(
    condition=next_token_logits < top_logits[-1],
    input=torch.tensor(float('-inf')).to(next_token_logits.device),
    other=next_token_logits
)
print("设置为负无穷-inf后的logits， new_logits = ", new_logits)
# 设置为负无穷-inf后的logits， new_logits =  tensor([4.5100,   -inf,   -inf, 6.7500,   -inf,   -inf,   -inf, 6.2800,   -inf])

print("\n 步骤3：使用softmax函数把这些值转换为下一个词元的概率(softmax-归一化，值的累加和为1)")
topk_probabilities = torch.softmax(new_logits, dim=0)
print("topk_probabilities = ", topk_probabilities)
# topk_probabilities =  tensor([0.0615, 0.0000, 0.0000, 0.5775, 0.0000, 0.0000, 0.0000, 0.3610, 0.0000])
```

现在，<font color=red>可以应用温度缩放和 multinomial 函数进行概率采样，从这 3 个非零概率分数中选择一 个词元作为生成的下一个词元</font>。接下来，我们通过修改文本生成函数来实现这一步。

<br>

### 【5.3.3】修改文本生成函数 

<font color=red>让我们结合温度放缩和 Top-k 采样</font>修改之前用于通过大语言模型生成文本的 generate_ text_simple 函数，从而创建一个新的 generate 函数，如下。

【test0503_p142_modify_text_generate_function.py-基于Top-k采样与温度缩放的文本生成函数】

```python
import torch


# 基于Top-k采样与温度缩放的文本生成函数-generate_text_simple()
# 生成文本（index_array是当前文本的索引数组，形状为(batch, n_tokens)）
def based_temperature_topk_generate_text_simple(gpt_model, index_array, max_new_tokens, context_size, temperature=0.0,
                                                top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        # 把当前文本截断至支持的长度。若大模型仅支持5个词元，但输入文本长度为10，则只有最后5个词元被用作输入文本
        sub_input_index_array = index_array[:, -context_size:]
        with torch.no_grad():
            logits = gpt_model(sub_input_index_array)

        # 只关注最后一个输出的内容，因为形状会从 (batch, n_token, vocab_size) 变为 (batch, vocab_size)
        logits = logits[:, -1, :]

        # 步骤1：先使用top-k采样筛选logits
        if top_k is not None:
            # 选择概率最高的k个元素， 概率从高到低排序，最后一个元素是对小概率
            top_logits, _ = torch.topk(logits, top_k)

            # 取出最小概率，把 logits中小于最小概率的元素设置为负负穷大-inf
            min_value = top_logits[:, -1]
            logits = torch.where(
                logits < min_value,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        # 步骤2：使用温度缩放和 multinomial 函数进行概率采样
        if temperature > 0.0:
            logits = logits / temperature
            probabilities = torch.softmax(logits, dim=-1) # 归一化，概率化
            index_next = torch.multinomial(probabilities, num_samples=1)
        # 当禁用温度缩放时，则执行贪心解码，选取下一个词元
        else:
            index_next = torch.argmax(logits, dim=-1, keepdim=True)
        if index_next == eos_id:
            break
        index_array = torch.cat((index_array, index_next), dim=1)
    return index_array
```

【测试用例-test0503_p142_modify_text_generate_function_main.py】

```python
import tiktoken
import torch

from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import text_to_tokens_ids, token_ids_to_text
from src.chapter05.test0503_p142_modify_text_generate_function import based_temperature_topk_generate_text_simple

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

# 实例化gpt模型（使用自定义GPT模型）
torch.manual_seed(123)
# 创建自定义gpt模型实例
diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 设置设备为cpu
diy_gpt_model.to("cpu")
# 设置为评估模型，以便关闭如dropout之类的随机组件
diy_gpt_model.eval()

print("\n\n=== 应用基于温度缩放与Top-k采样的文本生成函数生成文本")
torch.manual_seed(123)
token_ids = based_temperature_topk_generate_text_simple(
    gpt_model=diy_gpt_model,
    index_array=text_to_tokens_ids("Every effort moves you", tokenizer),
    max_new_tokens=15,
    context_size=GPT_CONFIG_124M["context_length"],
    top_k=25,
    temperature=1.4
)
text_generate_result = token_ids_to_text(token_ids, tokenizer)
print("生成结果， text_generate_result = ", text_generate_result)
# text_generate_result =  Every effort moves youEveryiliaralso stabbed OrleansAllowsean 52anche crime winter unbeaten quoteembedreportprint earning
```

<br>

## 【5.4】使用Pytorch加载和保存模型权重 

接下来，我们会<font color=red>讨论如何保存和加载预训练模型</font>，如图 5-16 所示。稍后，我们将从 OpenAI 加载一个功能更强大的预训练 GPT 模型到 GPTModel 实例中。

![image-20270102082442561](../study-note/pic/0516.png)

幸运的是，保存 PyTorch 模型相对比较简单。<font color=red>推荐使用 torch.save 函数保存模型的 state_dict，即将每个层映射到其参数的字典</font>：

【test0504_p144_save_model_weight.py-保存模型权重】

```python
print("\n\n=== step1：保存模型权重，推荐使用torch.save保存模型的state_dict")
torch.save(diy_gpt_model.state_dict(), "diy_gpt_model_weights.pth")
# diy_gpt_model.pth是保存state_dict的文件名，其中 pth是PyTorch文件的扩展名
```

在通过 state_dict 保存模型权重之后，可以将模型权重加载到一个新的 GPTModel 模型 实例中：

```python
print("\n\n=== step2：加载模型权重，使用torch.load()")
loaded_diy_gpt_model = DiyGPTModel(GPT_CONFIG_124M)
loaded_diy_gpt_model.load_state_dict(torch.load("diy_gpt_model_weights.pth", map_location=device))
# loaded_diy_gpt_model.eval() 把模型切换为推断模式 ，这会禁用模型的dropout层
loaded_diy_gpt_model.eval()
```

<br>

<font color=red>仅保存模型参权重的缺点：</font> 像 AdamW 这样的自适应优化器可以为每个模型权重存储额外的参数。<font color=red>AdamW 可以使用历 史数据动态地调整每个模型参数的学习率。如果没有它，那么优化器就会重置，模型可能学习效 果不佳，甚至无法正确收敛</font>，这意味着模型将失去生成连贯文本的能力。

<font color=red>解决方法：</font>  可以使用 torch.save 保存模型和优化器的 state_dict 内容； 

<br>

### 【5.4.1】保存模型权重与优化器使用的维每个模型权重存储的额外参数

```python
# 像 AdamW这样的自适应优化器可以为每个模型权重存储额外的参数
# AdamW可以使用历史数据动态调整每个模型参数的学习率，如果没有它，优化器就会被重置，模型学习效果可能不佳

# 使用AdamW优化器和train_model_simple函数，对模型实例diy_gpt_model进行10轮训练
# .parameters()方法返回模型的所有可训练权重参数
optimizer = torch.optim.AdamW(
    diy_gpt_model.parameters(), lr=0.0004, weight_decay=0.1)
print("\n\n=== step3：使用torch.save()保存模型和优化器的state_dict内容")
torch.save({
        "model_state_dict": diy_gpt_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    },
    "model_and_optimizer_weights.pth"
)
```

### 【5.4.2】基于保存的参数恢复模型和优化器的状态

先使用 torch.load 加载保存的数据，再使用 load_state_dict 方法来恢复模型 和优化器的状态。 

```python
print("\n\n=== step4：使用torch.load()加载保存的数据，再使用 load_state_dict恢复模型和优化器的状态")
checkpoint = torch.load("model_and_optimizer_weights.pth", map_location=device)
diy_gpt_model2 = DiyGPTModel(GPT_CONFIG_124M)
# 恢复模型权重
diy_gpt_model2.load_state_dict(checkpoint["model_state_dict"])
# 创建优化器
loaded_optimizer = torch.optim.AdamW(diy_gpt_model2.parameters(), lr=5e-4, weight_decay=0.1)
# 恢复优化器权重
loaded_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
# 执行训练 
diy_gpt_model2.train()
```

<br>

## 【5.5】从OpenAI加载预训练权重 

概述：OpenAI 公开分享了它们的 GPT-2 模型的权重，从而省去了我们自己在大型语料 库上重新训练模型所需投入的数万到数十万美元。因此，<font color=red>我们可以将这些权重加载到 GPTModel 类中，并使用该模型进行文本生成</font>。

<font color=red>权重定义：</font> 指存储在 PyTorch 的 Linear 层和 Embedding 层的.weight 属性中的权重参数。前面在训练模型时，我们通过 model.parameters()访问过 它们。在第 6 章中，我们将重用这些预训练权重来对模型进行微调，以完成文本分类任务，并按照类似 ChatGPT 的指令进行操作。

### 【5.5.1】下载GPT-2模型权重到python本地

<font color=red>可以按如下方式从 gpt_download.py 文件中导入 download_and_load_gpt2 函数</font>， 这将加载 GPT-2 架构设置（settings）和权重参数（params）到 Python 会话中：

【test0505_p146_download_and_import_openai_gpt2.py】

```python
import urllib.request
from gpt_download import download_and_load_gpt2

# 下载加载gpt-2架构设置与权重参数的python模块（本书作者提供）
# print("\n step1：下载gpt-download.py")
# url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch05/01_main-chapter-code/gpt_download.py"
# filename = url.split("/")[-1]
# urllib.request.urlretrieve(url, filename)

# 从gpt-download.py中 导入 download_and_load_gpt2函数
print("\n step2：使用 download_and_load_gpt2函数 加载gpt-2架构设置和权重参数到python会话中")
gpt2_settings, gpt2_params = download_and_load_gpt2(
    model_size="124M", models_dir="gpt2", is_download=False
)
# 执行上述代码-download_and_load_gpt2 函数， 将下载参数量为1.24亿的GPT-2模型的7个文件
print("\n=== 执行上述代码-download_and_load_gpt2函数， 将下载参数量为1.24亿的GPT-2模型的7个文件，， 下载完成")
```

【下载进度】

```python
# step2：使用 download_and_load_gpt2函数 加载gpt-2架构设置和权重参数到python会话中
# checkpoint: 100%|██████████| 77.0/77.0 [00:00<00:00, 69.5kiB/s]
# encoder.json: 100%|██████████| 1.04M/1.04M [00:02<00:00, 515kiB/s]
# hparams.json: 100%|██████████| 90.0/90.0 [00:00<00:00, 48.6kiB/s]
# model.ckpt.data-00000-of-00001: 100%|██████████| 498M/498M [01:08<00:00, 7.24MiB/s]
# model.ckpt.index: 100%|██████████| 5.21k/5.21k [00:00<00:00, 1.71MiB/s]
# model.ckpt.meta: 100%|██████████| 471k/471k [00:01<00:00, 382kiB/s]
# vocab.bpe: 100%|██████████| 456k/456k [00:00<00:00, 576kiB/s]
```

【代码解说】



![image-20270102110333547](../study-note/pic/0516_p146.png)

gpt2参数与模型权重下载到本地结果，如下： 

![image-20270102114618982](../study-note/pic/0516_p146b.png)

【打印GPT-2模型参数】

```python
# 打印download_and_load_gpt2函数 加载gpt-2架构设置和权重参数
print("gpt2_settings = ", gpt2_settings)
print("gpt2_params = ", gpt2_params)
# settings =  {'n_vocab': 50257, 'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12}

# params =  {'blocks': [{'attn': {'c_attn': {'b': array([ 0.48033914, -0.5254326 , -0.42926455, ...,  0.01257301,
#        -0.04987717,  0.00324764], dtype=float32), 'w': array([[-0.4738484 , -0.26136586, -0.09780374, ...,  0.05132535,
#         -0.0584389 ,  0.02499568] .....

print("gpt2_params.keys() = ", gpt2_params.keys())
print("gpt2_params[\"wte\"]", gpt2_params["wte"])
# gpt2_params.keys() =  dict_keys(['blocks', 'b', 'g', 'wpe', 'wte'])

# gpt2_params["wte"] [[-0.11010301 -0.03926672  0.03310751 ... -0.1363697   0.01506208
#    0.04531523]
#  [ 0.04034033 -0.04861503  0.04624869 ...  0.08605453  0.00253983
#    0.04318958]
#  [-0.12746179  0.04793796  0.18410145 ...  0.08991534 -0.12972379
#   -0.08785918]
#  ...
#  [-0.04453601 -0.05483596  0.01225674 ...  0.10435229  0.09783269
#   -0.06952604]
#  [ 0.1860082   0.01665728  0.04611587 ... -0.09625227  0.07847701
#   -0.02245961]
#  [ 0.05135201 -0.02768905  0.0499369  ...  0.00704835  0.15519823
#    0.12067825]]
```

【代码说明】

- <font color=red>settings 和 params 都是 Python 字典</font>。

  - settings 字典存储了大语言模型架构的设置，类似于 我们手动定义的 GPT_CONFIG_124M。

  - params 字典包含实际的权重张量。请注意，我们只打印 了字典的键，因为打印权重内容会占用太多屏幕空间。

我们通过 download_and_load_gpt2(model_size="124M", ...)设置下载并加载了最小的 GPT-2 模型的权重。 

<font color=red>OpenAI 还提供了更大的模型（参数量分别为 3.55 亿、7.74 亿和 15.58 亿）的权重。</font> 如图 5-17 所示，这些不同大小的 GPT 模型的整体架构是相同的，只是不同的架构元素重复的次数不同， 嵌入尺寸也不同。本章的剩余代码也适用于这些更大的模型。

![image-20270102111440749](../study-note/pic/0517.png)

### 【5.5.2】从本地加载GPT-2模型权重到GPTModel类

在将 GPT-2 模型的权重加载到 Python 后，仍然需要将它们从 settings 字典和 params 字 典转移到我们的 GPTModel 实例中。

【应用GPT-2模型参数到DiyGPTModel-test0505_p148_diy_gpt_model_based_gpt2_setting_and_params_main.py】

```python
import torch.nn

from gpt_download import download_and_load_gpt2
from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
# 应用GPT-2模型参数到DiyGPTModel

# 通过download_and_load_gpt2函数导入
print("\n step2：使用 download_and_load_gpt2函数 加载gpt-2架构设置和权重参数到python会话中")
gpt2_settings, gpt2_params = download_and_load_gpt2(
    model_size="124M", models_dir="gpt2", is_download=False
)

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

# 不同大小的GPT2大模型的参数量从1.24亿到15.58亿不等。
# 核心架构相同，唯一区别是嵌入层大小-emb_dim， 以及诸如注意力头-n_heads， Transformer块的重复次数-n_layers不同
# 字典保存不同模型尺寸的GPT模型参数
gpt2_model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (744M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25}
}
# 选择gpt2-small模型参数
model_name = "gpt2-small (124M)"
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(gpt2_model_configs[model_name])
# OpenAI的原始GPT-2模型使用1024个词元长度进行训练
NEW_CONFIG.update({"context_length": 1024})
# OpenAI在多头注意力模块的线性层中使用偏置向量实现查询矩阵，键矩阵和值矩阵的计算
NEW_CONFIG.update({"qkv_bias": True})

# 创建diy大模型实例
diy_gpt_model_based_gpts_config = DiyGPTModel(NEW_CONFIG)
diy_gpt_model_based_gpts_config.eval()

# GPT模型实例使用随机权重初始化，所以最后一步，我们需要用gpt2模型的权重覆盖随机权重
```

<br>

#### 【5.5.2.1】将 OpenAI 的权重加载到 GPT 模型代码中

默认情况下，GPTModel 实例使用随机权重初始化以进行预训练。<font color=red>使用 OpenAI 的模型权重的最 后一步是用加载到 params 字典中的权重覆盖这些随机权重 </font>。

【test0505_p148_load_gpt2_params_to_diy_gpt_model_module.py】

```python
import torch.nn
import numpy as np

# [将 OpenAI 的权重加载到 GPT 模型代码中]
# 把right张量返回为可训练的PyTorch参数
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

# 把params字典中的权重加载到 DiyGPTModel 实例中
# 把模型的位置信息和词元嵌入权重设置为params中指定的值

# gpt: diy_gpt_model, 自定义gpt模型
# params: gpt参数
def load_weights_into_gpt(gpt, params):
    # 第一步：加载两个嵌入层（循环之前）， 包括 位置嵌入，词嵌入
    gpt.position_emb.weight = assign(gpt.position_emb.weight, params["wpe"])
    gpt.token_emb.weight = assign(gpt.token_emb.weight, params["wte"])

    # 第二步：逐层加载 Transformer 块（循环内，b 是层号）
    for b in range(len(params["blocks"])):
        # Q、K、V 权重： 把 c_attn 的权重切成 3 份，转置后装入
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.transformer_blocks[b].attention.W_query.weight = assign(
            gpt.transformer_blocks[b].attention.W_query.weight, q_w.T)
        gpt.transformer_blocks[b].attention.W_key.weight = assign(
            gpt.transformer_blocks[b].attention.W_key.weight, k_w.T)
        gpt.transformer_blocks[b].attention.W_value.weight = assign(
            gpt.transformer_blocks[b].attention.W_value.weight, v_w.T)

        # Q、K、V 偏置： 同样切成 3 份，一维数组无需转置
        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.transformer_blocks[b].attention.W_query.bias = assign(
            gpt.transformer_blocks[b].attention.W_query.bias, q_b)
        gpt.transformer_blocks[b].attention.W_key.bias = assign(
            gpt.transformer_blocks[b].attention.W_key.bias, k_b)
        gpt.transformer_blocks[b].attention.W_value.bias = assign(
            gpt.transformer_blocks[b].attention.W_value.bias, v_b)

        # out_proj： 装入注意力的输出投影
        gpt.transformer_blocks[b].attention.out_proj.weight = assign(
            gpt.transformer_blocks[b].attention.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.transformer_blocks[b].attention.out_proj.bias = assign(
            gpt.transformer_blocks[b].attention.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])

        # layers[0]、layers[2]： 装入前馈网络的两个线性层（layers[1] 是 GELU 激活函数，没有参数）
        gpt.transformer_blocks[b].feed_forward.layers[0].weight = assign(
            gpt.transformer_blocks[b].feed_forward.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.transformer_blocks[b].feed_forward.layers[0].bias = assign(
            gpt.transformer_blocks[b].feed_forward.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.transformer_blocks[b].feed_forward.layers[2].weight = assign(
            gpt.transformer_blocks[b].feed_forward.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.transformer_blocks[b].feed_forward.layers[2].bias = assign(
            gpt.transformer_blocks[b].feed_forward.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        # layer_norm1、layer_norm2： 装入缩放g 和 平移b
        gpt.transformer_blocks[b].layer_norm1.scale = assign(
            gpt.transformer_blocks[b].layer_norm1.scale,
            params["blocks"][b]["ln_1"]["g"])
        gpt.transformer_blocks[b].layer_norm1.shift = assign(
            gpt.transformer_blocks[b].layer_norm1.shift,
            params["blocks"][b]["ln_1"]["b"])
        gpt.transformer_blocks[b].layer_norm2.scale = assign(
            gpt.transformer_blocks[b].layer_norm2.scale,
            params["blocks"][b]["ln_2"]["g"])
        gpt.transformer_blocks[b].layer_norm2.shift = assign(
            gpt.transformer_blocks[b].layer_norm2.shift,
            params["blocks"][b]["ln_2"]["b"])

    # 第三步：加载输出部分（循环之后）
    #   最后的层归一化： final_norm
    #   输出层 out_head，复用词嵌入wte，这叫权重共享（weight tying）
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

```

【测试用例-将 OpenAI 的权重加载到 GPT 模型代码中】

```python
import tiktoken
import torch.nn

from gpt_download import download_and_load_gpt2
from src.chapter04.test0406_p107_gpt_model_module import DiyGPTModel
from src.chapter05.test0501_p119_text_to_token_transfer_util_module import text_to_tokens_ids, token_ids_to_text
from src.chapter05.test0503_p142_modify_text_generate_function import based_temperature_topk_generate_text_simple
from src.chapter05.test0505_p148_load_gpt2_params_to_diy_gpt_model_module import load_weights_into_gpt

# [测试用例： 将 OpenAI 的权重加载到 GPT 模型代码中]
# 通过download_and_load_gpt2函数导入
print("\n step2：使用 download_and_load_gpt2函数 加载gpt-2架构设置和权重参数到python会话中")
gpt2_settings, gpt2_params = download_and_load_gpt2(
    model_size="124M", models_dir="gpt2", is_download=False
)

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

# 不同大小的GPT2大模型的参数量从1.24亿到15.58亿不等。
# 核心架构相同，唯一区别是嵌入层大小-emb_dim， 以及诸如注意力头-n_heads， Transformer块的重复次数-n_layers不同
# 字典保存不同模型尺寸的GPT模型参数
gpt2_model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (744M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25}
}
# 选择gpt2-small模型参数
model_name = "gpt2-small (124M)"
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(gpt2_model_configs[model_name])
# OpenAI的原始GPT-2模型使用1024个词元长度进行训练
NEW_CONFIG.update({"context_length": 1024})
# OpenAI在多头注意力模块的线性层中使用偏置向量实现查询矩阵，键矩阵和值矩阵的计算
NEW_CONFIG.update({"qkv_bias": True})

# 创建diy大模型实例
diy_gpt_model_based_gpt2_config = DiyGPTModel(NEW_CONFIG)
diy_gpt_model_based_gpt2_config.eval()

# GPT模型实例使用随机权重初始化，所以最后一步，我们需要用gpt2模型的权重覆盖随机权重
load_weights_into_gpt(diy_gpt_model_based_gpt2_config, gpt2_params)
# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
diy_gpt_model_based_gpt2_config.to(device)

# 获取分词器
tokenizer = tiktoken.get_encoding("gpt2")

# 传入使用gpt2模型参数的大模型到文本生成函数， 生成新文本
torch.manual_seed(123)
token_ids = based_temperature_topk_generate_text_simple(
    gpt_model=diy_gpt_model_based_gpt2_config,
    index_array=text_to_tokens_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=25,
    context_size=NEW_CONFIG["context_length"],
    top_k=50,
    temperature=1.5
)
print("生成的新文本 = ", token_ids_to_text(token_ids, tokenizer))
# 生成的新文本 =  Every effort moves you toward finding an ideal new way to practice something!
#
# What makes us want to be on top of that?

```

【代码解说】

- 可以确信已经正确加载了模型权重，因为模型能够生成连贯的文本。
- 在接下来的章节中，<font color=red>我们将进一步使用这个预训练模型，并对其进行 微调，以分类文本和遵循指令</font>。

<br>

---

# 【6】针对分类的微调

<font color=red>在本章中，我们将通过在特定目标任务（如文本分类） 上微调大语言模型，来实践之前的学习成果</font>。我们研究的具体示例是将文本消息分类为“垃圾消 息”或“非垃圾消息”。图 6-1 展示了<font color=red>微调大语言模型的两种主要方式</font>：用于分类的微调（第(8) 步）和用于执行指令的微调（第(9)步）。

![image-20270102203641412](../study-note/pic/0601.png)

## 【6.1】基于类型的微调

微调语言模型最常见的方法是指令微调和分类微调。

- <font color=red>指令微调定义：</font> 使用特定的指令数据对一组任务进行训练的微调方式，以提高语言模型理解和执行自然语言提示词中描述的任务的能力，如图 6-2 所示。
  - <font color=red>指令微调的优点：</font>  与图 6-3 中描述的分类微调模型相比，经过指令微调的模型通常能够执行更广泛的任务。
- <font color=red>分类微调定义：</font>  模型被训练来识别一组特定的类别标签的微调方式，比如在消息中过滤“垃圾消息”和“非垃圾消息”。
  - <font color=red>分类微调缺点</font>：经过分类微调的模型只能预测它在训练过程中遇到的类别。例如，它可以判断某 条内容是“垃圾消息”还是“非垃圾消息”，如图 6-3 所示，但它不能对输入文本进行其他分析 或说明。

![image-20270102203758838](../study-note/pic/0602.png)

![image-20270102204131210](../study-note/pic/0603.png)

分类微调与指令微调比对：我 们可以将分类微调模型视为高度专业化的模型。一般来说，开发一个专业化的分类模型比开发在多种 任务中表现良好的通用模型更简单。

### 【6.1.1】选择正确的微调方法

1)指令微调：

- <font color=red>应用场景：指令微调提升了模型基于特定用户指令理解和生成响应的能力。指令微调最适合处理需 要应对多种任务的模型，这些任务依赖于复杂的用户指令。通过指令微调，可以提升模型的 灵活性和交互质量。</font> 
- 微调成本：指令微调更具通用性，但它需要更大的数据集和更多的计算资源来开发精通多种任 务的模型

2)分类微调：

- <font color=red> 应用场景：更适合需要将数据精确分类为预定义类别的任务，比如情感分析或垃圾消息检测； 分类任务的例子不仅限于大语言模型和电子邮件过滤，还包括从图像中识别不同的植物种类，将 新闻文章分类为体育、政治、科技等主题，以及在医学影像中区分良性肿瘤和恶性肿瘤。</font>
- 微调成本：分类微调所需的数据和计算资源较少，但它的应用范围局限于模型所训练的特定类别。

<br>

---

## 【6.2】准备数据集

我们将对之前构建并预训练的 GPT 模型进行修改和分类微调。

首先，我们将下载并准备数 据集，如图 6-4 中突出显示的部分所示。

![image-20270102205129846](../study-note/pic/0604.png)

### 【6.2.1】下载数据集

【下载与解压数据集-test0601_p156_download_unzip_dataset_module.py】

```python
import os
import urllib.request
import zipfile
from pathlib import Path

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = "sms_spam_collection.zip"
extracted_path = "sms_spam_collection"
data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"

def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. skipping download and extraction")
        return

    # 下载文件
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())

    # 解压文件
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    # 添加.tsv文件扩展名
    os.rename(original_file_path, data_file_path)
    print(f"file downloaded and saved as {data_file_path}")

download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)
```

<br>

### 【6.2.2】加载下载的数据集

使用以下代码将下载的数据集加载到 pandas DataFrame 中； 

【test0601_p156_download_unzip_dataset_module_main.py】

```python
from pathlib import Path

import pandas as pd

# 加载下载的数据集到 pandas
data_file_path = Path("sms_spam_collection") / "SMSSpamCollection.tsv"
df = pd.read_csv(
    data_file_path, sep="\t", header=None, names=["Label", "Text"]
)

print("\n\n===查看数据分布")
print(f"数据分布 = \n", df["Label"].value_counts())
#  Label
# ham(非垃圾消息)     4825
# spam(垃圾消息)      747
# Name: count, dtype: int64
```

【代码解说】

- <font color=red>问题-数据不平衡</font>：数据中“非垃圾消息”（ham）的出现频率【4825】， 远高于“垃圾消息”（spam）【747】；
- <font color=red>创建平衡数据集：</font> 选取747个非垃圾消息，747个垃圾消息。

### 【6.2.3】创建平衡数据集

【创建平衡数据集-test0602_p157_create_balance_dataset_module.py】

```python
import pandas as pd

# 创建平衡数据集
def create_balanced_dataset(df):
    # 统计垃圾消息spam的样本数量
    num_spam = df[df["Label"] == "spam"].shape[0] # 747

    # 随机采样非垃圾消息ham，使其数量与垃圾消息一致(从 4825 个非垃圾消息中采样 747个垃圾消息)
    ham_subset = df[df["Label"] == "ham"].sample(
        num_spam, random_state=123
    )

    # 将非垃圾消息(747个)与采样后的垃圾消息(747条)组合，构成平衡数据集
    balanced_df = pd.concat([
        ham_subset, df[df["Label"] == "spam"]
    ])
    return balanced_df
```

【测试用例-创建平衡数据集-test0602_p157_create_balance_dataset_module_main.py】

```python
from pathlib import Path

import pandas as pd

from src.chapter06.test0601_p156_download_unzip_dataset_module import download_and_unzip_spam_data
from src.chapter06.test0602_p157_create_balance_dataset_module import create_balanced_dataset

# 加载下载的数据集到 pandas
data_file_path = Path("sms_spam_collection") / "SMSSpamCollection.tsv"
df = pd.read_csv(
    data_file_path, sep="\t", header=None, names=["Label", "Text"]
)

print("\n\n=== 创建平衡数据集")
balanced_df = create_balanced_dataset(df)
print("balanced_df = \n", balanced_df["Label"].value_counts())
#  Label
# ham     747
# spam    747
# Name: count, dtype: int64
```

【代码解说】

- 在执行上述代码以平衡数据集之后，可以看到垃圾消息和非垃圾消息的数量已经相等；
- 现在，将“string”类别标签"ham"和"spam"分别转换为整数类别标签 0 和 1：

```python
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
```

<br>

### 【6.2.4】划分数据集

<font color=red>创建一个 random_split 函数，将数据集分成 3 部分：70% 用于训练，10%用于验证，20%用于测试。</font>（这些比例在机器学习中很常见，用于训练、调整和评 估模型。）















