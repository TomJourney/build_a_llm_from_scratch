# 【README】

本文总结自《从零构建大模型》

源代码地址： [https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/01_main-chapter-code](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/01_main-chapter-code)

---

# 【1】理解大语言模型

深度学习： 是机器学习与人工智能领域的一个重要分支，主要聚焦于神经网络的研究； 

大语言模型的成功： 一方面得益于为其提供支撑的Transformer架构，另一方面得益于训练这些模型的海量数据； 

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

<font color=red>大模型基于Transformer架构，这是一种深度神经网络架构</font>;是在谷歌于2017年发表的论文“Attention is All You Need” 中首次提出的 ； 

![image-20261130211641604](../study-note/pic/0104.png)

<font color=red>Transformer 架构由两个子模块构成：编码器和解码器</font>。

- 编码器（encoder）模块负责处理输 入文本，将其编码为一系列数值表示或向量，以捕捉输入的上下文信息。然后，解码器（decoder） 模块接收这些编码向量，并据此生成输出文本.

<font color=red>Transformer 和大语言模型的一大关键组件是自注意力机制（self-attention mechanism）</font>，它允许模型衡量序列中不同单词或词元之间的相对重要性。

### 【1.4.1】Transformer变体模型

为了适应不同类型的下游任务，<font color=red>Transformer 的后续变体</font>，如 BERT（Bidirectional Encoder Representations from Transformer，双向编码预训练 Transformer）和各种 GPT（Generative Pretrained Transformer，生成式预训练 Transformer）模型，都基于这一理念构建.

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

GPT 最初是由 OpenAI 的 Radford 等人在论文“Improving Language Understanding by Generative Pre-Training”中提出的。

- GPT-3 是该模型的扩展版本，它拥有更多的参数，并在更大的数据集上进行了训练。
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

构建大语言模型分三个阶段：

- 实现模型架构和准备数据（第一阶段）
- 预训练大语言 模型以获得基础模型（第二阶段）
- 微调基础模型以得到个人助手或文本分类器（第 三阶段）

![image-20261130213449212](../study-note/pic/0109.png)

<br>

---

# 【2】处理文本数据

我们主要关注：基于 Transformer 架构的纯解码器大语言模型，Transformer 架构是 ChatGPT 和其他类 GPT 大语言模型的基础；

在预训练阶段，大语言模型一次处理一个单词。通过使用下一单词预测任务，我们能够训练 那些拥有数百万甚至数十亿参数的大语言模型，从而打造出能力优异的模型。这些模型经过进一 步微调，便可以遵循通用指令或执行特定的目标任务。

![image-20261130213852813](../study-note/pic/0201.png)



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

词嵌入维度：可以从一维到数千维不等。更高的维度有助于捕捉到更细微的 关系；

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

此类包含一个用于将文本分词的 encode 方法， 并通过词汇表将字符串映射到整数，以生成词元 ID。此外，我们还将实现一个 decode 方法，执 行从整数到字符串的反向映射，将词元 ID 还原回文本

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
        ids = [self.str_to_int[s] for s in preprocessed]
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

可以修改分词器，使其在遇到词汇表中不存在的单词时，使用特殊词元<|unk|>代替。 

我们还会在不相关的文本之间插入特殊词元。

- 例如，在训练类 GPT 大语言模型时，如果 使用多个独立的文档或图书作为训练材料，那么通常会在每个文档或图书的开头插入一个词元， 以区分前一个文本源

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
        ids = [self.str_to_int[s] for s in preprocessed]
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
tokenizer = tiktoken.get_encoding("gpt2")
```











