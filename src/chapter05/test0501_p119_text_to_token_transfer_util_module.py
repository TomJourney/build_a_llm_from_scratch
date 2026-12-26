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