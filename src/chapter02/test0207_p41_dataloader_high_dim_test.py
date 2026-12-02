import torch

context_length = 4
temp = torch.arange(context_length)
print(type(temp)) # <class 'torch.Tensor'>
print(temp) # tensor([0, 1, 2, 3])