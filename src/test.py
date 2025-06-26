import torch

eval_hidden = torch.zeros((1, 4, 64))
print(eval_hidden.size())
print(eval_hidden)

print(eval_hidden[:, 1, :].size())
print(eval_hidden[:, 1, :])
