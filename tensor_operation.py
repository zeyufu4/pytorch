from typing import Optional
import numpy as np
from torch import nn

import torch
# x=torch.randn(2,2,1)
# print(x)
# x=torch.rand(1,2,3)
# print(x)
# x=torch.randn(10,10,5)
# x=torch.cat([x,x],0)
x=torch.tensor([[2,1,3],
               [7,5,4],
               [8,6,1]], dtype=torch.float, requires_grad=True)
out=x.pow(2).sum()
y=out.backward()
# z=torch.squeeze(x,2)
print(x.grad)
# linear=nn.Linear(in_features=64*64*3,out_features=1)
# input=torch.randn(1,64,64,3)#创建一个满足正态分布的tansor对象，其有四个维度
# input.view(1,64*64*3)
# output=linear(input)
# print(output)
connected_layer = nn.Linear(in_features=64 * 64 * 3, out_features=1)

# 假定输入的图像形状为[64,64,3]
input = torch.randn(1,64, 64, 3)

# 将四维张量转换为二维张量之后，才能作为全连接层的输入
input = input.view(1,64 * 64 * 3)
print(input.shape)
print(input.shape)
output = connected_layer(input)  # 调用全连接层
print(output.shape)

