import torch
from torch import nn
from torch.optim import SGD
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('logs')
x=[[1,2],[3,4],[5,6],[7,8]]
y=[[3],[7],[11],[15]]
x=torch.tensor(x,dtype=torch.float)
y=torch.tensor(y,dtype=torch.float)
device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
z=[[-6,-7],[12,3],[3.6,8.8]]
z=torch.tensor(z,dtype=torch.float)
z=z.to(device=device)
x=x.to(device=device)#将训练数据注册到device中
y=y.to(device=device)
class MyNeuralNet(nn.Module):#该模型通过通过输入x与输出y，找出最佳的parameter，即该神经网络成功学习到加法法则。
    def __init__(self):
        super(MyNeuralNet, self).__init__()
        self.input_to_hidden_layer = nn.Linear(2, 8)
        self.hidden_layer_activation = nn.ReLU()
        self.hidden_to_output_layer = nn.Linear(8, 1)
    def forward(self, x):
        x = self.input_to_hidden_layer(x)
        x = self.hidden_layer_activation(x)
        x = self.hidden_to_output_layer(x)
        return x

model = MyNeuralNet().to(device)#创建神经网络实例对象并将其注册到device中
# print(model.input_to_hidden_layer.weight)
# for param in model.parameters():
#     print(param)
loss_fn = nn.MSELoss()
# _Y=model(x)
# loss=loss_fn(_Y,y)#约定在计算loss时，先传入预测值，再传入训练数据，_Y是由model预测出来的数据
# print(loss)
opt=SGD(model.parameters(),lr=0.001,momentum=0.9,weight_decay=1e-4)#定义SGD优化器，只需提供模型参数和学习率
# print(opt)

for epoch in range(100):#每个epoch都要先将数据传入model，计算前向传播后的loss；再进行反向传播，更新model中的parameters
    _Y = model(x)
    loss = loss_fn(_Y, y)
    opt.zero_grad()  # 反向传播前清零梯度
    loss.backward()  # 反向传播计算梯度
    opt.step()# 更新model中的parameters
    # writer.add_scalar('add_loss',loss,epoch)
writer.close()
#测试数据

print(model(z))
print(model.state_dict())
save_path ='./model_path/mymodel.pth'
torch.save(model.state_dict(),save_path)#将该模型有关数据存储到指定位置中
