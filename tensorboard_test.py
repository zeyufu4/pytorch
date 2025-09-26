from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('logs')
for epoch in range(10):
    writer.add_scalar('y=x', epoch, epoch)
writer.close()
# tensorboard --logdir=路径名 --port=端口号 表示打开生成的log文件