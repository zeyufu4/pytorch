import copy

import numpy as np
from torch.utils.tensorboard import SummaryWriter

summary_writer = SummaryWriter('logs')
def feed_forward(inputs, outputs, weights):
        pre_hidden = np.dot(weights[0],inputs) + weights[1]
        hidden = 1/(1+np.exp(-pre_hidden))
        pred_out = np.dot(weights[2],hidden) + weights[3]
        mean_squared_error = np.mean(np.square(pred_out - outputs))
        return mean_squared_error
inputs=np.array([1,1])
outputs=np.array([0])
weights=[np.array([[0.79,0.195],
                   [0.38,0.89],
                   [0.25,0.45]]),np.array([0.0,0.0,0.0]),np.array([0.1,0.22,0.6]),np.array([0.0,0.0,0.0])]
origianl_loss=feed_forward(inputs,outputs,weights)
# print(np.dot(weights[0],inputs))
# weights=[np.random.rand(3,2),np.random.rand(3,),np.random.rand(3,),np.random.rand(3,)]
# print(feed_forward(inputs,outputs,weights))
# def update_lr(lr,i):

def upgrade_weights(inputs, outputs, weights,lr):
        original_weight = copy.deepcopy(weights)
        updated_weight = copy.deepcopy(weights)
        for i, layer in enumerate(original_weight):
                for index, weight in np.ndenumerate(layer):
                        temp_weight = copy.deepcopy(weights)
                        temp_weight[i][index] += 0.0001
                        loss_plus = feed_forward(inputs, outputs, temp_weight)
                        grad = (loss_plus - origianl_loss) / 0.0001
                        updated_weight[i][index] -= grad * lr
        return updated_weight
for epoch in range(100):
        weights = upgrade_weights(inputs,outputs,weights,0.01)#表示更新后的weights
        origianl_loss = feed_forward(inputs, outputs, weights)#表示更新的weights作为参数输出所得的loss
        summary_writer.add_scalar('loss', origianl_loss, epoch)
        if epoch==999:
                print(weights, origianl_loss)
summary_writer.close()
# print(weights)
# print(feed_forward(inputs,outputs,weights))
