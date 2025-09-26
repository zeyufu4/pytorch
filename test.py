from cProfile import label

import torch
from sympy.benchmarks.bench_discrete_log import data_set_1
from torch.utils.data import Dataset


print(torch.cuda.is_available())
import cv2
import os
from PIL import Image

class MyData(Dataset):
    def __init__(self, root_dir, label_dir):
        self.root = root_dir#读取根目录路径
        self.label_dir = label_dir#读取label
        self.path=os.path.join(self.root,self.label_dir)
        self.img_path=os.listdir(self.path)#读取path路径下所有图片文件文件名
    def __getitem__(self, index):
        self.img_item_path=os.path.join(self.path,self.img_path[index])
        img=Image.open(self.img_item_path)
        label=self.label_dir
        # img.show()
        return img,label
    def __len__(self):
        return len(self.img_path)

ants_dataset=MyData('D:\\python_project\\PytorchProject01\\hymenoptera_data\\train','ants')
bees_dataset=MyData('D:\\python_project\\PytorchProject01\\hymenoptera_data\\train','bees')
print(bees_dataset.__getitem__(0))
# data_set_1=MyData('D:\\python_project\\PytorchProject01\\hymenoptera_data\\train','ants')
# print(data_set_1.__getitem__(0))

# # 打开图片
# img = Image.open('D:\\python_project\\PytorchProject01\\hymenoptera_data\\train\\ants\\0013035.jpg')  # 图片路径
#
# # 显示图片
# img.show()
#
# # 获取图片信息（模式、大小等）
# print(img.mode)  # 模式，如RGB
# print(img.size)  # 尺寸，如(宽度, 高度)
#
# # 将图片转换为numpy数组（可选，常用于深度学习）
# import numpy as np
# img_array = np.array(img)
# print(img_array.shape)  # (高度, 宽度, 通道数)

# # 读取图片
# img = cv2.imread('D:\\python_project\\PytorchProject01\\hymenoptera_data\\train\\ants\\0013035.jpg')  # 图片路径
#
# # 检查图片是否正确读取
# if img is None:
#     print("图片读取失败，请检查路径")
# else:
#     # 显示图片
#     cv2.imshow('Image', img)
#     cv2.waitKey(0)  # 等待按键，0表示无限等待
#     cv2.destroyAllWindows()
#
#     # 获取图片信息
#     print(img.shape)  # (高度, 宽度, 通道数)
#     print(img.dtype)  # 数据类型
#
#     # 转换颜色通道（如果需要从BGR转换为RGB）
#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)