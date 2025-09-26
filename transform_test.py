from PIL import Image
import cv2
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms


writter=SummaryWriter(log_dir='./logs')
trans=transforms.ToTensor()#实例化totensor对象，该对象中的call方法可以将numpy数组转换为tansor类型
image_path=Image.open('hymenoptera_data//train//ants//0013035.jpg')
image_numpy=cv2.imread('hymenoptera_data/train/ants/0013035.jpg')#读取图片并将图片转换为numpy数组
image_tensor=trans(image_numpy)#将numpy数组或者PIL类型转换为tansor类型
image_normalize=transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])#实例化标准化对象，参数为均值和协方差
print(image_tensor[0][0][0])
image_tensor=image_normalize(image_tensor)#将tensor对象标准化
print(image_tensor[0][0][0])
writter.add_image('no resize',image_tensor)
trans_resize=transforms.Resize((224,224))
image_resize=trans_resize(image_tensor)
writter.add_image('resized',image_resize)
trans_resize=transforms.Resize((224))
image_resize=trans_resize(image_tensor)
writter.add_image('resized',image_resize,1)
writter.close()