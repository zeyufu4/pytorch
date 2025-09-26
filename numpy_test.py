from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np
import cv2
image_1=Image.open('hymenoptera_data//train//ants//0013035.jpg')
np_image=cv2.imread('hymenoptera_data//train//ants//0013035.jpg')
print(type(np_image))
print(type(np.array(image_1)))
writer=SummaryWriter(log_dir='logs')
writer.add_image('test',np_image,dataformats='HWC')
writer.close()