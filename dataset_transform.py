import torchvision
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

transforms.Compose
train_dataset = torchvision.datasets.CIFAR10(root='./CIFAR10data',train=True,download=True)
test_dataset=torchvision.datasets.CIFAR10(root='./CIFAR10data',train=False,download=True)
print(train_dataset[0])
print(train_dataset.classes)
img,target=train_dataset[0]
img.show()