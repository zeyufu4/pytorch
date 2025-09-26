import torch
from torch import nn
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
X=[[3,19],[6,9]]
X=torch.tensor(X,dtype=torch.float).to(device)
save_path ='./model_path/mymodel.pth'
model1=nn.Sequential(
    nn.Linear(in_features=2, out_features=8),
    nn.ReLU(),
    nn.Linear(in_features=8, out_features=1),
).to(device)
model1_state_dict=torch.load(save_path,weights_only=True)
key_mapping = {
    'input_to_hidden_layer.weight': '0.weight',
    'input_to_hidden_layer.bias': '0.bias',
    'hidden_to_output_layer.weight': '2.weight',
    'hidden_to_output_layer.bias': '2.bias'
}
# print(model1_state_dict)
# 重命名键
new_state_dict = {}
for old_key, new_key in key_mapping.items():
    if old_key in model1_state_dict:
        new_state_dict[new_key] = model1_state_dict[old_key]
model1.load_state_dict(new_state_dict)
model1.to(device)
print(model1(X))
# model1.load_state_dict(model1_state_dict)
# print(model1.parameters())