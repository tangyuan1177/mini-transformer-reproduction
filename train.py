#导入模块
import torch
import torch.nn as nn
import torch.optim as optim

from model.positional_encoding import PositionalEncoding
from model.transformer_block import TransformerBlock

#创建模型类
class MiniTransformer(nn.Module):
    def __init__(self,
                 vocab_size,
                 d_model,
                 num_heads,
                 hidden_dim,
                 num_classes):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position = PositionalEncoding(d_model) #位置编码
#Transformer Block
        self.transformer = TransformerBlock(
            d_model,
            num_heads,
            hidden_dim
        )

        self.fc = nn.Linear(d_model, num_classes) #输出层

    def forward(self, x): #forward

        x = self.embedding(x) #Embedding

        x = self.position(x) #位置编码

        x = self.transformer(x) #Transformer

        x = x.mean(dim=1) #池化

        x = self.fc(x) #输出分类

        return x
    

#创建数据  
vocab_size = 1000

d_model = 64

num_heads = 8

hidden_dim = 256

num_classes = 2

#创建模型
model = MiniTransformer(
    vocab_size,
    d_model,
    num_heads,
    hidden_dim,
    num_classes
)
#损失函数
criterion = nn.CrossEntropyLoss()
#优化器
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)
#生成训练数据
inputs = torch.randint(
    0,
    vocab_size,
    (32, 10)
)
#生成标签
targets = torch.randint(
    0,
    num_classes,
    (32,)
)
#训练循环
for epoch in range(10):
    #前向传播
    outputs = model(inputs)
    #计算loss
    loss = criterion(outputs, targets)
    #梯度清零
    optimizer.zero_grad()
    #反向传播
    loss.backward()
    #更新参数
    optimizer.step()
    #输出loss
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")