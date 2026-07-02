#Step: 1 Importing the neccessary libraries

import torch
import torchvision as tv
from torchvision import datasets
from torchvision import transforms

#Step: 2 Recipe to Transform the images format into tensor.
transform = transforms.Compose([transforms.ToTensor()])
train_data = datasets.MNIST(train=True, root='./data', download=True, transform=transform)
test_data = datasets.MNIST(train=False, root='./data', download=True, transform=transform)

print(len(train_data))
print(len(test_data))
print(train_data[0][0].shape)

#Step: 3 Visualizing the images in the dataset
import matplotlib.pyplot as plt
plt.imshow(train_data[0][0].squeeze(), cmap='gray')
plt.show()

#Because by flattening it into a linear layer, it would treat it as single pixel,
#and it won't be able to guess easily then as numbers are formed through little loops, edges, lines 
#so it would only made sense when we see some neaighbouring pixels together. that's why we need to use a 
#small sliding kernal across the image


#Step: 4 Define the CNN model architecture
import torch.nn as nn
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 16, kernel_size = 3, stride = 1, padding = 1)
        self.pool1 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.conv2 = nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3, stride = 1, padding = 1)
        self.pool2 = nn.MaxPool2d(kernel_size = 2, stride =2)
        self.layer1 = nn.Linear(1568, 128)
        self.layer2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool2(x)
        x = x.view(-1, 1568)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


#Step: 5 Using Dataloaders to load the data in batches
from torch.utils.data import DataLoader
train_loader = DataLoader (train_data, batch_size = 64 ,shuffle = True)
test_loader = DataLoader (test_data, batch_size = 64, shuffle = False)

model = CNN()
loss_fn = nn.CrossEntropyLoss() 
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

#Step: 6 Creating a loop to train the model
for epoch in range(10):
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(images)
        loss = loss_fn(output, labels)
        loss.backward()
        optimizer.step()
        if(i%100 == 0):
            print(f"Epoch: {epoch+1}, Step: {i+1}, Loss: {loss.item():.4f}")
        
       
#Step: 7 Evaluating the model on the test data 
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        _, predicted = torch.max(output, dim =1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100* correct/total
print(f"Accuracy of the model on the test data: {accuracy:.2f}%")
