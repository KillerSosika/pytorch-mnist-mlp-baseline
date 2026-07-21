import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class data_loader:
    def __init__(self, data_path, transform, train_dataset):
        self.data_path = data_path
        self.transform = transform
        self.train_dataset = train_dataset
    


    def test_loader(self):
        test_loader = torch.utils.data.DataLoader(
            datasets.MNIST(
                root="./data", train=False, download=True, transform=self.transform.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))])),
                    batch_size=10, shuffle=True
            )
        return test_loader
    
    def get_train_loader(self, batch_size=10, shuffle=True):
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=10, shuffle=True
        )
        return train_loader