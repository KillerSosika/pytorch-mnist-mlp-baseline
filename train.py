import torch
from torch.utils.data import DataLoader 
import torch.nn.functional as F


class train_model:
    def __init__(self, model,DataLoader, loss_history, accuracy_history, opt):
        self.model = model
        self.data_loader = DataLoader
        self.loss_history = loss_history
        self.accuracy_history = accuracy_history
        self.opt = opt

    def train(self, epochs):
        self.model.train()

        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(self.data_loader.get_train_loader()):
                self.opt.zero_grad()
                output = self.model(data)
                loss = F.nll_loss(output, target)
                loss.backward()
                self.loss_history.append(loss.item())
                self.opt.step()

                if batch_idx % 100 == 0:
                    print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        epoch, batch_idx * len(data), len(self.data_loader.get_train_loader().dataset),
                        100. * batch_idx / len(self.data_loader.get_train_loader()), loss.item()))
                
    def test(self):
        self.model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.data_loader.test_loader():
                output = self.model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
                pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(self.data_loader.test_loader().dataset)
        accuracy = 100. * correct / len(self.data_loader.test_loader().dataset)
        self.accuracy_history.append(accuracy)

        print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
            test_loss, correct, len(self.data_loader.test_loader().dataset),
            accuracy))