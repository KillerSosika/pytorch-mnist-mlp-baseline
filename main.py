import argparse

argument_parser = argparse.ArgumentParser(description="PyTorch MNIST MLP Baseline")
argument_parser.add_argument("--data_path", type=str, default="./data", help="Path to the MNIST dataset")
argument_parser.add_argument("--batch_size", type=int, default=10, help="Batch size for training and testing")
argument_parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train the model")
argument_parser.add_argument("--learning_rate", type=float, default=0.01, help="Learning rate for the optimizer")
argument_parser.add_argument("--model", type=str, default="MLPModel", help="Model architecture to use (MLPModel or CNNModel)")

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim

import matplotlib.pyplot as plt

from data_setup import data_loader
from model import CNNModel, MLPModel
from train import train_model

def compare_models(mlp_model, cnn_model, data_loader, epochs, learning_rate):
    mlp_loss_history = []
    mlp_accuracy_history = []
    cnn_loss_history = []
    cnn_accuracy_history = []

    # Train and test MLP model
    mlp_optimizer = optim.SGD(mlp_model.parameters(), lr=learning_rate, momentum=0.5)
    mlp_trainer = train_model(mlp_model, data_loader, mlp_loss_history, mlp_accuracy_history, mlp_optimizer)
    cnn_optimizer = optim.SGD(cnn_model.parameters(), lr=learning_rate, momentum=0.5)
    cnn_trainer = train_model(cnn_model, data_loader, cnn_loss_history, cnn_accuracy_history, cnn_optimizer)
    
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        mlp_trainer.train(1)
        mlp_trainer.test()
        cnn_trainer.train(1)
        cnn_trainer.test()

    # Plot loss and accuracy for both models
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(mlp_loss_history, label='MLP Loss')
    plt.plot(cnn_loss_history, label='CNN Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(mlp_accuracy_history, label='MLP Accuracy')
    plt.plot(cnn_accuracy_history, label='CNN Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Test Accuracy Comparison')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.show()

if __name__ == "__main__":
    args = argument_parser.parse_args()
    default_data_path = args.data_path

    transforms = transforms

    loss_history = []
    accuracy_history = []

    train_dataset = datasets.MNIST(
    root=default_data_path,      # Directory where data will be stored  
    train=True,         # Load training data (60,000 samples)
    download=True,      # Automatically download if missing
    transform= transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    )
    
    if args.model == "MLPModel":
        model = MLPModel() 
    elif args.model == "CNNModel":
        model = CNNModel()
    elif args.model == "compare":
        mlp_model = MLPModel()
        cnn_model = CNNModel()
        data_loader = data_loader(default_data_path, transforms, train_dataset)
        compare_models(mlp_model, cnn_model, data_loader, epochs=args.epochs, learning_rate=args.learning_rate)
        exit()

    opt = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.5)

    data_loader = data_loader(default_data_path, transforms, train_dataset)
    train_model = train_model(model, data_loader, loss_history, accuracy_history, opt)
    train_model.train(epochs=args.epochs)
    train_model.test()


    plt.plot(train_model.loss_history)
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('training_loss.png')
    plt.show()
  
