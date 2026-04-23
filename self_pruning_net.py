import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
import json
import math

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        
        # Start gate_scores at 0.5 so sigmoid(0.5) ~ 0.62
        nn.init.constant_(self.gate_scores, 0.5)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return nn.functional.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)

class PrunableNN(nn.Module):
    def __init__(self):
        super(PrunableNN, self).__init__()
        self.flatten = nn.Flatten()
        
        # CIFAR-10 is 3x32x32 = 3072
        self.layer1 = PrunableLinear(3072, 512)
        self.relu1 = nn.ReLU()
        self.layer2 = PrunableLinear(512, 256)
        self.relu2 = nn.ReLU()
        self.out_layer = PrunableLinear(256, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        x = self.out_layer(x)
        return x

    def get_all_gates(self):
        return torch.cat([
            self.layer1.get_gates().view(-1),
            self.layer2.get_gates().view(-1),
            self.out_layer.get_gates().view(-1)
        ])

def train_and_eval(lmbda, epochs=5, device='cpu'):
    print(f"\n--- Training with lambda={lmbda} ---")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=256, shuffle=True, num_workers=0)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=256, shuffle=False, num_workers=0)

    model = PrunableNN().to(device)
    criterion = nn.CrossEntropyLoss()
    
    # Separate parameters so gate_scores can learn faster
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    
    optimizer = optim.Adam([
        {'params': weight_params, 'lr': 0.001},
        {'params': gate_params, 'lr': 0.05}
    ])
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            cls_loss = criterion(outputs, labels)
            
            sparsity_loss = torch.sum(model.get_all_gates())
            
            loss = cls_loss + lmbda * sparsity_loss
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(trainloader):.4f}")
        
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    test_acc = 100 * correct / total
    all_gates = model.get_all_gates().detach().cpu()
    sparsity_level = 100 * torch.mean((all_gates < 0.05).float()).item()
    
    print(f"Test Accuracy: {test_acc:.2f}%, Sparsity Level: {sparsity_level:.2f}%")
    return test_acc, sparsity_level, all_gates

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    lambdas = [0.0, 0.0005, 0.001]
    results = []
    
    best_lambda = None
    best_score = -1
    best_gates = None
    
    for lmbda in lambdas:
        acc, spars, gates = train_and_eval(lmbda, epochs=5, device=device)
        results.append({'lambda': lmbda, 'accuracy': acc, 'sparsity': spars})
        
        # simple heuristic for best model: decent accuracy & high sparsity
        score = acc * (spars + 0.1)
        if score > best_score:
            best_score = score
            best_lambda = lmbda
            best_gates = gates
            
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    plt.figure(figsize=(10, 6))
    plt.hist(best_gates.numpy(), bins=50, range=(0,1), alpha=0.75, color='blue')
    plt.title(f'Gate Values Distribution (Best Model, lambda={best_lambda})')
    plt.xlabel('Gate Value')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('gate_distribution.png')
    print("Saved gate_distribution.png")

if __name__ == '__main__':
    main()
