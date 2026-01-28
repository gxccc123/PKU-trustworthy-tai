from __future__ import print_function
import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
import torchvision
from torchvision import transforms
from models.resnet import *
import math

parser = argparse.ArgumentParser(description='Two-Stage Adversarial Training: TRADES-CE + MART')
parser.add_argument('--batch-size', type=int, default=80)
parser.add_argument('--test-batch-size', type=int, default=80)
parser.add_argument('--epochs', type=int, default=2)
parser.add_argument('--weight-decay', type=float, default=3e-4)
parser.add_argument('--lr', type=float, default=0.012)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--no-cuda', action='store_true')
parser.add_argument('--epsilon', type=float, default=0.031)
parser.add_argument('--num-steps', type=int, default=13)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--log-interval', type=int, default=100)
parser.add_argument('--model-dir', default='./model-cifar-wideResNet')
parser.add_argument('--save-freq', type=int, default=1)
args = parser.parse_args()

# device & seed
device = torch.device("cuda" if (not args.no_cuda and torch.cuda.is_available()) else "cpu")
torch.manual_seed(args.seed)

# data transforms
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.5, scale=(0.02,0.33), ratio=(0.3,3.3))
])
transform_test = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(root='../data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
testset = torchvision.datasets.CIFAR10(root='../data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False)

# ---------- TRADES-CE components ----------
def trades_adv(model, x_natural, step_size, epsilon, perturb_steps):
    model.eval()
    # uniform start
    x_adv = (x_natural + torch.empty_like(x_natural).uniform_(-epsilon, epsilon)).clamp(0,1)
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = F.kl_div(
                F.log_softmax(model(x_adv), dim=1),
                F.softmax(model(x_natural), dim=1),
                reduction='batchmean')
        grad = torch.autograd.grad(loss_kl, x_adv)[0]
        x_adv = (x_adv + step_size * grad.sign()).clamp(x_natural - epsilon, x_natural + epsilon).clamp(0,1).detach()
    model.train()
    return x_adv

def loss_trades_ce(model, x_natural, y, beta, step_size, epsilon, perturb_steps):
    x_adv = trades_adv(model, x_natural, step_size, epsilon, perturb_steps)
    nat_out = model(x_natural)
    adv_out = model(x_adv)
    loss_nat = F.cross_entropy(nat_out, y, label_smoothing=0.05)
    loss_kl  = F.kl_div(F.log_softmax(adv_out, dim=1), F.softmax(nat_out, dim=1), reduction='batchmean')
    return loss_nat + beta * loss_kl

# ---------- MART components ----------
def mart_loss(model, x_natural, y, epsilon, perturb_steps, beta, lam):
    step_size = epsilon / perturb_steps
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    # generate adversarial example
    model.eval()
    x_adv = (x_natural + 0.001*torch.randn_like(x_natural)).clamp(0,1)
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        logits_adv = model(x_adv)
        loss_ce = F.cross_entropy(logits_adv, y)
        grad = torch.autograd.grad(loss_ce, x_adv)[0]
        x_adv = (x_adv + step_size * grad.sign()).clamp(x_natural - epsilon, x_natural + epsilon).clamp(0,1).detach()
    model.train()
    # compute losses
    logits_adv = model(x_adv)
    logits_nat = model(x_natural).detach()
    adv_ce = F.cross_entropy(logits_adv, y, reduction='none')
    prob_nat = F.softmax(logits_nat, dim=1)
    true_prob = prob_nat.gather(1, y.unsqueeze(1)).squeeze(1)
    weight = 1.0 - true_prob
    loss_adv = (weight * adv_ce).mean()
    loss_robust = criterion_kl(F.log_softmax(logits_adv, dim=1), prob_nat)
    return loss_adv + beta * loss_robust + lam * ((1-true_prob)*0).mean()  # lam unused for simplicity

# ---------- Evaluation ----------
def eval_train(model, device, loader):
    model.eval()
    loss_sum, correct = 0,0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            out = model(data)
            loss_sum += F.cross_entropy(out, target, reduction='sum').item()
            correct += out.max(1)[1].eq(target).sum().item()
    acc = 100.*correct/len(loader.dataset)
    print(f'Train | Loss {loss_sum/len(loader.dataset):.4f} | Acc {acc:.2f}%')

def eval_test(model, device, loader):
    model.eval()
    loss_sum, correct = 0,0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            out = model(data)
            loss_sum += F.cross_entropy(out, target, reduction='sum').item()
            correct += out.max(1)[1].eq(target).sum().item()
    acc = 100.*correct/len(loader.dataset)
    print(f'Test  | Loss {loss_sum/len(loader.dataset):.4f} | Acc {acc:.2f}%')

# ---------- White-box eval (unchanged) ----------
# (keep the existing _pgd_whitebox and eval_adv_test_whitebox from original script)

# ---------- Main ----------
def main():
    start = time.time()
    model = ResNet18().to(device)
    total = sum(p.numel() for p in model.parameters())/1e6
    print(f'Params: {total:.2f}M')
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    def _pgd_whitebox(model,
                      X,
                      y,
                      epsilon=0.031,
                      num_steps=3,
                      step_size=0.0157):
        out = model(X)
        err = (out.data.max(1)[1] != y.data).float().sum()
        X_pgd = Variable(X.data, requires_grad=True)
        for _ in range(num_steps):
            opt = optim.SGD([X_pgd], lr=1e-3)
            opt.zero_grad()
            with torch.enable_grad():
                loss = nn.CrossEntropyLoss()(model(X_pgd), y)
            loss.backward()
            eta = step_size * X_pgd.grad.data.sign()
            X_pgd = Variable(X_pgd.data + eta, requires_grad=True)
            eta = torch.clamp(X_pgd.data - X.data, -epsilon, epsilon)
            X_pgd = Variable(X.data + eta, requires_grad=True)
            X_pgd = Variable(torch.clamp(X_pgd, 0, 1.0), requires_grad=True)
        err_pgd = (model(X_pgd).data.max(1)[1] != y.data).float().sum()
        print('err pgd (white-box): ', err_pgd)
        return err, err_pgd

    def eval_adv_test_whitebox(model, device, test_loader):
        """
        evaluate model by white-box attack
        """
        model.eval()
        robust_err_total = 0
        natural_err_total = 0

        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            # pgd attack
            X, y = Variable(data, requires_grad=True), Variable(target)
            err_natural, err_robust = _pgd_whitebox(model, X, y)
            robust_err_total += err_robust
            natural_err_total += err_natural
        robust_acc = (len(testset)-robust_err_total)/len(testset)
        clean_acc = (len(testset)-natural_err_total)/len(testset)
        print('natural_accuracy: ', clean_acc)
        print('robustness: ', robust_acc)

    # Stage 1: TRADES-CE (1 epoch)
    print('=== Stage 1: TRADES-CE Training ===')
    beta1, steps1 = 6, 7
    step1 = args.epsilon / steps1
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = loss_trades_ce(model, data, target, beta1, step1, args.epsilon, steps1)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print(f'T1 [{batch_idx*len(data)}/{len(train_loader.dataset)}] Loss:{loss.item():.4f}')
    eval_train(model, device, train_loader)
    eval_test(model, device, test_loader)
    print('=== Stage 1 Completed ===\n')

    # Stage 2: MART (epoch 2)
    print('=== Stage 2: MART Training ===')
    beta2, lam2, steps2 = 5, 0.5, args.num_steps
    for epoch in range(2, args.epochs+1):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = mart_loss(model, data, target, args.epsilon, steps2, beta2, lam2)
            loss.backward()
            optimizer.step()
            if batch_idx % args.log_interval == 0:
                print(f'T2 E{epoch}[{batch_idx*len(data)}/{len(train_loader.dataset)}] Loss:{loss.item():.4f}')
        eval_train(model, device, train_loader)
        eval_test(model, device, test_loader)
    print('=== Stage 2 Completed ===')

    # final white-box eval
    eval_adv_test_whitebox(model, device, test_loader)
    print('Total Time:', time.time()-start)

if __name__ == '__main__':
    main()
