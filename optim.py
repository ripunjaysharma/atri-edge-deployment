import math

import torch


def cosine_lr(base_lr, epoch, total_epochs):  #setting the learning rate chedular
    return 0.5 * base_lr * (     # cosine annealing
        1 + math.cos(math.pi * epoch / total_epochs)
    )

# setting the sgd optimizer
class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0): # constructor for sgd optimizer
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.bufs = [None] * len(self.params)

    def zero_grad(self):  #clearing prevous gradients
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):     
        for counter, p in enumerate(self.params):
            if p.grad is None:
                continue   #skip parametrs that have no gradients

            g = p.grad

            if self.weight_decay != 0:
                g = g + self.weight_decay * p  #adding weight decay
#adding momentum to the optimzers
            if self.momentum != 0:
                if self.bufs[counter] is None:
                    self.bufs[counter] = g.clone()   
                else:
                    self.bufs[counter].mul_(self.momentum).add_(g)

                g = self.bufs[counter]

            p.sub_(self.lr * g)

#optimizer 2
class Adam:
    def __init__( #constructor
        self,
        params,
        lr,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.limit = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):      #clearing prevous gradients
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):    #
        self.t += 1
   #bias correction
        bc1 = 1 - self.beta1 ** self.t
        bc2 = 1 - self.beta2 ** self.t

        for counter, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad

            if self.weight_decay != 0:
                g = g + self.weight_decay * p
#calculating first running gradients
            self.limit[counter].mul_(self.beta1).add_(
                g, alpha=1 - self.beta1
            )
#running weighted average of squared gradients
            self.v[counter].mul_(self.beta2).addcmul_(
                g, g, value=1 - self.beta2
            )

            denom = (self.v[counter] / bc2).sqrt() + self.eps

            p.sub_(
                (self.lr / bc1) * self.limit[counter] / denom
            )


class NAdam:
    def __init__(   #constructor
        self,
        params,
        lr,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        momentum_decay=4e-3,   #declaring momentum decay
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum_decay = momentum_decay
        self.limit = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0
        self.mu_product = 1.0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1

        bc2 = 1 - self.beta2 ** self.t
            #Calculate current and next momentum
        mu = self.beta1 * (
            1 - 0.5 * 0.96 ** (self.t * self.momentum_decay)
        )

        mu_next = self.beta1 * (
            1 - 0.5 * 0.96 ** ((self.t + 1) * self.momentum_decay)
        )
#Track accumulated momentum coefficients
        self.mu_product *= mu

        for counter, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad

            if self.weight_decay != 0:
                g = g + self.weight_decay * p

            self.limit[counter].mul_(self.beta1).add_(
                g, alpha=1 - self.beta1
            )

            self.v[counter].mul_(self.beta2).addcmul_(
                g, g, value=1 - self.beta2
            )

            denom = (self.v[counter] / bc2).sqrt() + self.eps
#Update weights using two contributions
            p.sub_(
                self.lr * (1 - mu)
                / (1 - self.mu_product)
                * g / denom
            )

            p.sub_(
                self.lr * mu_next
                / (1 - self.mu_product * mu_next)
                * self.limit[counter] / denom
            )