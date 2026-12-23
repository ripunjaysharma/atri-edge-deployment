import torch
from optim import SGD, Adam, NAdam

def run(my_cls, ref_cls, **kw):
    torch.manual_seed(42)
    w1 = torch.randn(5, 3, requires_grad=True)    #creating identical starting weights
    w2 = w1.detach().clone().requires_grad_(True)
    item = torch.randn(8, 3)
    mine = my_cls([w1], **kw)   #initializing both optimzers
    ref = ref_cls([w2], **kw)
    for _ in range(10):
        for w, opt in ((w1, mine), (w2, ref)):
            opt.zero_grad()        #clearing prev gradients
            (w @ item.T).pow(2).mean().backward()
            opt.step()
    return (w1 - w2).abs().max().item()

if __name__ == "__main__":
    print("SGD  ", run(SGD, torch.optim.SGD, lr=0.05, momentum=0.9, weight_decay=5e-4))
    print("Adam ", run(Adam, torch.optim.Adam, lr=1e-3, weight_decay=5e-4))
    print("NAdam", run(NAdam, torch.optim.NAdam, lr=2e-3, weight_decay=5e-4))