"""Train the notebook's four-point toy example. No dependencies required."""
import argparse
import random
from engine import MLP

def train(steps=100, seed=42):
    random.seed(seed)
    model = MLP(2, [4,4,1])
    xs = [[2.,3.],[-1.,2.5],[1.,1.],[1.,-1.]]
    ys = [1.,-1.,-1.,1.]
    for step in range(steps):
        loss = sum((model(x)-y)**2 for x,y in zip(xs,ys))
        for p in model.parameters(): p.grad = 0.
        loss.backward()
        for p in model.parameters(): p.data -= .05*p.grad
        if step % 20 == 0: print(f'{step:4d}  squared error {loss.data:.6f}')
    return sum((model(x).data-y)**2 for x,y in zip(xs,ys))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=100)
    args=parser.parse_args()
    if args.steps < 1: parser.error('--steps must be positive')
    print(f'Final toy training error: {train(args.steps):.6f}')
