# Nothing to Network

![Nothing to Network — A neural network, one derivative at a time.](docs/banner.svg)

A scalar automatic-differentiation engine and multilayer perceptron built in plain Python. Follow a value through the forward pass, accumulate gradients through a computation graph, and train a tiny nonlinear model.

**[Explore the visual demo](docs/index.html)** · **[Read the notebook](MultiLayerPerceptron.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

The browser explorer runs locally: download this repository, then open `docs/index.html`. GitHub displays HTML source rather than executing it. The explorer is an educational companion; its toy examples are labelled separately from notebook results.

## What is implemented

The `Value` class implements addition, multiplication, powers, ReLU and tanh. A reverse topological traversal accumulates gradients, including repeated uses of the same value. `Neuron`, `Layer` and `MLP` compose these primitives.

## Run it

Use Python 3.12 in a virtual environment. From this repository's root:

```shell
python demo.py --steps 100
python -m unittest -v
```

The core command needs only the Python standard library. For the notebook, install `requirements.txt` and open it with JupyterLab.

## Evidence and limits

The included four-point training task is a toy demonstration. The tests compare derivatives to finite differences and check gradient accumulation. It is not an accuracy benchmark.

This is an educational scalar engine. It does not implement tensor kernels or GPU acceleration. The older GIF records an earlier interface; the runnable demo here is the Python script and browser explorer.

![Earlier training visualization](Training_Visualization.gif)

## A useful question to explore

**How do shared graph nodes accumulate gradients correctly?** The source and visual explorer show the mechanics behind the answer.

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
