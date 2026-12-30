# Nothing to Network

![A computation graph for x squared plus 3x, with both derivative paths contributing to 2x plus 3](docs/cover.png)

A scalar automatic-differentiation engine and multilayer perceptron built in plain Python. Follow a value through the forward pass, accumulate gradients through a computation graph, and train a tiny nonlinear model.

**[Open the browser explorer](https://sharanpreetham.github.io/nothing-to-network/)** · **[Read the notebook](MultiLayerPerceptron.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

The explorer uses small examples you can change and replay. Nothing to install.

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

<details>
<summary>Change the learning rate and train again</summary>

Watch the four sample points and the loss curve together. A shared input accumulates a contribution from every downstream use.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.

## License

[MIT](LICENSE)
