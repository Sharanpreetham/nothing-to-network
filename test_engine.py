import unittest
from engine import Value
from demo import train

class EngineTests(unittest.TestCase):
    def test_reused_node_accumulates_gradients(self):
        x=Value(3.)
        y=x*x+x
        y.backward()
        self.assertAlmostEqual(x.grad,7.)
    def test_tanh_gradient_matches_finite_difference(self):
        x=Value(.7); y=(x*x+2*x).tanh(); y.backward()
        import math
        f=lambda z: math.tanh(z*z+2*z)
        self.assertAlmostEqual(x.grad,(f(.700001)-f(.699999))/.000002,places=7)
    def test_large_tanh_does_not_overflow(self):
        self.assertEqual(Value(1000).tanh().data,1.)
    def test_toy_training_converges(self):
        self.assertLess(train(100),.05)

if __name__=='__main__': unittest.main()
