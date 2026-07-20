# FINE: Fast Function Interpolation via NEural NEtworks

`pyfine` provides a package for with tools for fast interpolation of smooth functions through Neural Networks.

If making use of it, plice cite the **paper**: https://arxiv.org/abs/2607.12953 .

## Installation for users
You can install pyfine by cloning the repository, and doing a pip install.
```bash
git clone git@github.com:LeeoBianchi/pyfine.git
cd pyfine
pip install .
```

## Usage example:

A new neural network can be initialized with a single line of code as
```
from pyfine.nn import FFNN

myNN = FFNN([3,16,8,4,1])
```
where the array [3,16,8,4,1] describes the shape of the network, where each element gives the number of nodes of each layer, and the first number, i.e. the width of the input layer, must of course match the number of free parameters of the function we intend to approximate.
A few other optional arguments are allowed, such as the activation function coupled to the hidden layers.

To generate a training dataset to target a scalar function `foo(a,b,c)`, it is convenient to use the specific `DatasetGenerator` class provided within `utils`, as shown in the brief example below.
```
from pyfine.utils import DatasetGenerator
from pyfine.utils import VectorScalarDataset

#define a function
def foo(a, b, c):
    return a**2 + 2*b**2 + 3*c**2 + 1

#sampling interval boundaries
lo = [-2, -1.5, -1]
hi = [ 2,  1.5,  1]

#number of samples
N = 100000

gen = DatasetGenerator(foo)
X, y = gen.generate_uniform(N, lo, hi)

dataset = VectorScalarDataset(X, y)
```
The resulting `X` and `y` are be `torch.tensors` of shape (N, 3), containing the sampled values of the parameters, and (N,), containing the corresponding target values, respectively.
The two tensor obtained are packed into a wrapper class, `VectorScalarDataset`, inherited from PyTorch's general dataset class, for a more convenient handling within the training routine.
To train the network on the dataset just created, it is enough to use the following few lines of code:
```
train_params = {
    "print_log"         : True,
    "max_epochs"        : 300,
    "train_batch_size"  : 512,
    "valid_batch_size"  : 4096,
    "best_model_outpath": 'my_NN.pth',
    }

myNN.fit(dataset, train_params)
```
where `train_params` is an optional dictionary specifying a series of parameters (here only a few are shown) used to override the default values and customize the training routine.
Throughout training, the model with the best training loss will be kept track of, and automatically saved on disk at the path specified.
Later it can be loaded with the constructor method
```
myNN = FFNN.from_file('my_NN.pth')
```
Lastly, the trained network can be used to process entire batches of M samples at once, defined as a tensor `X_m` of size (M,3).
```
M = 1000
X_m = torch.tensor(np.random.rand(M,3))
y_pred = myNN.predict(X_m)
```
The output `y_pred` is naturally a tensor of shape (M,), which contains the corresponding predicted values of `foo`.
