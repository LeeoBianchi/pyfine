import torch
import time
import numpy as np
from scipy.stats import qmc
from joblib import Parallel, delayed
from torch.utils.data import Dataset

class VectorScalarDataset(Dataset):
    """
        Dataset class useful for packing the dataset tensors.
    """
    def __init__(self, X:torch.Tensor, y:torch.Tensor, device:str = 'cpu', double_prec:bool=False):
        """
        Initializes a VectorScalarDataset class useful for packing the dataset tensors.

        X: Tensor of shape (N, p) — inputs
        y: Tensor of shape (N,)   — scalar targets
        """
        self.X = X.double().to(device) if double_prec else X.float().to(device)
        self.y = y.double().to(device) if double_prec else y.float().to(device)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
    def to(self, *args, **kwargs):
        """
        Mimics nn.Module.to() by moving underlying tensors to a device/dtype.
        """
        self.X = self.X.to(*args, **kwargs)
        self.y = self.y.to(*args, **kwargs)
        return self
    
    @property
    def device(self):
        return self.X.device


class EarlyStopping:
    def __init__(self, patience:int=5, min_delta:float=1e-10, min_epoch:int=20):
        """
        Early-stopping tool useful for interrupting the training automatically when a the loss plateau is reached.

        Args:
            patience (int): How many epochs to wait after last time loss improved.
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            min_delta (int): Minimum epoch to reach before stopping.
        """
        self.patience   = patience
        self.min_delta  = min_delta
        self.min_epoch  = min_epoch
        self.i_epoch    = 0
        self.counter    = 0
        self.best_loss  = None
        self.stop = False

    def __call__(self, val_loss):
        self.i_epoch += 1
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if (self.counter >= self.patience) and (self.i_epoch >= self.min_epoch):
                self.stop = True
        else:
            self.best_loss  = val_loss
            self.counter    = 0


class FastTensorDataLoader:
    """
    A custom DataLoader-like object for a set of tensors, recommended when both 
    the model and the dataset fit into the GPU's VRAM.

    It operates directly on tensors avoiding the multiprocessing overhead 
    and indexing bottlenecks of standard DataLoaders.
    """
    def __init__(self, *tensors, batch_size=32, shuffle=False):
        """
        Initialize a FastTensorDataLoader.
        
        Args:
            *tensors: PyTorch tensors to load. (e.g., X_train, y_train)
                Ssame length in the first dimension is required.
            batch_size: Batch size to use.
            shuffle: If True, shuffle the data at the start of each epoch.
        """
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors), "All tensors must have the same number of rows."
        self.tensors = tensors
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Calculate total number of batches (accounting for a smaller final batch)
        self.num_batches = (self.dataset_len + self.batch_size - 1) // self.batch_size

    @property
    def device(self):
        return self.tensors[0].device
    
    @property
    def dataset_len(self):
        return self.tensors[0].shape[0]

    def __iter__(self):
        # This triggers at the start of every 'for' loop (every epoch)
        if self.shuffle:
            indices = torch.randperm(self.dataset_len, device=self.device)
        else:
            indices = None

        # Yield batches one by one
        for i in range(self.num_batches):
            start_idx = i * self.batch_size
            end_idx = min(start_idx + self.batch_size, self.dataset_len)

            if indices is not None:
                batch_indices = indices[start_idx:end_idx]
                yield tuple(t[batch_indices] for t in self.tensors)
            else:
                yield tuple(t[start_idx:end_idx] for t in self.tensors)

    def __len__(self):
        return self.num_batches

    @property
    def dataset(self):
        """Mimics the .dataset attribute of PyTorch DataLoader for len() compatibility."""
        class DatasetMock:
            def __init__(self, length): self.length = length
            def __len__(self): return self.length
        return DatasetMock(self.dataset_len)


class DatasetGenerator:
    """
    Takes care of generating efficiently through parallel multiprocessing a dataset to train a
    neural network to approximate a function f.
    """
    def __init__(self, f:callable, double_prec = False):
        self.f = f
        self.dtype = torch.float64 if double_prec else torch.float32

    def _process_batch(self, batch, extra_args):
        n_batch = batch.shape[0]
        t0 = time.time()
        batch_vals = []
        for i in range(n_batch):
            # Extract the samples for this specific iteration
            p = batch[i,:]
            res = self.f(*p, *extra_args) if extra_args is not None else self.f(*p)
            batch_vals.append(res)
        dt = time.time() - t0
        print(f"Batch done, time per sample: {(dt/n_batch):.3f} s")
        return torch.tensor(batch_vals, dtype=torch.float64)
    
    def generate_uniform(self, 
                n:int, 
                low_bounds:np.typing.NDArray, 
                upp_bounds:np.typing.NDArray, 
                n_batches, n_cores:int=-1, extra_args=None):
        """
        Generates a training dataset composed by `n` uniformly distributed samples within the 
        given `samp_intervals` and the corresponding targets given by the values of f.

        Arguments:
        - n (int): number of samples to generate.
        - low_bounds: Array-like of the same length as the number of parameters f depends on, in the correct order
        - upp_bounds: Array-like of the same length as the number of parameters f depends on, in the correct order
        - nbatches: number of batches to generate the dataset in parallel. Useful if the call of f is slow.
        - ncores: number of cores to generate the dataset in parallel. Useful if the call of f is slow.
        - extra_args: iterable with extra fixed arguments for f.

        Returns:
        - X: samples for the parameters, the inputs for the network to be trained on.
        - y: the corresponding values of f, the targets for the network to be trained on.
        """
        assert len(low_bounds) == len(upp_bounds), "boundaries arrays must match in length"
        ndim = len(low_bounds)
        raw_samples = np.random.uniform(0.0, 1.0, size=(n, ndim))
        samples = low_bounds + (upp_bounds - low_bounds) * raw_samples
        batches = np.array_split(samples, n_batches)
        t0 = time.time()
        results = Parallel(n_jobs=n_cores)(
                delayed(self._process_batch)(batch, extra_args) 
                for batch in batches
            )
        dt = time.time() - t0
        print(f"Dataset generated, total time per sample: {dt/n:.6f} s")
        X = torch.from_numpy(samples)
        y = torch.cat(results)
        return X, y
    
    def generate_sobol(self, 
                m:int, 
                low_bounds:np.typing.NDArray, 
                upp_bounds:np.typing.NDArray, 
                n_batches, n_cores:int=-1, extra_args=None):
        """
        Employs a Quasi-Monte Carlo Sobol sequence sampler to generate a training dataset composed 
        by 2**m samples of the parameters of f within the given `samp_intervals`,
          and the corresponding targets given by the values of f.
        It is useful to cover efficiently high-dimensional spaces.

        Arguments:
        - m (int): exponent of 2 to give the numer of samples to generate: 2**m.
        - low_bounds: Array-like of the same length as the number of parameters f depends on, in the correct order
        - upp_bounds: Array-like of the same length as the number of parameters f depends on, in the correct order
        - nbatches: number of batches to generate the dataset in parallel. Useful if the call of f is slow.
        - ncores: number of cores to generate the dataset in parallel. Useful if the call of f is slow.
        - extra_args: iterable with extra fixed arguments for f.

        Returns:
        - X: samples for the parameters, the inputs for the network to be trained on.
        - y: the corresponding values of f, the targets for the network to be trained on.
        """
        assert len(low_bounds) == len(upp_bounds), "boundaries arrays must match in length"
        ndim = len(low_bounds)

        sampler = qmc.Sobol(d=ndim, scramble=True)
        raw_samples = sampler.random_base2(m=m)
        samples = qmc.scale(raw_samples, low_bounds, upp_bounds)
        batches = np.array_split(samples, n_batches)
        t0 = time.time()
        results = Parallel(n_jobs=n_cores)(
                delayed(self._process_batch)(batch, extra_args) 
                for batch in batches
            )
        dt = time.time() - t0
        print(f"Dataset generated, total time per sample: {dt/2**m:.6f} s")
        X = torch.from_numpy(samples)
        y = torch.cat(results)
        return X, y