import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import random_split
from copy import deepcopy
import time
from pyfine.utils import VectorScalarDataset, FastTensorDataLoader

class FFNN(nn.Module):
    """
    Description:
    ------------
        Wrapper class for a Feed Forward neural network designed for interpolating
        smooth functions.

    Attributes:
    ------------
        - dimensions (tuple[int]): A list of positive integers, which specifies the
            number of nodes in each of the networks layers. The first integer in the array
            defines the number of nodes in the input layer, the second integer defines number
            of nodes in the first hidden layer and so on until the last number, which
            specifies the number of nodes in the output layer.
        - hidden_func (Callable): The activation function for the hidden layers, ReLU by default.
        - normalize_out (bool): if the targets should be normalized internally or not. True by default. 
        - normalize_in (bool): if the inputs should be normalized internally or not. True by default. 
        - seed: allows to set the seed for reproducibility.
    """

    def __init__(
        self,
        dimensions: tuple[int],
        hidden_func:callable=torch.relu,
        normalize_out:bool=True,
        normalize_in:bool=True,
        seed=None
        ):
        self._set_seed(seed)
        #NN
        super(FFNN, self).__init__()
        assert len(dimensions) >= 2, "NN must have at least one input and output layer"
        for l_i in range(len(dimensions)-1):
            setattr(self, f"l_{l_i}", nn.Linear(dimensions[l_i], dimensions[l_i+1]))
        #params
        self.hidden_func    = hidden_func
        self.dimensions     = dimensions
        self.normalize_out  = normalize_out
        self.normalize_in   = normalize_in
        self.best_val_loss  = 1e10
        self.optimizer      = None
        self.train_losses   = None
        self.valid_losses   = None
        self.valid_mres     = None
        self.lr_s           = None
        self.register_buffer('X_mean', torch.zeros(dimensions[0]))
        self.register_buffer('X_std',  torch.ones(dimensions[0]))
        self.register_buffer('y_mean', torch.tensor(0.0))
        self.register_buffer('y_std',  torch.tensor(1.0))

    @property
    def flops(self):
        count = 0
        for l_i in range(len(self.dimensions)-1):
            count += 2*self.dimensions[l_i] * self.dimensions[l_i+1]
        return count

    @property
    def num_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @property
    def nlayers(self):
        return len(self.dimensions) - 1
    
    @property
    def device(self):
        return next(self.parameters()).device
        
    @classmethod
    def from_file(cls, path):
        sd = torch.load(path, weights_only=False)
        model = cls(dimensions = sd.pop('dimensions'))
        model.load_state_dict(sd)
        return model

    def forward(self, x):
        for l_i in range(self.nlayers-1):
            x = self.hidden_func(getattr(self, f"l_{l_i}")(x))

        #output layer
        x = getattr(self, f"l_{self.nlayers-1}")(x)
        return x.squeeze(-1) if self.dimensions[-1] == 1 else x

    def _set_seed(self, seed):
        self.seed = seed
        if seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            random.seed(self.seed)

    def reset_parameters(self):
        for l_i in range(len(self.dimensions)-1):
            getattr(self, f"l_{l_i}").reset_parameters()

    def state_dict(self, **kwargs):
        sd = super().state_dict(**kwargs)
        sd['dimensions']    = self.dimensions
        sd['hidden_func']   = self.hidden_func
        sd['train_losses']  = self.train_losses
        sd['valid_losses']  = self.valid_losses
        sd['valid_mres']    = self.valid_mres
        sd['lr_s']          = self.lr_s
        sd['normalize_out'] = self.normalize_out
        sd['normalize_in']  = self.normalize_in
        sd['best_val_loss'] = self.best_val_loss
        sd['seed']          = self.seed
        return sd

    def save(self, path:str):
        torch.save(self.state_dict(), path)
    
    def load_state_dict(self, state_dict:dict, strict:bool=True):
        self.dimensions     = state_dict.pop('dimensions', self.dimensions)
        self.hidden_func    = state_dict.pop('hidden_func', self.hidden_func)
        self.train_losses   = state_dict.pop('train_losses', [])
        self.valid_losses   = state_dict.pop('valid_losses', [])
        self.valid_mres     = state_dict.pop('valid_mres', [])
        self.lr_s           = state_dict.pop('lr_s', [])
        self.normalize_out  = state_dict.pop('normalize_out', True)
        self.normalize_in   = state_dict.pop('normalize_in', True)
        self.best_val_loss  = state_dict.pop('best_val_loss', 1e10)
        self._set_seed(state_dict.pop('seed', None))
        super().load_state_dict(state_dict, strict=strict)

    def load(self, path:str):
        self.load_state_dict(torch.load(path, weights_only=False), strict=True)

    def fit(
        self,
        dataset:VectorScalarDataset,
        train_params:dict,
        val_dataset=None
        ):
        """
        fits the model on a dataset training the underlying NN. The dataset is authomatically split
        into training and validation datasets.
        """
        #set devices
        device = train_params.get("model_device", torch.device('cpu'))
        data_device = train_params.get("data_device", torch.device('cpu'))
        self.to(device)
        dataset.to(data_device)
        double_prec = train_params.get("double_prec", False)
        if double_prec:
            self.double()
        if self.normalize_out:
            mean_tensor = dataset.y.mean()
            std_tensor = dataset.y.std().clamp(min=1e-20)
            dataset.y  = (dataset.y - mean_tensor) / std_tensor
            self.register_buffer('y_mean', mean_tensor.to(self.device))
            self.register_buffer('y_std', std_tensor.to(self.device))
        if self.normalize_in:
            mean_tensor = dataset.X.mean(dim=0)
            std_tensor = dataset.X.std(dim=0).clamp(min=1e-20)
            dataset.X  = (dataset.X - mean_tensor) / std_tensor
            self.register_buffer('X_mean', mean_tensor.to(self.device))
            self.register_buffer('X_std', std_tensor.to(self.device))
        resume              = train_params.get("resume", False)
        MPI_rank            = train_params.get("MPI_rank", None)
        print_log           = train_params.get("print_log", True)
        max_epochs          = train_params.get("max_epochs", 400)
        train_batch_size    = train_params.get("train_batch_size", 256)
        valid_batch_size    = train_params.get("valid_batch_size", 1024)
        loss_criterion      = train_params.get("loss_criterion", nn.HuberLoss())
        optimizer           = train_params.get("optimizer", optim.Adam(self.parameters(), 1e-3))
        plot_outpath        = train_params.get("plot_outpath", None)
        #if the dataset is on GPU already then nworkers >0 will crash
        num_workers         = train_params.get("num_workers", 0) if dataset.device == torch.device('cpu') else 0
        best_model_outpath  = train_params.get("best_model_outpath", None)
        validation_rel_size = train_params.get("validation_rel_size", 0.2)
        early_stopper       = train_params.get("early_stopper", None)
        scheduler           = train_params.get("scheduler", 
                                               torch.optim.lr_scheduler.CosineAnnealingLR(
                                                    optimizer,
                                                    T_max=max_epochs,
                                                    eta_min=1e-4
                                                ))
        if print_log:
            print(f"{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''} Training on "+\
                  f"device {self.device} with dataset on device {dataset.device}")
        if resume:
            assert self.train_losses is not None, "Can not resume an unstarted training."
        else:
            self.reset_parameters()
            self.train_losses   = []
            self.valid_losses   = []
            self.valid_mres     = []
            self.lr_s           = []
            self.best_val_loss  = 1e10
            best_epoch          = 0

        if val_dataset is None:
            len_tot                     = len(dataset)
            val_size                    = int(validation_rel_size * len_tot)
            train_size                  = len_tot - val_size
            train_dataset, val_dataset  = random_split(dataset, [train_size, val_size])
        else:
            train_dataset = dataset
            print(f"{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''} Provided" +\
                  f"traning/validation datasets relative size {len(val_dataset)/len(dataset):.2f}")
            # print(f"{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''}" +\
            #       f"Starting training with parameters {train_params}")

        if self.device.type == 'cuda' and dataset.device.type == 'cuda':
            train_loader = FastTensorDataLoader(
                train_dataset.dataset.X,
                train_dataset.dataset.y,
                batch_size = train_batch_size,
                shuffle = True
            )
            val_loader = FastTensorDataLoader(
                train_dataset.dataset.X,
                train_dataset.dataset.y,
                batch_size = valid_batch_size,
                shuffle = False
            )
        else:
            train_loader = torch.utils.data.DataLoader(
                train_dataset, 
                batch_size          = train_batch_size, 
                num_workers         = num_workers,
                pin_memory          = False if dataset.device.type == 'cuda' else False,
                persistent_workers  = True if num_workers > 0 else False,
                prefetch_factor     = 4 if num_workers > 0 else None,
                shuffle             = True)
            val_loader  = torch.utils.data.DataLoader(
                val_dataset, 
                batch_size          = valid_batch_size, 
                num_workers         = num_workers,
                pin_memory          = False if dataset.device.type == 'cuda' else False,
                persistent_workers  = True if num_workers > 0 else False,
                prefetch_factor     = 4 if num_workers > 0 else None,
                shuffle             = False,
                drop_last           = True)

        try:
            for epoch in range(max_epochs):
                # --- Training ---
                t0 = time.time_ns()
                self.train()
                total_train_loss = 0.0

                for X_batch, y_batch in train_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)

                    optimizer.zero_grad()
                    preds = self(X_batch)
                    loss  = loss_criterion(preds, y_batch)
                    loss.backward()
                    #print("GRADS at l0: ",self.l_0.weight.grad.abs().mean().item())
                    total_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                    if total_norm > 5.0: 
                       print(f"Clipping occurred! Original norm: {total_norm}")
                    optimizer.step()

                    total_train_loss += loss.item() * len(y_batch)
                self.lr_s.append(optimizer.param_groups[0]['lr'])

                # --- Validation ---
                self.eval()
                total_val_loss = 0.0
                total_val_mres = 0.0

                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch = X_batch.to(device)
                        y_batch = y_batch.to(device)

                        preds = self(X_batch)
                        loss  = loss_criterion(preds, y_batch)
                        total_val_loss += loss.item() * len(y_batch)
                        total_val_mres += torch.mean(torch.abs(preds - y_batch)).item() * len(y_batch)

                
                avg_train_loss = total_train_loss / len(train_loader.dataset)
                avg_val_loss   = total_val_loss   / len(val_loader.dataset)
                avg_val_mres = total_val_mres / len(val_loader.dataset)
                self.train_losses.append(avg_train_loss)
                self.valid_losses.append(avg_val_loss)
                self.valid_mres.append(avg_val_mres)

                scheduler.step(avg_val_loss)
                
                if avg_val_loss < self.best_val_loss:
                    self.best_val_loss = avg_val_loss
                    best_epoch = epoch
                    best_val_sd = deepcopy(self.state_dict())
                    if best_model_outpath is not None:
                        self.cpu()
                        self.save(best_model_outpath)
                        self.to(device)
                        
                if early_stopper is not None:
                    early_stopper(avg_val_loss)
                    if early_stopper.stop:
                        print(f"{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''}" +\
                              "Plateau reached. Early stopping applied.")
                        break
                if print_log:
                    print(f"{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''}" +\
                          f"Epoch {epoch+1}: train={avg_train_loss:.2e}  val={avg_val_loss:.2e}" +\
                            f"lr={self.lr_s[-1]:.2e}  wall time={(time.time_ns()-t0)/1e9:.1f} s")
                if plot_outpath is not None:
                    self.plot_training(out_path=plot_outpath, max_epochs=(epoch//100 +1)*100)
        except KeyboardInterrupt:
            print(f"\n{('Rank '+str(MPI_rank)+' - ') if MPI_rank is not None else ''} "+\
                  f"Training interrupted. Freezing model at best epoch {best_epoch+1} "+\
                    f"with val loss {self.best_val_loss:.2e}.")
        finally:
            self.load_state_dict(best_val_sd)


    def plot_training(self, out_path=None, max_epochs=None, MPI_rank=None):
        if (self.train_losses is None) or (self.valid_losses is None):
            raise RuntimeError("Model has not been trained yet.")
        else:
            num_epochs = len(self.train_losses)
            plt.figure(figsize=(10,6))
            plt.title(f"Training - NN architecture: {self.dimensions}, FLOPs: {self.flops}")
            plt.plot(np.arange(1, num_epochs+1), self.train_losses, label="Train loss", color='steelblue')
            plt.plot(np.arange(1, num_epochs+1), self.valid_losses, label="Validation loss", color='coral')
            plt.plot(np.arange(1, num_epochs+1), self.valid_mres, label="Validation avg residual", color='green')
            plt.plot(np.arange(1, num_epochs+1), self.lr_s, label="Learning rate", color='cyan')
            plt.xlim((0, num_epochs+1 if max_epochs is None else max_epochs))
            # plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
            plt.yscale('log')
            plt.xlabel("Epoch")
            plt.grid(True, alpha=0.3)
            plt.legend()
            if out_path is not None:
                plt.savefig(out_path)
            plt.close()


    def predict(self, X_in:torch.Tensor):
        """
        Evaluates the model inferring the integral value.
        """
        self.eval()
        X_in.to(self.device)
        with torch.no_grad():
            if self.normalize_in:
                # assert self.X_std is not None or self.X_mean is not None or self.X_std.all() == torch.tensor(0.0),\
                    # "Tried evaluation without the normalization parameters being set."
                X = (X_in - self.X_mean)/self.X_std
            else:
                X = X_in
            if self.normalize_out:
                # assert self.y_std is not None or self.y_mean is not None or self.y_std == torch.tensor(0.0), \
                    # "Tried evaluation without the normalization parameters being set."        
                return self(X) * self.y_std + self.y_mean
            else:
                return self(X)
   
    def __repr__(self):
        lines = []
        lines.append('MODEL:')
        lines.append(super().__repr__())
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines.append(f"Trainable parameters: {total}")
        lines.append(f"Total FLOPs: {self.flops}")
        lines.append(f"Activation Function: {self.hidden_func.__name__}")
        return '\n'.join(lines)