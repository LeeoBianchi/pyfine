# # # # # # # # #
# Author: Leo A. Bianchi    email: l.a.bianchi@astro.uio.no   
# 
# 
# Example script to train 5 networks in parallel through MPI.
# A training dataset can be generated with the module utils.DatasetGenerator
# and saved with torch.save({"X": X, "y": y}, file_path)
# 
# RUN WITH:
# mpirun -n 5 python -u train_example_MPI.py 

import os
import torch
import torch.optim as optim
import torch.nn as nn
from mpi4py import MPI
import numpy as np
from torch.utils.data import random_split
from pyfine.utils import VectorScalarDataset, EarlyStopping
from pyfine.nn import FFNN

def flops(dims):
    count = 0
    for l_i in range(len(dims)-1):
        count += 2*dims[l_i] * dims[l_i+1]
    return count

if __name__ == '__main__':

    #Shapes
    dims_s = [
        [9,16,16,16,16,1],
        [9,32,32,32,1],
        [9,32,16,1],
        [9,64,32,1],
        [9,64,32,16,1],
        ]
    #Trainin batch size per-network
    train_batch_size_s = [
        2048,
        4096,
        2048,
        4096,
        4096,
    ]
    #devices assigned to each NN
    devices = [
        'cuda:0',
        'cuda:0',
        'cuda:0',
        'cuda:1',
        'cuda:1',
    ]

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == len(dims_s), "Wrong number of MPI ranks"

    nthread = round(flops(dims_s[rank])/np.sum([flops(dims_s[i]) for i in range(len(dims_s))])*os.cpu_count())
    torch.set_num_threads(nthread)

    train_data = torch.load("your_train_dataset.pt", weights_only=False)
    dataset_unnorm = VectorScalarDataset(train_data['X'], train_data["y"])
    del train_data

    NNmodel = FFNN(dimensions=dims_s[rank], hidden_func=nn.functional.silu, seed=1234)
    print(f'Rank {rank} training network with config {dims_s[rank]} on {nthread} threads.')

    #Training configuration
    optimizer = optim.Adam(NNmodel.parameters(), 1e-3)
    train_params = {
        "resume"                : False,
        "model_device"          : torch.device(devices[rank]),
        "data_device"           : torch.device(devices[rank]),
        "MPI_rank"              : rank,
        "print_log"             : True,
        "max_epochs"            : 2000,
        "train_batch_size"      : train_batch_size_s[rank],
        "valid_batch_size"      : 16384,
        "loss_criterion"        : nn.HuberLoss(delta=1),
        "plot_outpath"          : f'NN_example{rank}_training.png',
        "num_workers"           : 12,
        "best_model_outpath"    : f'NN_example{rank}.pth',
        "validation_rel_size"   : 0.2,
        "optimizer"             : optimizer,
        "early_stopper"         : EarlyStopping(patience=200, min_delta=1e-8, min_epoch=500),
        "scheduler"             : torch.optim.lr_scheduler.ReduceLROnPlateau(
                                        optimizer,
                                        mode='min',
                                        factor=0.5,
                                        patience=25,
                                        min_lr=1e-7,
                                        cooldown=5)
        }
    NNmodel.fit(dataset_unnorm, train_params)