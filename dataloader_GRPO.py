import numpy as np
from torch.utils.data import Dataset
import scipy.io
import torch
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans, MiniBatchKMeans
from scipy.optimize import linear_sum_assignment
import h5py

class prokaryotic():
    def __init__(self,path):
        data = scipy.io.loadmat(path + 'prokaryotic.mat')
        self.Y = data['Y'].squeeze().astype(np.int32).reshape(551,)
        self.V1 = data['gene_repert'].astype(np.float32)
        self.V2 = data['proteome_comp'].astype(np.float32)
        self.V3 = data['text'].astype(np.float32)
        
    def __len__(self):
        return 551
    
    def __getitem__(self,index):
        x1=torch.from_numpy(self.V1[index])
        x2=torch.from_numpy(self.V2[index])
        x3=torch.from_numpy(self.V3[index])
        return [x1,x2,x3],self.Y[index],torch.from_numpy(np.array(index)).long()
    

def load_data(dataset):
    if dataset == 'prokaryotic':
        dataset = prokaryotic('./data/')
        dims = [393,3,438]
        view = 3
        data_size = 551
        class_num = 4
    else:
        raise NotImplementedError
    return dataset, dims, view, data_size, class_num
