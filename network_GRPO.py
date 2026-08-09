import torch
from torch import nn
from torch.nn.functional import normalize
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import mutual_info_score

class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

    def forward(self, x):
        return self.encoder(x)
class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )
    def forward(self, x):
        return self.decoder(x)



class ViewFusion_Model(nn.Module):
    def __init__(self, num_views, Z_dims, U_dim):
        super(ViewFusion_Model, self).__init__()
        self.fc_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(Z_dim, U_dim),
                nn.LeakyReLU(negative_slope=0.01)
            ) for Z_dim in Z_dims
        ])
        self.alpha = nn.Parameter(torch.full((num_views,), 1 / num_views), requires_grad=True)

    def forward(self, Z_list):
        U_num = 0
        alpha_normalized = F.softmax(self.alpha, dim=0)
        
        for v, Z_v in enumerate(Z_list):
            W_v_output = self.fc_layers[v](Z_v)  
            U_num += alpha_normalized[v] * W_v_output 
      
        U = U_num
        return U, alpha_normalized



class AdaM_MVC(nn.Module):
    def __init__(self, view, input_size, low_feature_dim, high_feature_dim, device,class_num=None,k_agnostic=False):
        super(AdaM_MVC, self).__init__()
        self.encoders = []
        self.decoders = []
        for v in range(view):
            self.encoders.append(Encoder(input_size[v], low_feature_dim).to(device))
            self.decoders.append(Decoder(input_size[v], low_feature_dim).to(device))
        self.encoders = nn.ModuleList(self.encoders)
        self.decoders = nn.ModuleList(self.decoders)
        self.view_dims = [low_feature_dim] * view
        self.consensus_dim = low_feature_dim
        self.weights = ViewFusion_Model(view, self.view_dims, self.consensus_dim)
        self.Specific_view = nn.Sequential(
            nn.Linear(low_feature_dim, high_feature_dim),
        )
        self.k_agnostic = k_agnostic

        if k_agnostic:
            self.label_contrastive_module = None
            self.label_contrastive_module_high = None
        else:
            # Stage 3  分类头（依赖K）
            self.label_contrastive_module = nn.Sequential(
                nn.Linear(low_feature_dim, class_num),
                nn.Softmax(dim=1)
            )
            self.label_contrastive_module_high = nn.Sequential(
                nn.Linear(high_feature_dim, class_num),
                nn.Softmax(dim=1)
            )

        self.Common_view_C = nn.Sequential(
            nn.Linear(low_feature_dim*view, high_feature_dim),
        )
        self.Common_view_F = nn.Sequential(
            nn.Linear(low_feature_dim, high_feature_dim),
        )
        self.view = view
        self.TransformerEncoderLayer = nn.TransformerEncoderLayer(d_model=low_feature_dim*view, nhead=1, dim_feedforward=256)
        self.TransformerEncoder = nn.TransformerEncoder(self.TransformerEncoderLayer, num_layers=1)
        
    def forward(self, xs):
        xrs = []
        zs = []
        hs = []
        qls = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            h = normalize(self.Specific_view(z), dim=1)
            # K-agnostic模式：使用投影头；否则使用分类头
            if self.k_agnostic:
                ql = None  # 投影头为空
            else:
                ql = self.label_contrastive_module(z)  
            xr = self.decoders[v](z)
            hs.append(h)
            zs.append(z)
            xrs.append(xr)
            qls.append(ql)
        return  xrs, zs, hs, qls     
                                                                                                                                                         
    def AdaM(self, xs):
        zs = []
        qs = []
        qhs = []
        qhfs = []
        errors = []
        for v in range(self.view): 
            x = xs[v]
            z = self.encoders[v](x)
            zs.append(z)
        commonz_ori = torch.cat(zs, 1)
        commonz, S = self.TransformerEncoderLayer(commonz_ori)
        split_commonz = torch.split(commonz, split_size_or_sections=commonz.size(1) // self.view, dim=1)
        commonz_fused, weights_test = self.weights(split_commonz)  
        commonz_fused_high = normalize(self.Common_view_F(commonz_fused), dim=1)
        if self.k_agnostic:
            commonz_fused_high_qhs = None
        else:   
            commonz_fused_high_qhs = self.label_contrastive_module_high(commonz_fused_high)
        for v in range(self.view):
            qhf = normalize(self.Common_view_F(split_commonz[v]), dim=1)
            qhfs.append(qhf)
            if self.k_agnostic:
                qh = None
            else:
                qh = self.label_contrastive_module_high(qhf)
            qhs.append(qh)
        qhs.append(commonz_fused_high_qhs)
        qhfs.append(commonz_fused_high)
        
        return commonz_fused_high, commonz_fused_high_qhs, S, qhs,qhfs,weights_test,split_commonz,commonz



class PolicyModel(nn.Module):
    def __init__(self, dims, num_actions,fusion_weight=None):
        super(PolicyModel, self).__init__()
        self.lin1 = nn.Linear(dims[0], dims[1])
        self.lin_cluster = nn.Linear(dims[0], dims[1])
        self.lin2 = nn.Linear(dims[1], num_actions)  
        self.reset_parameters()
        self.act = torch.nn.ReLU()
        self.fusion_weight = fusion_weight

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin_cluster.reset_parameters()  
        self.lin2.reset_parameters()


    def forward(self, x, cluster):
        x_processed = self.act(F.normalize(self.lin1(x), dim=1, p=2))
        cluster_processed = self.act(F.normalize(self.lin_cluster(cluster), dim=1, p=2))
        
        x_mean = torch.mean(x_processed, dim=0, keepdim=True)
        cluster_mean = torch.mean(cluster_processed, dim=0, keepdim=True)

        graph_representation = self.fusion_weight * x_mean + (1 - self.fusion_weight) * cluster_mean

        action_probs = F.softmax(self.lin2(graph_representation), dim=-1)

        return action_probs

    def get_action_log_prob(self, x, cluster, action):
        probs = self.forward(x, cluster)
        action_log_prob = torch.log(probs[torch.arange(action.size(0)), action])
        return action_log_prob
    

    





    




