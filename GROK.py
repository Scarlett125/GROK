import torch
from network_GRPO import AdaM_MVC
from metric import valid
from torch.utils.data import Dataset
import numpy as np
import argparse
import random
from loss import Loss, ClusterCo
from dataloader_GRPO import load_data
import os
import pandas as pd
import torch.nn.functional as F
import csv
import os  
from GRPO import *


def get_args():

    parser = argparse.ArgumentParser(description='train')
    parser.add_argument('--dataset', default='Hdigit')
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument("--temperature_f", default=0.5)
    parser.add_argument("--temperature_l", default=1.0)
    parser.add_argument("--learning_rate", default=0.0003)
    parser.add_argument("--weight_decay", default=0.)
    parser.add_argument("--workers", default=8)
    parser.add_argument("--rec_epochs", default=200)
    parser.add_argument("--fine_tune_structure_epochs", default=100)
    parser.add_argument("--low_feature_dim", default=512)
    parser.add_argument("--high_feature_dim", default=128)

    # PolicyModel网络参数
    parser.add_argument('--fusion_weight', type=float, default=0.5, help='融合权重')
    parser.add_argument('--replay_buffer_size', type=float, default=30, help='经验回放缓冲区大小')
    parser.add_argument('--policy_lr', type=float, default=1e-3, help='PolicyModel学习率')
    parser.add_argument('--num_samples', type=int, default=6, help='每轮采样的经验数量（使用温度采样）')
    parser.add_argument('--num_iterations', type=int, default=20, help='每组经验训练的迭代次数')
    parser.add_argument('--maxk', type=int, default=20, help='最大类别数')
    parser.add_argument('--eps_high', type=float, default=0.2, help='clip剪切上限')
    parser.add_argument('--eps_low', type=float, default=0.2, help='clip剪切下限')
    parser.add_argument('--epsilon', type=float, default=0.1, help='ε-贪婪选择中的探索概率（0-1之间）')
    parser.add_argument('--epsilon_decay', type=float, default=0.995, help='ε衰减率')
    parser.add_argument('--temperature', type=float, default=1.0, help='温度采样参数')
    parser.add_argument('--temperature_decay', type=float, default=0.995, help='温度衰减率')
    parser.add_argument('--min_temperature', type=float, default=0.1, help='最小温度值')
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return args,device

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def configure_dataset_parameters(args):
    dataset_configs = {
        "synthetic3d": {"fine_tune_alignment_epochs": 100, "maxk": 10, "num_iterations": 20, "seed": 10},
        "prokaryotic": {"fine_tune_alignment_epochs": 50, "maxk": 10, "num_iterations": 20, "seed": 10},
        "Hdigit": {"fine_tune_alignment_epochs": 50, "maxk": 19, "num_iterations": 20, "seed": 5},         
        "DHA": {"fine_tune_alignment_epochs": 50, "maxk": 40, "num_iterations": 10, "seed": 10},
    }
    
    if args.dataset in dataset_configs:
        config = dataset_configs[args.dataset]
        if "fine_tune_alignment_epochs" in config:
            args.fine_tune_alignment_epochs = config["fine_tune_alignment_epochs"]
        if "maxk" in config:
            args.maxk = config["maxk"]
        if "num_iterations" in config:
            args.num_iterations = config["num_iterations"]
        return config.get("seed", 10)

    return 10 

def pre_train(epoch):
    tot_loss = 0.
    mse = torch.nn.MSELoss()
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        xrs, _, _,_ = model(xs)
        loss_list = []
        for v in range(view):
            rl = mse(xs[v], xrs[v])
            loss_list.append(rl)
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))


def fine_tune_structure(epoch, model, data_loader, optimizer, criterion, view, device, 
               best_cluster=None, state=None, use_cluster_guidance=False, cluster_loss_weight=0.1):
    tot_loss = 0.
    mes = torch.nn.MSELoss()
    # 如果使用聚类指导且有best_cluster，计算聚类中心和标签
    cluster_centers = None
    cluster_labels_full = None
    if use_cluster_guidance and best_cluster is not None and state is not None:
        # 使用策略模型选择的K值进行聚类
        from kmeans_gpu import kmeans
        predict_labels, centers, _ = kmeans(X=state, num_clusters=best_cluster, distance="euclidean", device=device)
        if centers is not None:
            cluster_centers = centers  # [K, dim]
            cluster_labels_full = predict_labels  # [N]
    for batch_idx, (xs, _, indices) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        xrs, zs, hs, qls = model(xs)

            
        commonz, commonz_qhs,S,qhs,qhsf,weights, SV, commonz_fused_view = model.AdaM(xs)

        sorted_indices = torch.argsort(weights, descending=False) 
        sorted_weights = sorted(weights, reverse=True)
        r = 2 / (view * (view - 1))
        half_views = len(sorted_indices) // 2
        if(len(sorted_indices) % 2 == 1): 
            num_views_to_update = half_views + 1
        else:
            num_views_to_update = half_views
        weight_big = sum(sorted_weights[:num_views_to_update])*r
        weight_small = (1 - sum(sorted_weights[:num_views_to_update]))*r
        loss_list = []
        for v in range(view):
            if sorted_indices[v] < num_views_to_update:                                  
                loss_list.append(weight_big * criterion.Structure_guided_Contrastive_Loss(hs[v], commonz, S))
                loss_list.append(mes(xs[v], xrs[v]))
                loss_list.append(weight_big *mes(zs[v], SV[v]))
            else:
                loss_list.append(weight_small * criterion.Structure_guided_Contrastive_Loss(hs[v], commonz, S))
                loss_list.append(mes(xs[v], xrs[v]))
                loss_list.append(weight_small *mes(zs[v], SV[v]))
        
        # 如果使用聚类指导，添加聚类一致性损失
        if use_cluster_guidance and cluster_centers is not None and cluster_labels_full is not None:

            if isinstance(indices, torch.Tensor):
                batch_indices = indices.cpu().numpy()
            else:
                batch_indices = np.array(indices)
            batch_cluster_labels = cluster_labels_full[batch_indices].to(device)  # [batch_size]
            

            cluster_consistency_loss = criterion.Cluster_Consistency_Loss(
                commonz, cluster_centers, batch_cluster_labels, temperature=0.5
            )
            
            
            loss_list.append(cluster_loss_weight *  cluster_consistency_loss)

        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss/len(data_loader)))
    return tot_loss/len(data_loader),weights

    
if __name__ == '__main__':
    if not os.path.exists('./models'):
        os.makedirs('./models')

    args, device = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataname = "prokaryotic"    
    args.dataset = dataname
    print(f"开始运行数据集: {args.dataset}")
    seed = configure_dataset_parameters(args)
    setup_seed(seed)

    dataset, dims, view, data_size, class_num= load_data(args.dataset) 
    data_loader, test_loader = create_data_loaders(dataset, args) 

    # 初始化策略模型
    policy_models, optimizers_policy = initialize_models_and_optimizers(args, view, dims, device=device,fusion_weight=args.fusion_weight) 
    
    # 初始化经验回放缓冲区
    replay_buffers = {'PolicyModel_1': []}
    if args.maxk > 20:
        replay_buffers['PolicyModel_2'] = []
    if args.maxk > 40:
        replay_buffers['PolicyModel_3'] = []


    ##训练  
    model = AdaM_MVC(view, dims, args.low_feature_dim, args.high_feature_dim, device, class_num=None, k_agnostic=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = Loss(args.batch_size, args.temperature_f, device).to(device)
    
    epoch = 1
    while epoch <= args.rec_epochs:
        pre_train(epoch)
        epoch += 1

    # ===============================
    # Initial State Calculation
    # ===============================
    state = compute_initial_state(model, test_loader, view, device)
    state = state.cpu().numpy()
    if isinstance(state, np.ndarray):
        state = torch.from_numpy(state).to(device)

    cluster_num = np.random.randint(0, args.maxk-1) + 2
    predict_labels, _, _ = kmeans(X=state, num_clusters=cluster_num, distance="euclidean", device=device)
    cluster_state = scatter(state, predict_labels.clone().detach().to(device), dim=0, reduce="mean")

    # RL Variables
    advbest_action_from_previous_round = None
    explored_actions = set()
    prob_model_best_action_from_previous_round = {}
    historical_rewards = []
    
    figure_loss_list = []
    K_prob_list = []
    K_advantage_list = []
    Prob_best_K_reward_list = []

    # ===============================
    # RL Stage
    # ===============================
    epoch = 1  # Reset epoch for RL stage
    state_initialized = True
    print("===============================RL stage==============================================")   
    while epoch <= args.fine_tune_alignment_epochs:
        # 在训练前，如果有上一轮的最佳聚类数且state已初始化，使用它来指导当前epoch的训练
        use_cluster_guidance = (advbest_action_from_previous_round is not None and state_initialized and epoch > 1)
        if use_cluster_guidance:
            # 使用上一轮的state和best_cluster进行聚类指导
            # 注意：这里使用上一轮结束时的state，在训练过程中会逐渐更新
            figure_loss,_ = fine_tune_structure(epoch, model, data_loader, optimizer, criterion, view, device,
                        best_cluster=advbest_action_from_previous_round, 
                        state=state,
                        use_cluster_guidance=True, 
                        cluster_loss_weight=0.05)
        
        else:
            figure_loss,_ = fine_tune_structure(epoch, model, data_loader, optimizer, criterion, view, device)


        _, _, commonz_fused_high,Zss = inference(test_loader, model, device, view, data_size)
        state = commonz_fused_high
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state).to(device)

        Zss = handle_list_to_tensor(Zss,device)
        
        if advbest_action_from_previous_round is not None:
            new_labels, _, _ = kmeans(X=state, num_clusters=advbest_action_from_previous_round, distance="euclidean", device=device)
            cluster_state = scatter(state, new_labels.clone().detach().to(device), dim=0, reduce="mean")

        # 策略模型给动作,K是温度采样后的聚类数，action是策略模型给出的所有动作概率,model_prob_best_k是每个策略模型概率最高的K值
        all_k_values, all_actions_prob, model_prob_best_k = select_actions_multi_policy(
            policy_models, state, cluster_state, args, epoch, advbest_action_from_previous_round, prob_model_best_action_from_previous_round, explored_actions, maxk = args.maxk)


        # Update previous round best K
        global_prob_best_k = None
        global_prob_best_prob = -float('inf')
        for model_name, k_value in model_prob_best_k.items():
            if model_name in all_actions_prob:
                actions_prob = all_actions_prob[model_name]
                model_name_check, action_idx = convert_k_to_action(k_value, maxk=args.maxk)
                if model_name_check == model_name and action_idx < actions_prob.shape[-1]:
                    prob_value = actions_prob[0, action_idx].item()
                    if prob_value > global_prob_best_prob:
                        global_prob_best_prob = prob_value
                        global_prob_best_k = k_value
        
        # 评估动作
        reward_list, cluster_state_list,_,reward_prob_best_k = evaluate_actions(state, all_k_values, global_prob_best_k,device, use_structural_reward=False, maxk=args.maxk)
        
        if torch.is_tensor(reward_prob_best_k):
            reward_prob_best_k = reward_prob_best_k.item()
        Prob_best_K_reward_list.append(reward_prob_best_k)

        for k_value in all_k_values:
            explored_actions.add(k_value)

        for reward in reward_list:
            historical_rewards.append(reward.clone().detach().cpu())


        best_cluster, best_advantage, model_best_cluster_adv = update_replay_buffer_multi_policy(
            replay_buffers, all_actions_prob, reward_list, all_k_values, state, cluster_state_list, historical_rewards, maxk=args.maxk)
        
        global_adv_best_k = best_cluster
    
        advbest_action_from_previous_round = global_adv_best_k

        prob_model_best_action_from_previous_round = model_prob_best_k.copy()
        
        K_prob_list.append(global_prob_best_k) 
        K_advantage_list.append(global_adv_best_k) 

        # Train Policy Networks
        for model_name in replay_buffers.keys():
            if model_name in replay_buffers and len(replay_buffers[model_name]) > args.replay_buffer_size:
                train_policy_network_multi_policy(
                    {model_name: policy_models[model_name]},
                    {model_name: optimizers_policy[model_name]},
                    {model_name: replay_buffers[model_name]},
                    args, device
                )
                replay_buffers[model_name] = []
        epoch += 1


    print(f"预测K值: {advbest_action_from_previous_round}")
    ###测试结果
    if epoch == args.fine_tune_alignment_epochs  + 1:
        valid(model, device, dataset, view, data_size, advbest_action_from_previous_round,dataname)


        torch.save(state, './models/' + args.dataset  +'.pth')
        print('Saving model...')
        print("successful:",dataname)

       



