#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training script for GRPO_MVC model with improved code structure.
This script implements reinforcement learning based multi-view clustering.
"""

import torch

from metric import valid, inference
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import random


import os
from torch_scatter import scatter
from kmeans_gpu import kmeans
from network_GRPO import PolicyModel
from torch import optim
import torch.nn.functional as F
from tqdm import tqdm
import time
import warnings


warnings.filterwarnings("ignore")

def create_data_loaders(dataset, args):
    """创建数据加载器"""
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
    )

    return data_loader, test_loader

def handle_list_to_tensor(state, device):
    # --- FIX: Handle List to Tensor ---
    if isinstance(state, list):
        if len(state) > 0 and isinstance(state[0], np.ndarray):
            state = np.concatenate(state, axis=0)
        else:
            state = np.array(state)               
    if isinstance(state, np.ndarray):
        state = torch.from_numpy(state).to(device)

    return state
    # ----------------------------------

def initialize_models_and_optimizers(args, view, dims, device,fusion_weight=None):
    """初始化模型和优化器（多策略模型版本）"""

    policy_dims = [args.high_feature_dim, 256]
    
    policy_models = {}
    
    # PolicyModel_1: 根据maxk动态调整动作空间
    if args.maxk >= 20:
        policy1_num_actions = 20 - 2 + 1  # K值2到20，动作空间大小 = 19
    else:
        policy1_num_actions = args.maxk - 2 + 1  # K值2到maxk，动作空间大小 = maxk - 1
    if args.maxk >= 2:
        policy_models['PolicyModel_1'] = PolicyModel(policy_dims, policy1_num_actions,fusion_weight=fusion_weight).to(device)
    
    # PolicyModel_2: 负责K∈[20, 40]（包含边界20和40）
    if args.maxk > 20:
        policy2_maxk = min(40, args.maxk)
        policy2_num_actions = policy2_maxk - 20 + 1  # K值20到policy2_maxk，动作空间大小
        policy_models['PolicyModel_2'] = PolicyModel(policy_dims, policy2_num_actions,fusion_weight=fusion_weight).to(device)
    
    # PolicyModel_3: 负责K∈[40, maxk]（包含边界40）
    if args.maxk > 40:
        policy3_num_actions = args.maxk - 40 + 1  # K值40到maxk，动作空间大小
        policy_models['PolicyModel_3'] = PolicyModel(policy_dims, policy3_num_actions,fusion_weight=fusion_weight).to(device)
    

    def init_policy_weights(m):
        """使用Xavier初始化来稳定策略网络的初始输出"""
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight, gain=0.01)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)


    for policy_net in policy_models.values():
        policy_net.apply(init_policy_weights)
    
    # 为每个策略模型创建独立的优化器
    optimizers_policy = {
        name: optim.Adam(policy_net.parameters(), lr=args.policy_lr)
        for name, policy_net in policy_models.items()
    }

    return policy_models, optimizers_policy



def compute_initial_state(model, test_loader, view, device):
    """计算初始状态特征"""
    model.eval()
    hs_list = [[] for _ in range(view)]

    for batch_idx, (xs, _, _) in enumerate(test_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)

        _, _, hs,_ = model(xs)

        for v in range(view):
            hs_list[v].append(hs[v].detach())

    # 计算各视图特征均值
    hs_tensors = []
    for v in range(view):
        hs_tensors.append(torch.cat(hs_list[v], dim=0))

    all_hs = torch.stack(hs_tensors, dim=0)
    state = torch.mean(all_hs, dim=0)

    return state


def select_active_policy_models(maxk):
    """
    根据maxk选择激活的策略模型（相邻模型共享边界值）
    
    PolicyModel_1: 如果maxk >= 20，负责K∈[2, 20]（包含边界20）
                   如果maxk < 20，负责K∈[2, maxk]（包含边界maxk）
    PolicyModel_2: K∈[20, 40]（包含边界20和40）
    PolicyModel_3: K∈[40, maxk]（包含边界40）
    """
    active_models = ['PolicyModel_1']  # PolicyModel_1总是激活
    if maxk > 20:  # 如果maxk>20，需要PolicyModel_2处理K∈[20, min(40, maxk)]
        active_models.append('PolicyModel_2')
    if maxk > 40:  # 如果maxk>40，需要PolicyModel_3处理K∈[40, maxk]
        active_models.append('PolicyModel_3')
    return active_models




def convert_action_to_k(action_index, model_name, maxk=None):
    """
    将策略模型的内部动作索引转换为实际的K值（相邻模型共享边界值）
    
    Args:
        action_index: 策略模型的内部动作索引
        model_name: 策略模型名称
        maxk: 最大K值（用于所有策略模型的动态范围）
    
    Returns:
        k_value: 实际的K值
    """
    if model_name == 'PolicyModel_1':
        # PolicyModel_1负责K∈[2, min(20, maxk)]（包含边界）
        # 如果maxk >= 20：动作索引[0, 18] → K值[2, 20]
        # 如果maxk < 20：动作索引[0, maxk-2] → K值[2, maxk]
        k_value = action_index + 2
        if maxk is not None and maxk < 20:
            k_value = min(k_value, maxk)
        elif maxk is None or maxk >= 20:
            # 固定范围2-20
            k_value = min(k_value, 20)
        return k_value
    elif model_name == 'PolicyModel_2':
        # PolicyModel_2负责K∈[20, min(40, maxk)]（包含边界20和40）
        # 动作索引[0, min(40,maxk)-20] → K值[20, min(40, maxk)]
        return action_index + 20
    elif model_name == 'PolicyModel_3':
        # PolicyModel_3负责K∈[40, maxk]（包含边界40）
        # 动作索引[0, maxk-40] → K值[40, maxk]
        return action_index + 40
    else:
        return None


def convert_k_to_action(k_value, maxk=None):
    """
    将K值转换为对应的策略模型和内部动作索引（相邻模型共享边界值）
    
    边界值归属规则：
    - K=20: 属于PolicyModel_1（优先分配给较小的模型）
    - K=40: 属于PolicyModel_2（优先分配给较小的模型）
    
    Args:
        k_value: 实际的K值
        maxk: 最大K值（用于确定所有策略模型的范围）
    
    Returns:
        model_name: 策略模型名称
        action_index: 策略模型的内部动作索引
    """
    if maxk is None:
        maxk = 60  # 默认值，但实际应该总是传入
    
    if maxk >= 20:
        
        if 2 <= k_value <= 20:
            return 'PolicyModel_1', k_value - 2
    else:
        # 动态范围2-maxk
        if 2 <= k_value <= maxk:
            return 'PolicyModel_1', k_value - 2

    if maxk > 20 and 21 <= k_value <= min(40, maxk):
        return 'PolicyModel_2', k_value - 20

    if maxk > 40 and 41 <= k_value <= maxk:
        return 'PolicyModel_3', k_value - 40
    
    return None, None



def select_actions_multi_policy(policy_models, state, cluster_state, args,  epoch,best_action_from_previous_round, model_best_k_previous_round, explored_actions, maxk):
    """    
    Args:
        policy_models: 策略模型字典
        state: 当前状态
        cluster_state: 聚类状态
        args: 参数配置
        best_action_from_previous_round: 全局上一轮最好的K值（不是动作索引）
        model_best_k_previous_round: 每个策略模型上一轮最好的K值字典 {model_name: k_value}
        explored_actions: 已探索过的K值集合（全局）
        maxk: 最大K值
    
    Returns:
        all_k_values: 所有选择的K值列表（用于评估）
        all_actions_prob: 所有策略模型的动作概率分布字典 {model_name: actions_prob}
        model_prob_best_k: 每个策略模型概率最高的K值字典 {model_name: k_value}
    """
    # 选择激活的策略模型
    active_models = select_active_policy_models(maxk)
    
    all_k_values = []
    all_actions_prob = {}  
    model_prob_best_k = {}  
    
    # 计算当前温度（动态衰减）
    current_temperature = args.temperature * (args.temperature_decay ** (epoch - 1))
    current_temperature = max(args.min_temperature, current_temperature) 
    
    # 每个策略模型独立选择动作
    for model_name in policy_models.keys():
        policy_net = policy_models[model_name]
        
        # 策略模型计算动作概率分布
        actions_prob = policy_net(state, cluster_state)

        all_actions_prob[model_name] = actions_prob
        
        # 计算该策略模型的动作空间范围
        action_space_size = actions_prob.shape[-1]
        model_k_min = convert_action_to_k(0, model_name, maxk)
        model_k_max = convert_action_to_k(action_space_size - 1, model_name, maxk)
        model_k_range = set(range(model_k_min, model_k_max + 1))
        
        # 找到概率最高的动作（策略模型认为最好的动作）
        prob_values = actions_prob[0]  
        best_action_idx = torch.argmax(prob_values).item()
        best_k_value = convert_action_to_k(best_action_idx, model_name, maxk)
        model_prob_best_k[model_name] = best_k_value
        
        # 该策略模型动作空间内已探索的K值
        model_explored_k = explored_actions & model_k_range
        
        # 1. 使用温度采样独立采样args.num_samples个动作（从自己的动作空间）
        num_samples_this_model = min(args.num_samples, action_space_size)
        
        # 温度采样：使用温度参数调整概率分布
        # actions_prob的形状是 [1, action_space_size]，需要取[0]得到一维张量
        logits = actions_prob[0]  # [action_space_size]
        
        # 应用温度缩放
        scaled_logits = logits / current_temperature
        
        # 计算softmax概率分布
        probs = torch.softmax(scaled_logits, dim=0)
        
        # 使用multinomial采样（有放回采样，因为可能采样到相同的动作）
        # 如果动作空间较小，可能需要采样更多次以确保多样性
        sampled_indices = torch.multinomial(probs, num_samples=num_samples_this_model, replacement=True)
        model_action_indices = sampled_indices.cpu().numpy().tolist()
        
        # 去重，保持顺序
        seen = set()
        unique_indices = []
        for idx in model_action_indices:
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(idx)
        model_action_indices = unique_indices
        
        # 将策略模型的内部动作索引转换为实际的K值
        model_k_values = [convert_action_to_k(idx, model_name, maxk) for idx in model_action_indices]
        all_k_values.extend(model_k_values)
        explored_actions.update(model_k_values)  # 更新已探索集合
        
        
        # 3. 如果全局上一轮最好的K值属于该策略模型的动作空间，则添加
        if best_action_from_previous_round is not None:
            if best_action_from_previous_round in model_k_range:
                if best_action_from_previous_round not in model_k_values:
                    model_k_values.append(best_action_from_previous_round)
                    all_k_values.append(best_action_from_previous_round)
    
    return all_k_values, all_actions_prob, model_prob_best_k




def evaluate_actions(state, k_values_list, model_prob_best_k,device, maxk=None, use_structural_reward=False, structural_weight=0.3):
    """
    评估动作并计算奖励（自适应版本：根据K值范围使用不同的归一化策略）
    
    Args:
        state: 当前状态特征
        k_values_list: K值列表
        device: 设备
        maxk: 最大K值（用于K值归一化，可选）
        use_structural_reward: 是否使用结构感知奖励（默认False，保持原有行为）
        structural_weight: 结构奖励权重（默认0.3，适合中度不平衡）
    """

    reward_list = []
    cluster_num_list = []
    cluster_state_list = []

    eps = 1e-6
    lambda_log = 0.5
  
    for k_value in k_values_list:
        cluster_num = k_value  # k_values_list已经是K值，不是动作索引
        
        cluster_num_list.append(cluster_num)

        # 进行k-means聚类
        new_predict_labels, centers, dis = kmeans(X=state, num_clusters=cluster_num, distance="euclidean", device=device)
        new_cluster_state = scatter(state, new_predict_labels.clone().detach().to(device), dim=0, reduce="mean")
        cluster_state_list.append(new_cluster_state)

        # 计算奖励（多策略模型版本：根据策略模型使用不同的归一化策略）
        center_dis = (centers.unsqueeze(1) - centers.unsqueeze(0)).pow(2).sum(-1).mean()
        intra_dis = torch.min(dis, dim=1).values.mean()
        
        # 使用比率而不是差值，对K值不敏感
        separation_ratio = center_dis - intra_dis
        
        # 根据K值范围确定对应的策略模型，使用对应的归一化策略
        model_name, _ = convert_k_to_action(cluster_num)

        beta = 0.5  
        
        # 预先转换 K 为 tensor，方便后续计算
        k_tensor = torch.tensor(float(cluster_num), device=device, dtype=torch.float32)

        
        if model_name == 'PolicyModel_1':
            # PolicyModel_1负责的范围（K∈[2, 20]）：使用线性归一化
            # 对于小K值，我们希望保持一定的区分度
            k_normalization = cluster_num 
        elif model_name == 'PolicyModel_2':
            # PolicyModel_2负责的范围（K∈[21, 40]）：使用平方根归一化
            # 温和地减少K值影响
            #k_normalization = cluster_num
            k_normalization = torch.sqrt(torch.tensor(float(cluster_num), device=device, dtype=torch.float32)) 
        elif model_name == 'PolicyModel_3':
            # PolicyModel_3负责的范围（K∈[41, 60]）：使用对数归一化
            # 进一步减少K值影响
            k_normalization = torch.log(torch.tensor(float(cluster_num), device=device, dtype=torch.float32) + 1.0)
        else:
            # 超出范围，使用默认的对数归一化
            k_normalization = torch.log(torch.tensor(float(cluster_num), device=device, dtype=torch.float32) + 1.0)
        
        reward = separation_ratio / k_normalization

        reward_list.append(reward)

    
    
    reward_list = torch.tensor(reward_list).cpu()


    ###计算全局概率最高K值对应的奖励函数
    cluster_num = model_prob_best_k
    # 进行k-means聚类
    new_predict_labels, centers, dis = kmeans(X=state, num_clusters=cluster_num, distance="euclidean", device=device)

    # 计算奖励（多策略模型版本：根据策略模型使用不同的归一化策略）
    center_dis = (centers.unsqueeze(1) - centers.unsqueeze(0)).pow(2).sum(-1).mean()
    intra_dis = torch.min(dis, dim=1).values.mean()
    
    # 使用比率而不是差值，对K值不敏感
    separation_ratio = center_dis - intra_dis
    
    # 根据K值范围确定对应的策略模型，使用对应的归一化策略
    model_name, _ = convert_k_to_action(cluster_num)
    
    if model_name == 'PolicyModel_1':
        # PolicyModel_1负责的范围（K∈[2, 20]）：使用线性归一化
        # 对于小K值，我们希望保持一定的区分度
        k_normalization = cluster_num
    elif model_name == 'PolicyModel_2':
        # PolicyModel_2负责的范围（K∈[21, 40]）：使用平方根归一化
        # 温和地减少K值影响
        #k_normalization = cluster_num
        k_normalization = torch.sqrt(torch.tensor(float(cluster_num), device=device, dtype=torch.float32))
    elif model_name == 'PolicyModel_3':
        # PolicyModel_3负责的范围（K∈[41, 60]）：使用对数归一化
        # 进一步减少K值影响
        k_normalization = torch.log(torch.tensor(float(cluster_num), device=device, dtype=torch.float32) + 1.0)
    else:
        # 超出范围，使用默认的对数归一化
        k_normalization = torch.log(torch.tensor(float(cluster_num), device=device, dtype=torch.float32) + 1.0)
    
    reward_prob_best_k = separation_ratio / k_normalization
    

    return reward_list,  cluster_state_list, cluster_num_list, reward_prob_best_k




def update_replay_buffer_multi_policy(replay_buffers, all_actions_prob, reward_list, k_values_list, state, cluster_state_list, historical_rewards=None, maxk=None):
    """
    多策略模型版本：更新经验回放缓冲区
    根据每个K值所属的策略模型，将经验存储到对应的缓冲区中
    同时记录每个策略模型在其动作空间内的最优动作
    
    Args:
        replay_buffers: 每个策略模型的经验回放缓冲区字典 {model_name: [经验列表]}
        all_actions_prob: 所有策略模型的动作概率分布字典 {model_name: actions_prob tensor}
        reward_list: 奖励列表
        k_values_list: K值列表
        state: 当前状态
        cluster_state_list: 聚类状态列表
        historical_rewards: 历史奖励列表
        maxk: 最大K值（用于确定策略模型范围）
    
    Returns:
        best_cluster: 全局最佳K值
        best_cluster_state: 全局最佳聚类状态
        advantage_list: 优势值列表
        model_best_actions: 每个策略模型在其动作空间内的最优动作字典 {model_name: {'k': k_value, 'advantage': advantage, 'state': cluster_state}}
    """
    best_cluster = 0
    best_cluster_state = None
    best_advantage = -float('inf')
    advantage_list = []
    
    # 记录每个策略模型在其动作空间内的最优动作
    model_best_actions = {}  # {model_name: {'k': k_value, 'advantage': advantage, 'state': cluster_state}}

    # 使用历史奖励的滑动平均作为基准
    if historical_rewards is not None and len(historical_rewards) > 0:
        window_size = min(30, len(historical_rewards))
        recent_rewards = historical_rewards[-window_size:]
        reward_baseline = torch.mean(torch.stack(recent_rewards))
        reward_std_baseline = torch.std(torch.stack(recent_rewards))
        eps = 1e-6
    else:
        reward_baseline = torch.mean(reward_list)
        reward_std_baseline = torch.std(reward_list)
        eps = 1e-6

    for i, k_value in enumerate(k_values_list):
        # 计算优势值
        advantage = (reward_list[i] - reward_baseline) / (reward_std_baseline + eps)
        advantage_list.append(advantage)

        # 确定这个K值属于哪个策略模型，并获取该策略模型的内部动作索引
        model_name, action_index = convert_k_to_action(k_value, maxk=maxk)
        
        actions_prob = all_actions_prob[model_name]

        # 初始化该策略模型的缓冲区（如果不存在）
        if model_name not in replay_buffers:
            replay_buffers[model_name] = []
        
        # 存储经验到对应的策略模型的replay_buffer
        # 注意：action_index是该策略模型的内部动作索引，不是全局K值
        replay_buffers[model_name].append([
            actions_prob.clone(),           # 该策略模型的完整动作概率分布
            advantage.clone(),              # 该动作的优势值
            action_index,                   # 该策略模型的内部动作索引（在其动作空间内）
            state.clone(),                  # 当前状态
            cluster_state_list[i].clone()   # 对应的聚类状态
        ])
        
        # 更新该策略模型在其动作空间内的最优动作
        if model_name not in model_best_actions:
            model_best_actions[model_name] = {
                'k': k_value,
                'advantage': advantage,
                'state': cluster_state_list[i].clone()
            }
        else:
            if advantage > model_best_actions[model_name]['advantage']:
                model_best_actions[model_name] = {
                    'k': k_value,
                    'advantage': advantage,
                    'state': cluster_state_list[i].clone()
                }

        # 选择全局最佳聚类数用于评估
        if advantage > best_advantage:
            best_advantage = advantage
            best_cluster = k_value
            

    return best_cluster, best_advantage, model_best_actions


def select_global_best_k_epsilon_greedy(model_best_actions, epsilon, epsilon_decay=1.0, epoch=1):
    """
    使用ε-贪婪策略选择全局最优K值
    
    注意：这里的"最优动作"是基于优势值（advantage）的，不是基于策略模型概率的。
    优势值 = (奖励 - 基准奖励) / (奖励标准差 + eps)，完全基于实际奖励计算。
    
    Args:
        model_best_actions: 每个策略模型的最优动作字典 {model_name: {'k': k_value, 'advantage': advantage, 'state': cluster_state}}
                           其中每个策略模型的"最优动作"是该策略模型动作空间内优势值最高的K值
        epsilon: 探索概率（0-1之间）
        epsilon_decay: ε衰减率（每轮ε = ε * epsilon_decay），如果为1.0则不衰减
        epoch: 当前轮次（用于动态调整ε）
    
    Returns:
        global_best_k: 全局最优K值（基于优势值选择）
        global_best_state: 全局最优聚类状态
        is_exploration: 是否是探索（True）还是利用（False）
        current_epsilon: 当前使用的ε值
        selected_model: 选择的策略模型名称
    """
    # 动态调整ε（随着训练进行逐渐减小）
    current_epsilon = epsilon * (epsilon_decay ** (epoch - 1))
    current_epsilon = max(0.01, current_epsilon)  # 确保ε不会太小（至少保留1%的探索）
    
    if not model_best_actions:
        return None, None, False, current_epsilon, None
    
    # ε-贪婪选择
    if np.random.random() < current_epsilon:
        # 探索：随机选择一个策略模型的最优动作（注意：这里的"最优动作"是基于优势值的，不是策略模型概率）
        model_names = list(model_best_actions.keys())
        selected_model = np.random.choice(model_names)
        best_info = model_best_actions[selected_model]
        global_best_k = best_info['k']
        global_best_state = best_info['state']
        is_exploration = True
        print(f"  [探索模式], 随机选择策略模型 {selected_model} 的最优K值（基于优势值）: {global_best_k}")
    else:
        # 利用：选择优势值最高的K值（从所有策略模型中选择优势值最高的）
        global_best_k = None
        global_best_state = None
        global_best_advantage = -float('inf')
        selected_model = None
        
        for model_name, best_info in model_best_actions.items():
            adv_value = best_info['advantage'].item() if hasattr(best_info['advantage'], 'item') else float(best_info['advantage'])
            if adv_value > global_best_advantage:
                global_best_advantage = adv_value
                global_best_k = best_info['k']
                global_best_state = best_info['state']
                selected_model = model_name
        
        is_exploration = False
        print(f"  [利用模式], 选择策略模型 {selected_model} 的最优K值（基于优势值）: {global_best_k}")
    
    return global_best_k


def train_policy_network_multi_policy(policy_models, optimizers_policy, replay_buffers, args, device):
    """
    多策略模型版本：训练策略网络
    每个策略模型根据其自己的经验池和动作空间独立训练
    """
    # 训练每个策略模型
    for model_name, policy_net in policy_models.items():
        if model_name not in replay_buffers or len(replay_buffers[model_name]) == 0:
            continue
        
        replay_buffer = replay_buffers[model_name]
        optimizer_policy = optimizers_policy[model_name]
        
        policy_net.train()
        print(f"开始训练策略模型 {model_name}，经验池大小: {len(replay_buffer)}")

        # 采样经验进行多次迭代训练
        for iteration in range(args.num_iterations):
            policy_loss = torch.tensor(0.0, device=device, requires_grad=True)
            loss_accumulator = []

            for i in range(len(replay_buffer)):
                old_action_probs, advantages, action_idx, historical_state, historical_cluster_state = replay_buffer[i]

                # 使用历史状态计算当前策略的动作概率
                new_action_probs = policy_net(historical_state, historical_cluster_state)

                # 边界检查：确保动作索引在该策略模型的动作空间范围内
                num_actions_old = old_action_probs.shape[1]
                num_actions_new = new_action_probs.shape[1]
                
                if action_idx >= num_actions_old or action_idx < 0:
                    print(f"⚠️ 警告：策略模型 {model_name} 动作索引 {action_idx} 超出旧策略范围 [0, {num_actions_old-1}]，跳过此经验")
                    continue
                
                if action_idx >= num_actions_new or action_idx < 0:
                    print(f"⚠️ 警告：策略模型 {model_name} 动作索引 {action_idx} 超出新策略范围 [0, {num_actions_new-1}]，跳过此经验")
                    continue

                # 提取执行动作的概率（在该策略模型的动作空间内）
                old_prob = old_action_probs[0, action_idx]
                new_prob = new_action_probs[0, action_idx]

                # 计算概率比率
                ratio = new_prob / (old_prob.detach() + 1e-8)

                # PPO剪切
                clipped_ratio = torch.clamp(ratio, 1 - args.eps_low, 1 + args.eps_high)

                # 计算surrogate损失
                surrogate1 = ratio * advantages
                surrogate2 = clipped_ratio * advantages
                loss_item = -torch.min(surrogate1, surrogate2)

                loss_accumulator.append(loss_item)

            # 计算总损失
            if len(loss_accumulator) > 0:
                policy_loss = torch.stack(loss_accumulator).mean()

                # 更新PolicyModel网络
                optimizer_policy.zero_grad()
                policy_loss.backward()
                optimizer_policy.step()
