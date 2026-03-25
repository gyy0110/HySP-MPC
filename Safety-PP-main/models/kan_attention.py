import torch
import torch.nn as nn
from models.kan import KANLinear
from models.attention import EgoAttention 

class KANBlock(nn.Module):
    """ 辅助类：构建多层 KAN 序列 """
    def __init__(self, in_dim, layer_sizes, grid_size=5, spline_order=3):
        super().__init__()
        layers = []
        prev_dim = in_dim
        for out_dim in layer_sizes:
            layers.append(KANLinear(prev_dim, out_dim, grid_size=grid_size, spline_order=spline_order))
            prev_dim = out_dim
        self.net = nn.Sequential(*layers)
        self.out_dim = prev_dim # 记录最后一层的输出维度
        
    def forward(self, x):
        return self.net(x)
    
    def regularization_loss(self, l1, l2):
        loss = 0
        for layer in self.net:
            if isinstance(layer, KANLinear):
                loss += layer.regularization_loss(l1, l2)
        return loss

class KANEgoAttentionNetworkWithVp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        grid_size = config.get("grid_size", 5) 
        
        # 1. Ego Embedding (KAN)
        ego_cfg = config["embedding_layer"]
        self.ego_embed = KANBlock(ego_cfg["in"], ego_cfg["layers"], 
                                  grid_size=ego_cfg.get("grid_size", grid_size))
        
        # 2. Others Embedding (KAN)
        other_cfg = config["others_embedding_layer"]
        self.other_embed = KANBlock(other_cfg["in"], other_cfg["layers"],
                                    grid_size=other_cfg.get("grid_size", grid_size))

        # 3. Attention Layer
        attn_cfg = config["attention_layer"]
        
        # === 🔴 修正点开始 ===
        # 原错误代码: self.attention = EgoAttention(attn_cfg["feature_size"])
        # 修正后: 直接传递 attn_cfg 字典。EgoAttention 会自动从字典里读取 "feature_size" 和 "heads"
        self.attention = EgoAttention(attn_cfg)
        # === 修正点结束 ===
        
        attn_out_dim = attn_cfg["feature_size"]

        # 4. Q-Value Head (KAN Block + Final Layer)
        out_cfg = config["output_layer"]
        self.q_head_hidden = KANBlock(attn_out_dim, out_cfg["layers"], 
                                      grid_size=out_cfg.get("grid_size", grid_size))
        self.q_head_out = KANLinear(self.q_head_hidden.out_dim, config["out"], 
                                    grid_size=out_cfg.get("grid_size", grid_size))

        # 5. Psi (VP) Head (KAN Block + Final Layer)
        vp_cfg = config["vp_layer"]
        self.vp_head_hidden = KANBlock(attn_out_dim, vp_cfg["layers"], 
                                       grid_size=vp_cfg.get("grid_size", grid_size))
        self.vp_head_out = KANLinear(self.vp_head_hidden.out_dim, config["out"], 
                                     grid_size=vp_cfg.get("grid_size", grid_size))

    def forward(self, obs):
        # 索引 0 是 Ego, 1: 是 Others
        ego_input = obs[:, 0]
        others_input = obs[:, 1:]
        
        ego = self.ego_embed(ego_input)
        others = self.other_embed(others_input)
        
        # Attention 融合
        features, _ = self.attention(ego, others)
        
        # Q Head
        q_h = self.q_head_hidden(features)
        q_vals = self.q_head_out(q_h)
        
        # VP Head (Output must be [0, 1])
        vp_h = self.vp_head_hidden(features)
        vp_vals = torch.sigmoid(self.vp_head_out(vp_h))
        
        return q_vals, vp_vals

    def output_forward(self, obs):
        """仅计算 Q 值"""
        ego_input = obs[:, 0]
        others_input = obs[:, 1:]
        ego = self.ego_embed(ego_input)
        others = self.other_embed(others_input)
        features, _ = self.attention(ego, others)
        
        q_h = self.q_head_hidden(features)
        return self.q_head_out(q_h)

    def vp_forward(self, obs):
        """仅计算 Psi 值"""
        ego_input = obs[:, 0]
        others_input = obs[:, 1:]
        ego = self.ego_embed(ego_input)
        others = self.other_embed(others_input)
        features, _ = self.attention(ego, others)
        
        vp_h = self.vp_head_hidden(features)
        return torch.sigmoid(self.vp_head_out(vp_h))

    def get_reg_loss(self, l1=1e-4, l2=1e-4):
        loss = 0
        loss += self.ego_embed.regularization_loss(l1, l2)
        loss += self.other_embed.regularization_loss(l1, l2)
        loss += self.q_head_hidden.regularization_loss(l1, l2)
        loss += self.q_head_out.regularization_loss(l1, l2)
        loss += self.vp_head_hidden.regularization_loss(l1, l2)
        loss += self.vp_head_out.regularization_loss(l1, l2)
        return loss