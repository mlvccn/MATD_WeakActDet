"""
双流特征提取 Backbone 网络
支持 RGB 和 Flow 两种输入模态的特征提取与融合
输出维度可配置，适配不同的下游任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.utils.model_zoo as model_zoo
import os
from typing import Tuple, Optional, List, Dict


__all__ = ['TwoStreamResNet', 'TwoStreamBackbone', 'resnet101_two_stream']


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 卷积"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class SingleStreamResNet(nn.Module):
    """
    单流 ResNet 骨干网络
    用于处理 RGB 或 Flow 单一模态的输入
    """

    def __init__(self, block, layers, channel=3, return_intermediate=False):
        self.inplanes = 64
        super(SingleStreamResNet, self).__init__()
        
        self.channel = channel
        self.return_intermediate = return_intermediate
        
        # 第一层卷积（可适配不同通道数的输入）
        self.conv1_custom = nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet 层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量 [B, C, H, W]
        Returns:
            特征图 [B, 2048, H/32, W/32] (对于 ResNet-101)
            如果 return_intermediate=True，返回中间层特征
        """
        x = self.conv1_custom(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)   # [B, 256, H/4, W/4]
        x2 = self.layer2(x1)  # [B, 512, H/8, W/8]
        x3 = self.layer3(x2)  # [B, 1024, H/16, W/16]
        x4 = self.layer4(x3)  # [B, 2048, H/32, W/32]
        
        if self.return_intermediate:
            return {'layer1': x1, 'layer2': x2, 'layer3': x3, 'layer4': x4}
        
        return x4


class FeatureFusionModule(nn.Module):
    """
    特征融合模块
    支持多种融合策略：相加、拼接 + 卷积、注意力融合
    可配置输出维度
    """
    
    def __init__(self, in_channels=2048, out_channels=512, fusion_type='concat_conv', attention=False):
        super(FeatureFusionModule, self).__init__()
        
        self.fusion_type = fusion_type
        self.attention = attention
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if fusion_type == 'sum':
            # 简单相加，需要 in_channels == out_channels
            if in_channels != out_channels:
                self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            else:
                self.proj = None
            
        elif fusion_type == 'concat_conv':
            # 拼接后卷积融合
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            
        elif fusion_type == 'gate':
            # 门控融合
            self.gate_conv = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Sigmoid()
            )
            if in_channels != out_channels:
                self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            else:
                self.proj = None
            
        elif fusion_type == 'bilinear':
            # 双线性融合
            self.bilinear_proj = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False)
            
        # 注意力机制
        if attention:
            self.attention_rgb = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // 4, 1, kernel_size=1),
                nn.Sigmoid()
            )
            self.attention_flow = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // 4, 1, kernel_size=1),
                nn.Sigmoid()
            )

    def forward(self, rgb_feat, flow_feat):
        """
        融合 RGB 和 Flow 特征
        Args:
            rgb_feat: RGB 特征 [B, C, H, W]
            flow_feat: Flow 特征 [B, C, H, W]
        Returns:
            融合后的特征 [B, out_channels, H, W]
        """
        if self.attention:
            # 应用注意力权重
            att_rgb = self.attention_rgb(rgb_feat)
            att_flow = self.attention_flow(flow_feat)
            rgb_feat = rgb_feat * att_rgb
            flow_feat = flow_feat * att_flow
        
        if self.fusion_type == 'sum':
            if self.proj is not None:
                rgb_feat = self.proj(rgb_feat)
                flow_feat = self.proj(flow_feat)
            return rgb_feat + flow_feat
            
        elif self.fusion_type == 'concat_conv':
            concat_feat = torch.cat([rgb_feat, flow_feat], dim=1)
            return self.fusion_conv(concat_feat)
            
        elif self.fusion_type == 'gate':
            concat_feat = torch.cat([rgb_feat, flow_feat], dim=1)
            gate = self.gate_conv(concat_feat)
            fused = rgb_feat * gate + flow_feat * (1 - gate)
            if self.proj is not None:
                fused = self.proj(fused)
            return fused
            
        elif self.fusion_type == 'bilinear':
            concat_feat = torch.cat([rgb_feat, flow_feat], dim=1)
            return self.bilinear_proj(concat_feat)
            
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")


class TwoStreamResNet(nn.Module):
    """
    双流 ResNet 骨干网络
    支持 RGB 和 Flow 两种输入模态，可提取双流特征并进行融合
    """

    def __init__(self, 
                 block=Bottleneck,
                 layers=[3, 4, 23, 3],
                 rgb_channels=3,
                 flow_channels=20,
                 pretrained=True,
                 fusion_type='concat_conv',
                 use_attention=False,
                 return_both=False,
                 out_channels=512):
        """
        初始化双流网络
        Args:
            block: ResNet block 类型
            layers: 每层的 block 数量
            rgb_channels: RGB 输入通道数 (默认 3)
            flow_channels: Flow 输入通道数 (默认 20，对应 10 帧光流的 x/y 分量)
            pretrained: 是否加载预训练权重
            fusion_type: 融合类型 ('sum', 'concat_conv', 'gate', 'bilinear')
            use_attention: 是否使用注意力机制
            return_both: 是否同时返回 RGB 和 Flow 特征（不融合）
            out_channels: 输出特征通道数 (默认 512，适配 Transformer)
        """
        super(TwoStreamResNet, self).__init__()
        
        self.return_both = return_both
        self.fusion_type = fusion_type
        self.block = block
        self.out_channels = out_channels
        
        # RGB 流骨干网络
        self.rgb_stream = SingleStreamResNet(
            block, layers, channel=rgb_channels, return_intermediate=False
        )
        
        # Flow 流骨干网络
        self.flow_stream = SingleStreamResNet(
            block, layers, channel=flow_channels, return_intermediate=False
        )
        
        # 特征融合模块
        if not return_both:
            self.fusion_module = FeatureFusionModule(
                in_channels=512 * block.expansion,  # 2048 for Bottleneck
                out_channels=out_channels,
                fusion_type=fusion_type,
                attention=use_attention
            )
        
        # 加载预训练权重
        if pretrained:
            self._load_pretrained_weights()

    def _load_pretrained_weights(self):
        """加载 ImageNet 预训练权重"""
        try:
            # 加载预训练的 ResNet 权重
            pretrain_dict = model_zoo.load_url(model_urls['resnet101'])
            
            # 处理 RGB 流权重
            rgb_dict = self._transform_weights(pretrain_dict, self.rgb_stream.channel)
            self.rgb_stream.load_state_dict(rgb_dict, strict=False)
            
            # Flow 流使用相同的权重（平均到多通道）
            flow_dict = self._transform_weights(pretrain_dict, self.flow_stream.channel)
            self.flow_stream.load_state_dict(flow_dict, strict=False)
            
            print("Pretrained weights loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")

    def _transform_weights(self, pretrain_dict, channel):
        """转换预训练权重以适配不同通道数"""
        model_dict = self.rgb_stream.state_dict()
        
        # 过滤出匹配的键
        weight_dict = {k: v for k, v in pretrain_dict.items() if k in model_dict}
        
        # 处理第一层卷积权重
        if 'conv1.weight' in pretrain_dict:
            w3 = pretrain_dict['conv1.weight']
            if channel == 3:
                wt = w3
            else:
                # 将 3 通道权重扩展到多通道
                wt = self._expand_conv_weights(w3, channel)
            weight_dict['conv1_custom.weight'] = wt
        
        model_dict.update(weight_dict)
        return model_dict

    def _expand_conv_weights(self, conv_weight, target_channels):
        """
        将 3 通道的卷积权重扩展到目标通道数
        通过平均原始通道的方式
        """
        # 计算原始 3 通道的平均值
        S = conv_weight[:, 0:3, :, :].sum(dim=1)
        avg = S / 3.0
        
        # 创建新的权重张量
        new_weight = torch.FloatTensor(conv_weight.shape[0], target_channels, 
                                       conv_weight.shape[2], conv_weight.shape[3])
        
        # 用平均值填充所有通道
        for i in range(target_channels):
            new_weight[:, i, :, :] = avg
        
        return new_weight

    def forward(self, rgb_input, flow_input):
        """
        前向传播
        Args:
            rgb_input: RGB 输入 [B, 3, H, W]
            flow_input: Flow 输入 [B, 20, H, W] (10 帧光流，每帧 2 通道)
        Returns:
            融合特征 [B, out_channels, H/32, W/32]
            如果 return_both=True，返回 (rgb_feat, flow_feat)
        """
        # 提取 RGB 特征
        rgb_feat = self.rgb_stream(rgb_input)
        
        # 提取 Flow 特征
        flow_feat = self.flow_stream(flow_input)
        
        if self.return_both:
            # 返回两个流的特征（不融合）
            return rgb_feat, flow_feat
        
        # 融合特征
        fused_feat = self.fusion_module(rgb_feat, flow_feat)
        
        return fused_feat

    def extract_rgb_features(self, rgb_input):
        """仅提取 RGB 特征"""
        return self.rgb_stream(rgb_input)
    
    def extract_flow_features(self, flow_input):
        """仅提取 Flow 特征"""
        return self.flow_stream(flow_input)
    
    def extract_multi_scale_features(self, rgb_input, flow_input):
        """
        提取多尺度特征（用于 FPN 等结构）
        Returns:
            dict: 包含多尺度特征的字典
        """
        self.rgb_stream.return_intermediate = True
        self.flow_stream.return_intermediate = True
        
        rgb_feats = self.rgb_stream(rgb_input)
        flow_feats = self.flow_stream(flow_input)
        
        # 融合每个尺度的特征
        fused_feats = {}
        for key in ['layer1', 'layer2', 'layer3', 'layer4']:
            fused_feats[key] = self.fusion_module(rgb_feats[key], flow_feats[key])
        
        self.rgb_stream.return_intermediate = False
        self.flow_stream.return_intermediate = False
        
        return fused_feats


class TwoStreamBackbone(nn.Module):
    """
    简化的双流 Backbone，用于 RoI 特征提取
    与原有代码兼容
    """
    
    def __init__(self, 
                 pretrained=True, 
                 rgb_channels=3, 
                 flow_channels=20,
                 fusion_type='concat_conv',
                 out_channels=512):
        super(TwoStreamBackbone, self).__init__()
        
        # 创建双流网络
        self.two_stream = TwoStreamResNet(
            block=Bottleneck,
            layers=[3, 4, 23, 3],  # ResNet-101
            rgb_channels=rgb_channels,
            flow_channels=flow_channels,
            pretrained=pretrained,
            fusion_type=fusion_type,
            return_both=False,
            out_channels=out_channels
        )
        
    def forward(self, rgb_input, flow_input):
        """
        前向传播
        Args:
            rgb_input: RGB 输入 [B, 3, H, W]
            flow_input: Flow 输入 [B, 20, H, W]
        Returns:
            融合特征 [B, out_channels, H/32, W/32]
        """
        return self.two_stream(rgb_input, flow_input)
    
    def load_state_dict(self, state_dict, strict=True):
        """加载状态字典"""
        self.two_stream.load_state_dict(state_dict, strict=strict)
    
    @classmethod
    def from_pretrained(cls, rgb_ckpt_path, flow_ckpt_path=None, 
                        rgb_channels=3, flow_channels=20,
                        fusion_type='concat_conv', device='cuda',
                        out_channels=512):
        """
        从预训练的 checkpoint 加载双流 Backbone
        Args:
            rgb_ckpt_path: RGB 分支的 checkpoint 路径
            flow_ckpt_path: Flow 分支的 checkpoint 路径（如果为 None，则使用 RGB 权重初始化）
            rgb_channels: RGB 输入通道数
            flow_channels: Flow 输入通道数
            fusion_type: 融合类型
            device: 设备类型
            out_channels: 输出特征通道数 (默认 512，适配 Transformer)
        Returns:
            加载了预训练权重的 TwoStreamBackbone 模型
        """
        # 创建模型（不加载预训练权重）
        model = cls(
            pretrained=False,
            rgb_channels=rgb_channels,
            flow_channels=flow_channels,
            fusion_type=fusion_type,
            out_channels=out_channels
        ).to(device)
        
        # 加载 RGB checkpoint
        print(f"Loading RGB checkpoint from: {rgb_ckpt_path}")
        rgb_ckpt = torch.load(rgb_ckpt_path, map_location=device)
        
        # 处理不同的 checkpoint 格式
        if isinstance(rgb_ckpt, dict) and 'state_dict' in rgb_ckpt:
            rgb_state_dict = rgb_ckpt['state_dict']
        elif isinstance(rgb_ckpt, dict):
            rgb_state_dict = rgb_ckpt
        else:
            raise ValueError(f"Unknown checkpoint format for RGB: {type(rgb_ckpt)}")
        
        # 过滤并加载 RGB 权重到 rgb_stream
        rgb_stream_dict = {}
        for key, value in rgb_state_dict.items():
            # 移除可能的前缀
            key_clean = key.replace('module.', '').replace('backbone.', '')
            # 添加 rgb_stream 前缀
            if key_clean.startswith('conv1_custom') or key_clean.startswith('bn1') or \
               key_clean.startswith('layer1') or key_clean.startswith('layer2') or \
               key_clean.startswith('layer3') or key_clean.startswith('layer4'):
                rgb_stream_dict[f'rgb_stream.{key_clean}'] = value
        
        # 加载 RGB 权重
        model.two_stream.rgb_stream.load_state_dict(rgb_stream_dict, strict=False)
        print(f"RGB weights loaded successfully")
        
        # 加载 Flow checkpoint（如果有）
        if flow_ckpt_path is not None and os.path.exists(flow_ckpt_path):
            print(f"Loading Flow checkpoint from: {flow_ckpt_path}")
            flow_ckpt = torch.load(flow_ckpt_path, map_location=device)
            
            if isinstance(flow_ckpt, dict) and 'state_dict' in flow_ckpt:
                flow_state_dict = flow_ckpt['state_dict']
            elif isinstance(flow_ckpt, dict):
                flow_state_dict = flow_ckpt
            else:
                raise ValueError(f"Unknown checkpoint format for Flow: {type(flow_ckpt)}")
            
            # 过滤并加载 Flow 权重到 flow_stream
            flow_stream_dict = {}
            for key, value in flow_state_dict.items():
                key_clean = key.replace('module.', '').replace('backbone.', '')
                if key_clean.startswith('conv1_custom') or key_clean.startswith('bn1') or \
                   key_clean.startswith('layer1') or key_clean.startswith('layer2') or \
                   key_clean.startswith('layer3') or key_clean.startswith('layer4'):
                    flow_stream_dict[f'flow_stream.{key_clean}'] = value
            
            # 加载 Flow 权重
            model.two_stream.flow_stream.load_state_dict(flow_stream_dict, strict=False)
            print(f"Flow weights loaded successfully")
        else:
            # 如果没有 Flow checkpoint，使用 RGB 权重初始化 Flow 分支
            print("No Flow checkpoint provided, initializing Flow stream with RGB weights")
            rgb_weights = model.two_stream.rgb_stream.state_dict()
            flow_weights = model.two_stream.flow_stream.state_dict()
            
            # 复制 RGB 权重到 Flow（需要处理通道数不同的情况）
            for key in flow_weights.keys():
                if key in rgb_weights:
                    if rgb_weights[key].shape == flow_weights[key].shape:
                        flow_weights[key] = rgb_weights[key].clone()
                    elif 'conv1_custom.weight' in key:
                        # 第一层卷积通道数不同，需要扩展
                        rgb_w = rgb_weights[key]  # [64, 3, 7, 7]
                        flow_w = flow_weights[key]  # [64, flow_channels, 7, 7]
                        # 重复 RGB 权重以填充 Flow 通道
                        repeat_factor = flow_channels // 3
                        remainder = flow_channels % 3
                        flow_w[:, :repeat_factor*3, :, :] = rgb_w.repeat(1, repeat_factor, 1, 1)
                        if remainder > 0:
                            flow_w[:, repeat_factor*3:, :, :] = rgb_w[:, :remainder, :, :]
                        flow_weights[key] = flow_w
            
            model.two_stream.flow_stream.load_state_dict(flow_weights)
            print("Flow stream initialized with RGB weights")
        
        model.eval()
        return model
    
    def save_checkpoint(self, path, optimizer=None, epoch=None, extra_info=None):
        """
        保存 checkpoint
        Args:
            path: 保存路径
            optimizer: 优化器（可选）
            epoch: 当前 epoch（可选）
            extra_info: 额外信息（可选）
        """
        checkpoint = {
            'state_dict': self.state_dict(),
        }
        
        if optimizer is not None:
            checkpoint['optimizer'] = optimizer.state_dict()
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        if extra_info is not None:
            checkpoint.update(extra_info)
        
        # 保存到临时文件，然后重命名，避免写入中断
        temp_path = path + '.tmp'
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)
        print(f"Checkpoint saved to: {path}")


def resnet101_two_stream(pretrained=True, rgb_channels=3, flow_channels=20, 
                         fusion_type='concat_conv', use_attention=False,
                         out_channels=512):
    """
    创建 ResNet-101 双流网络
    Args:
        pretrained: 是否加载预训练权重
        rgb_channels: RGB 输入通道数
        flow_channels: Flow 输入通道数
        fusion_type: 融合类型 ('sum', 'concat_conv', 'gate', 'bilinear')
        use_attention: 是否使用注意力机制
        out_channels: 输出特征通道数 (默认 512，适配 Transformer)
    Returns:
        TwoStreamResNet 模型
    """
    model = TwoStreamResNet(
        block=Bottleneck,
        layers=[3, 4, 23, 3],
        rgb_channels=rgb_channels,
        flow_channels=flow_channels,
        pretrained=pretrained,
        fusion_type=fusion_type,
        use_attention=use_attention,
        out_channels=out_channels
    )
    return model


# 测试代码
if __name__ == '__main__':
    print("Testing Two-Stream Backbone...")
    
    # 创建模型（输出 512 通道，适配 Transformer）
    model = resnet101_two_stream(pretrained=False, fusion_type='concat_conv', out_channels=512)
    model.eval()
    
    # 创建测试输入
    batch_size = 2
    rgb_input = torch.randn(batch_size, 3, 224, 224)
    flow_input = torch.randn(batch_size, 20, 224, 224)
    
    print(f"RGB input shape: {rgb_input.shape}")
    print(f"Flow input shape: {flow_input.shape}")
    
    # 测试前向传播
    with torch.no_grad():
        # 测试融合模式
        output = model(rgb_input, flow_input)
        print(f"Fused output shape: {output.shape}")  # 应该是 [B, 512, H/32, W/32]
        
        # 测试双输出模式
        model.return_both = True
        rgb_feat, flow_feat = model(rgb_input, flow_input)
        print(f"RGB feature shape: {rgb_feat.shape}")  # [B, 2048, H/32, W/32]
        print(f"Flow feature shape: {flow_feat.shape}")  # [B, 2048, H/32, W/32]
        
        # 测试多尺度特征提取
        model.return_both = False
        model.two_stream.rgb_stream.return_intermediate = True
        model.two_stream.flow_stream.return_intermediate = True
        multi_scale = model.two_stream.extract_multi_scale_features(rgb_input, flow_input)
        for key, val in multi_scale.items():
            print(f"{key} fused feature shape: {val.shape}")
    
    print("\nTest completed successfully!")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")