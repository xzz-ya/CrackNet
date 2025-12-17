# 通道注意力模块
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# 空间注意力模块（Spatial Attention）
class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_pool, max_pool], dim=1)
        return self.sigmoid(self.conv(concat))


# CBAM 注意力模块（结合通道和空间注意力）
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x) * x  # 先通道注意力加权
        x = self.spatial_attention(x) * x  # 然后空间注意力加权
        return x


# SE模块（Squeeze-and-Excitation）
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通过全局平均池化得到每个通道的描述
        y = self.avg_pool(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        return x * self.sigmoid(y)  # 通道加权

#----------------------------------------------------------------------------------------------------------自创注意力
import torch
import torch.nn as nn

import torch
import torch.nn as nn

class SplitPoolAttention11(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SplitPoolAttention11, self).__init__()
        self.split_channels = in_channels // 2

        # 平均池化分支
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 输出1x1
        self.avg_fc = nn.Sequential(
            nn.Linear(self.split_channels, self.split_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(self.split_channels // reduction, self.split_channels, bias=False)  # 恢复维度
        )

        # 最大池化分支
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.max_fc = nn.Sequential(
            nn.Linear(self.split_channels, self.split_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(self.split_channels // reduction, self.split_channels, bias=False)  # 恢复维度
        )

        # 使用1x1卷积生成最终注意力权重
        self.attention_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道拆分
        x1, x2 = torch.split(x, self.split_channels, dim=1)

        # 平均池化分支
        avg_out = self.avg_pool(x1).view(x1.size(0), self.split_channels)  # 扁平化
        avg_out = self.avg_fc(avg_out).view(x1.size(0), self.split_channels, 1, 1)  # 恢复为特征图

        # 最大池化分支
        max_out = self.max_pool(x2).view(x2.size(0), self.split_channels)  # 扁平化
        max_out = self.max_fc(max_out).view(x2.size(0), self.split_channels, 1, 1)  # 恢复为特征图

        # 拼接
        merged = torch.cat([avg_out, max_out], dim=1)

        # 生成注意力权重
        attention = self.attention_conv(merged)
        attention = self.sigmoid(attention)  # Sigmoid生成注意力权重

        # 注意力加权输入特征
        out1 = x * attention

        return out1


class SplitPoolAttention3x3(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SplitPoolAttention3x3, self).__init__()
        self.split_channels = in_channels // 2

        # 平均池化分支
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 输出1x1
        self.avg_fc = nn.Sequential(
            nn.Linear(self.split_channels, self.split_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(self.split_channels // reduction, self.split_channels, bias=False)  # 恢复维度
        )

        # 最大池化分支
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # 输出1x1
        self.max_fc = nn.Sequential(
            nn.Linear(self.split_channels, self.split_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(self.split_channels // reduction, self.split_channels, bias=False)  # 恢复维度
        )

        # 使用3x3卷积生成最终的注意力权重
        self.attention_conv_3x3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道拆分
        x1, x2 = torch.split(x, self.split_channels, dim=1)

        # 平均池化分支
        avg_out = self.avg_pool(x1)  # 平均池化
        avg_out = avg_out.view(avg_out.size(0), self.split_channels)  # 扁平化
        avg_out = self.avg_fc(avg_out).view(x1.size(0), self.split_channels, 1, 1)  # 使用全连接层并恢复为特征图

        # 最大池化分支
        max_out = self.max_pool(x2)  # 最大池化
        max_out = max_out.view(max_out.size(0), self.split_channels)  # 扁平化
        max_out = self.max_fc(max_out).view(x2.size(0), self.split_channels, 1, 1)  # 使用全连接层并恢复为特征图

        # 拼接
        merged = torch.cat([avg_out, max_out], dim=1)

        # 生成3x3卷积注意力权重
        attention = self.attention_conv_3x3(merged)
        attention = self.sigmoid(attention)  # Sigmoid生成注意力权重

        # 注意力加权输入特征
        out2 = x * attention

        return out2


class SAF(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SAF, self).__init__()
        # 包含两种不同的SplitPoolAttention模块
        self.splitpool_attention_1 = SplitPoolAttention11(in_channels, reduction)
        self.splitpool_attention_3x3 = SplitPoolAttention3x3(in_channels, reduction)

    def forward(self, x):
        # 分别得到两个分支的输出
        out1 = self.splitpool_attention_1(x)  # 来自1x1卷积的输出
        out2 = self.splitpool_attention_3x3(x)  # 来自3x3卷积的输出

        # 相加得到最终输出
        out = out1 + out2  # 合并结果

        return out


#-----------------------------------------------------------------------------------------------------------
class SplitPoolAttention1(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SplitPoolAttention1, self).__init__()
        self.split_channels = in_channels // 2

        # 平均池化分支
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 输出1x1
        self.avg_fc = nn.Sequential(
            nn.Conv2d(self.split_channels, self.split_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.split_channels // reduction, self.split_channels, 1, bias=False)
        )

        # 最大池化分支
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.max_fc = nn.Sequential(
            nn.Conv2d(self.split_channels, self.split_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.split_channels // reduction, self.split_channels, 1, bias=False)
        )

        # 融合后的卷积生成最终权重
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道拆分
        x1, x2 = torch.split(x, self.split_channels, dim=1)

        # 平均池化分支
        avg_out = self.avg_pool(x1)
        avg_out = self.avg_fc(avg_out)

        # 最大池化分支
        max_out = self.max_pool(x2)
        max_out = self.max_fc(max_out)

        # 拼接
        merged = torch.cat([avg_out, max_out], dim=1)

        # 生成注意力权重
        attention = self.attention_conv(merged)

        # 注意力加权输入特征
        out = x * attention

        return out

#--------------------------------------------------------
class SELayer(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SELayer, self).__init__()
        # Squeeze操作: 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Excitation操作: 先全连接，降维再激活，再全连接，恢复维度
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),  # 恢复维度
            nn.Sigmoid()  # Sigmoid激活函数，用来生成每个通道的权重
        )

    def forward(self, x):
        # x: 输入的特征图 (batch_size, channel, height, width)

        # Squeeze: 全局平均池化，得到每个通道的统计信息
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)

        # Excitation: 生成通道权重
        y = self.fc(y).view(b, c, 1, 1)

        # 重标定每个通道的特征
        return x * y.expand_as(x)
import torch
import torch.nn as nn
# 加一个简单SE注意力
class SEBlock1(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock1, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DoubleConvWithConvAndAttention(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConvWithConvAndAttention, self).__init__()
        if mid_channels is None:
            mid_channels = out_channels

        branch_channels = mid_channels // 3  # 每个分支分配一部分通道

        # 分支1：小感受野卷积（3x3）
        self.branch_small = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 分支2：大感受野卷积（5x5）
        self.branch_large = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 分支3：空洞卷积（dilation=2，感受野翻倍）
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 融合卷积
        self.fusion = nn.Sequential(
            nn.Conv2d(branch_channels * 3, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # SE注意力模块（加在融合后）
        self.se = SEBlock1(out_channels)
    def forward(self, x):
        # 三个分支提取特征
        out1 = self.branch_small(x)
        out2 = self.branch_large(x)
        out3 = self.branch_dilated(x)

        # 拼接
        out = torch.cat([out1, out2, out3], dim=1)

        # 融合卷积
        out = self.fusion(out)
        # 加SE注意力
        out = self.se(out)

        return out


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.pool = nn.MaxPool2d(2, stride=2)
        self.conv = LightweightMultiScaleAttentionBlock(in_channels, out_channels)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn

# 示例：Squeeze-and-Excitation（SE）模块
class SEBlock2(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock2, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.se(x)
        return x * scale

class MSFF(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(MSFF, self).__init__()
        if not mid_channels:
            mid_channels = in_channels // 2  # If mid_channels is not specified, use half of in_channels

        # 第一分支：利用1x1卷积实现简单的特征通道保留和变换
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # 第二分支：采用1x1卷积降维，3x3卷积提取局部特征，随后1x1卷积恢复通道数
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        # 混合卷积层：将来自三个分支的输出在通道维度上连接后进行特征整合
        self.convmix = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock2(2 * in_channels)

    def forward(self, x):
        # 分别通过三个不同尺寸卷积分支处理输入
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        # 在通道维度上串联所有分支的输出
        x_f = torch.cat([x1, x2], dim=1)

        # 使用混合卷积层融合多尺度特征
        x_f=self.se(x_f)
        out = self.convmix(x_f)
        return out




class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = MSFF(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConvWithConvAndAttention(in_channels, out_channels)


    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        # 融合上一层Down输出特征与当前Up层输出特征
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )

class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation=1):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=padding,
                      groups=in_channels, dilation=dilation, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class ECABlock(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  # B x C x 1 x 1
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # B x 1 x C -> B x 1 x C
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)

class LightweightMultiScaleAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        branch_channels = mid_channels // 2

        self.branch_standard = DepthwiseSeparableConv(in_channels, branch_channels, kernel_size=3, padding=1)
        self.branch_dilated = DepthwiseSeparableConv(in_channels, branch_channels, kernel_size=3, padding=2, dilation=2)

        self.fusion = nn.Sequential(
            nn.Conv2d(branch_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.attention = ECABlock(out_channels)

    def forward(self, x):
        out1 = self.branch_standard(x)
        out2 = self.branch_dilated(x)
        out = torch.cat([out1, out2], dim=1)
        out = self.fusion(out)
        out = self.attention(out)
        return out

class CrackNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2, bilinear: bool = True, base_c: int = 64,
                 attention=True):
        super(CrackNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        # 编码器部分：使用深度可分离卷积和注意力机制
        self.in_conv = LightweightMultiScaleAttentionBlock(in_channels, base_c)  #DoubleConvWithConvAndAttention
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)

        # 解码器部分：保持原始拼接逻辑并加入CBAM模块
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.sa1=SAF(in_channels=64)  #SplitPoolAttentionCombine   SELayer
        self.sa2=SAF(in_channels=128)
        self.sa3=SAF(in_channels=256)
        self.sa4=SAF(in_channels=512)

        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)
        # print(x1.size())
        x1 = self.sa1(x1)+x1
        x2 = self.down1(x1)
        x2 = self.sa2(x2)+x2
        x3 = self.down2(x2)
        x3 = self.sa3(x3)+x3
        x4 = self.down3(x3)
        x4 = self.sa4(x4)+x4
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        return logits


if __name__ == "__main__":
    main()
