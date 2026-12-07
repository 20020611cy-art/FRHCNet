import torch
import torch.nn as nn
import torch.nn.functional as F


class UPerHead(nn.Module):
    """
    Simplified UPerNet Decoder
    - Remove PPM
    - Keep Top-down FPN
    - Remove final feature concatenation
    - Predict directly from the final fused feature
    """

    def __init__(
        self,
        in_channels=[64, 128, 384, 512],
        num_classes=2,
        channels=512,
        norm_layer=nn.BatchNorm2d,
        align_corners=False,
    ):
        super(UPerHead, self).__init__()

        self.in_channels = in_channels
        self.channels = channels
        self.align_corners = align_corners

        ####################################################
        # Lateral Convs (1×1)
        ####################################################
        self.lateral_convs = nn.ModuleList()

        for c in in_channels:
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(c, channels, kernel_size=1),
                    norm_layer(channels),
                    nn.ReLU(inplace=True),
                )
            )

        ####################################################
        # FPN Convs (3×3)
        ####################################################
        self.fpn_convs = nn.ModuleList()

        for _ in in_channels:
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    norm_layer(channels),
                    nn.ReLU(inplace=True),
                )
            )

        ####################################################
        # Segmentation Head
        ####################################################
        self.conv_seg = nn.Conv2d(
            channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, inputs):
        """
        inputs:
            C1: 1/4
            C2: 1/8
            C3: 1/16
            C4: 1/32
        """

        ####################################################
        # Step1: Channel Projection
        ####################################################
        laterals = [
            lateral(inputs[i])
            for i, lateral in enumerate(self.lateral_convs)
        ]

        ####################################################
        # Step2: Top Feature Refinement
        ####################################################
        laterals[-1] = self.fpn_convs[-1](laterals[-1])

        ####################################################
        # Step3: Top-down Fusion
        ####################################################
        for i in range(len(laterals) - 1, 0, -1):

            up_feat = F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode="bilinear",
                align_corners=self.align_corners,
            )

            laterals[i - 1] = laterals[i - 1] + up_feat

            laterals[i - 1] = self.fpn_convs[i - 1](laterals[i - 1])

        ####################################################
        # Step4: Prediction
        ####################################################
        output = self.conv_seg(laterals[0])

        return output