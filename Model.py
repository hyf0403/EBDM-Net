import torch
import torch.nn as nn
from SSRA import SSRA

class DepthwiseSeparableDilatedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, stride, padding=None, bias=False,
                 use_bn=True):

        super().__init__()

        if padding is None:
            padding = dilation * (kernel_size - 1) // 2

        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias
        )

        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias
        )

        self.use_bn = use_bn
        if use_bn:
            self.bn_depthwise = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        x = self.depthwise(x)
        if self.use_bn:
            x = self.bn_depthwise(x)

        x = self.pointwise(x)

        return x


class MDDconv(nn.Module):
    def __init__(self, bandnumber, endnumber_number, col):
        super(MDDconv, self).__init__()
        self.layer1 = nn.Sequential(
            DepthwiseSeparableDilatedConv(bandnumber, 32*endnumber_number, kernel_size=3, dilation=2, stride=1),
            nn.BatchNorm2d(32*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(32*endnumber_number, 16*endnumber_number, kernel_size=3, dilation=2,stride=1),
            nn.BatchNorm2d(16*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(16*endnumber_number, 8*endnumber_number, kernel_size=3, dilation=2,stride=1),
            nn.BatchNorm2d(8*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(8*endnumber_number, endnumber_number, kernel_size=3, dilation=2,stride=1),
        )
        self.layer2 = nn.Sequential(
            DepthwiseSeparableDilatedConv(bandnumber, 32*endnumber_number, kernel_size=5, dilation=3, stride=1),
            nn.BatchNorm2d(32*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(32*endnumber_number, 16*endnumber_number, kernel_size=5, dilation=3,stride=1),
            nn.BatchNorm2d(16*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(16*endnumber_number, 8*endnumber_number, kernel_size=5, dilation=3,stride=1),
            nn.BatchNorm2d(8*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(8*endnumber_number, endnumber_number, kernel_size=5, dilation=3,stride=1),
        )
        self.layer3 = nn.Sequential(
            DepthwiseSeparableDilatedConv(bandnumber, 32*endnumber_number, kernel_size=7, dilation=4, stride=1),
            nn.BatchNorm2d(32*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(32*endnumber_number, 16*endnumber_number, kernel_size=7, dilation=4,stride=1),
            nn.BatchNorm2d(16*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(16*endnumber_number, 8*endnumber_number, kernel_size=7, dilation=4,stride=1),
            nn.BatchNorm2d(8*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(8*endnumber_number, endnumber_number, kernel_size=7, dilation=4,stride=1),
        )
        self.layer4 = nn.Sequential(
            DepthwiseSeparableDilatedConv(bandnumber, 32*endnumber_number, kernel_size=9, dilation=5, stride=1),
            nn.BatchNorm2d(32*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(32*endnumber_number, 16*endnumber_number, kernel_size=9, dilation=5,stride=1),
            nn.BatchNorm2d(16*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(16*endnumber_number, 8*endnumber_number, kernel_size=9, dilation=5,stride=1),
            nn.BatchNorm2d(8*endnumber_number),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableDilatedConv(8*endnumber_number, endnumber_number, kernel_size=9, dilation=5,stride=1),
        )

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(x)
        x3 = self.layer3(x)
        x4 = self.layer4(x)

        return x1, x2, x3, x4

class EMlayer(nn.Module):
    def __init__(self, bandnumber, col, endmenber_number):
        super(EMlayer, self).__init__()
        self.bandnumber = bandnumber
        self.col = col
        self.endmenber = endmenber_number
        self.layer1 = nn.Sequential(
            nn.Conv2d(100, 50, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(50),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(50, 25, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(25),
            nn.ReLU()
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(25, 1, kernel_size=3, stride=1, padding=1, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3 = self.sigmoid(x3)

        return x3

class Unmixing(nn.Module):
    def __init__(self, band_Number, endmember_number, drop_out, col, line):
        super(Unmixing, self).__init__()
        self.endmember_number = endmember_number
        self.band_number = band_Number
        self.col = col
        self.line = line
        self.EM_layer = EMlayer(band_Number, col, endmember_number)
        self.MDD = MDDconv(band_Number, endmember_number, col)
        self.SCSA = SSRA(band_Number)

        self.SpectralLayer3= nn.Sequential(
            nn.Conv2d(band_Number, 32 * endmember_number, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(32 * endmember_number),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32 * endmember_number, 16 * endmember_number, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(16 * endmember_number),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16 * endmember_number, 8 * endmember_number, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(8 * endmember_number),
            nn.LeakyReLU(0.2),
            nn.Conv2d(8 * endmember_number, endmember_number, kernel_size=1, stride=1, padding=0),
        )

        self.softmax = nn.Sequential(nn.Softmax(dim=1))
        self.sigmoid = nn.Sigmoid()

        self.P_learner1 = nn.Sequential(
            nn.Conv2d(band_Number, band_Number//2, kernel_size=3, stride=1, padding=1),

            nn.Conv2d(band_Number//2, band_Number//4, kernel_size=3, stride=1, padding=1),

            nn.Conv2d(band_Number//4, 1, kernel_size=3, stride=1, padding=1)
        )

        self.P_learner2 = nn.Sequential(
            nn.Conv2d(band_Number, band_Number//2, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(band_Number//2, band_Number//4, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(band_Number//4, 1, kernel_size=3, stride=1, padding=1)
        )

        self.psoftmax = nn.Softmax(dim=1)

    def forward(self, original_hsi, EM):
        o1 = original_hsi
        original_hsi = self.SCSA(original_hsi)
        s1 = self.SpectralLayer3(original_hsi)
        b1, b2, b3, b4 = self.MDD(original_hsi)

        a1 = s1 + (b1 + b2 + b3 + b4)/4

        A_hat = self.softmax(a1)
        endmember = self.EM_layer(EM).squeeze()
        A_hat1 = torch.reshape(A_hat,(self.endmember_number, self.col * self.line))
        res = endmember.T @ A_hat1
        res = res.unsqueeze(0)

        y1 = torch.reshape(res, (1, self.band_number, self.col, self.line))
        y2 = o1 * y1

        P1 = self.P_learner1(y1) # 线性
        P2 = self.P_learner2(y2) # 非线性

        P = torch.cat((P1, P2), dim=1)
        P = self.psoftmax(P)

        temp1 = P[:, 1, :, :].repeat(1, self.band_number, 1, 1)  # P
        temp2 = 1 - temp1  # 1-P
        top = temp2 * y1
        bottom = 1 - temp1 * y1
        res2 = top / bottom

        return A_hat, res, res2, endmember




