import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.clock_driven import neuron, surrogate


class MultiplyBy(nn.Module):
    """
    Multiplie le courant avant le neurone spiking.

    Les auteurs l'utilisent pour limiter le probleme de neurones qui ne
    spikent presque jamais en l'absence de BatchNorm.
    """
    def __init__(self, factor=1.0, learnable=False):
        super().__init__()
        if learnable:
            self.factor = nn.Parameter(torch.tensor(float(factor)))
        else:
            self.factor = float(factor)

    def forward(self, x):
        return x * self.factor


class ConvIFBlock(nn.Module):
    """
    Conv2d + facteur multiplicatif + neurone IF.

    C'est le bloc de base utilise par StereoSpike dans l'encodeur et le
    decodeur.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=None,
        bias=False,
        multiply_factor=1.0,
        v_threshold=1.0,
        v_reset=0.0,
        surrogate_function=None,
        detach_reset=True,
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
            ),
            MultiplyBy(multiply_factor),
            neuron.IFNode(
                v_threshold=v_threshold,
                v_reset=v_reset,
                surrogate_function=surrogate_function,
                detach_reset=detach_reset,
            ),
        )

    def forward(self, x):
        return self.block(x)


class NNConvUpsampling(nn.Module):
    """
    Upsampling nearest-neighbor + convolution valide.

    Les auteurs upsamplent vers target_size + kernel_size - 1, puis font une
    convolution sans padding. Apres la convolution, on retombe exactement sur
    target_size.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            bias=bias,
        )

    def forward(self, x, target_size):
        up_size = (
            int(target_size[0]) + self.kernel_size - 1,
            int(target_size[1]) + self.kernel_size - 1,
        )
        x = F.interpolate(x, size=up_size, mode="nearest")
        return self.conv(x)


class NNUpsampleIFBlock(nn.Module):
    """
    Bloc decodeur : NNConvUpsampling + MultiplyBy + IFNode.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        multiply_factor=1.0,
        v_threshold=1.0,
        v_reset=0.0,
        surrogate_function=None,
        detach_reset=True,
    ):
        super().__init__()
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()

        self.up = NNConvUpsampling(in_channels, out_channels, kernel_size, bias=False)
        self.scale = MultiplyBy(multiply_factor)
        self.neuron = neuron.IFNode(
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

    def forward(self, x, target_size):
        x = self.up(x, target_size)
        x = self.scale(x)
        return self.neuron(x)


class DepthPredictionBlock(nn.Module):
    """
    Projection d'un niveau du decodeur vers une carte de profondeur pleine taille.
    """
    def __init__(self, in_channels, kernel_size=3, multiply_factor=1.0, bias=True):
        super().__init__()
        self.up = NNConvUpsampling(in_channels, 1, kernel_size, bias=bias)
        self.scale = MultiplyBy(multiply_factor)

    def forward(self, x, target_size):
        return self.scale(self.up(x, target_size))


class SEWResBlock(nn.Module):
    """
    Spike-Element-Wise residual block.

    Structure proche du bloc utilise dans le repo officiel :
        Conv -> IF -> Conv -> IF -> connexion residuelle ADD.
    """
    def __init__(
        self,
        channels,
        connect_function="ADD",
        multiply_factor=1.0,
        v_threshold=1.0,
        v_reset=0.0,
        surrogate_function=None,
        detach_reset=True,
    ):
        super().__init__()
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()

        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            MultiplyBy(multiply_factor),
        )
        self.sn1 = neuron.IFNode(
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            MultiplyBy(multiply_factor),
        )
        self.sn2 = neuron.IFNode(
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

        self.connect_function = connect_function

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.sn1(out)
        out = self.conv2(out)
        out = self.sn2(out)

        if self.connect_function == "ADD":
            return out + identity
        if self.connect_function in {"MUL", "AND"}:
            return out * identity
        if self.connect_function == "NMUL":
            return identity * (1.0 - out)

        raise NotImplementedError(self.connect_function)


# Ancien nom garde pour compatibilite avec tes premiers tests.
SeparableConvolution = ConvIFBlock