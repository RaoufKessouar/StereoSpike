import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional, layer, neuron, surrogate

from blocks import ConvIFBlock, DepthPredictionBlock, NNUpsampleIFBlock, SEWResBlock


class NeuromorphicNet(nn.Module):
    """
    Base minimale inspiree du repo officiel.
    Elle donne quelques methodes utiles pour manipuler les etats internes des
    neurones spiking.
    """
    def __init__(self):
        super().__init__()

    def detach(self):
        for module in self.modules():
            if isinstance(module, neuron.BaseNode):
                module.v.detach_()
            elif isinstance(module, layer.Dropout):
                module.mask.detach_()

    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StereoSpike(NeuromorphicNet):
    """
    Version personnelle de StereoSpike, rapprochee de l'architecture des auteurs.

    Entree acceptee :
        (B, 4, H, W) ou (B, 1, 4, H, W)

    Sortie :
        predictions : [depth1, depth2, depth3, depth4]
            chaque depth est de forme (B, 1, H, W)
        spike_tensors : tenseurs intermediaires utiles pour regulariser l'activite
    """
    def __init__(
        self,
        in_channels=4,
        multiply_factor=1.0,
        v_threshold=1.0,
        v_reset=0.0,
        surrogate_function=None,
        detach_reset=True,
    ):
        super().__init__()
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()

        self.in_channels = in_channels
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.surrogate_function = surrogate_function
        self.detach_reset = detach_reset
        self.multiply_factor = multiply_factor

        self.bottom = ConvIFBlock(
            in_channels,
            32,
            kernel_size=5,
            stride=1,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

        self.conv1 = ConvIFBlock(
            32,
            64,
            kernel_size=5,
            stride=2,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.conv2 = ConvIFBlock(
            64,
            128,
            kernel_size=5,
            stride=2,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.conv3 = ConvIFBlock(
            128,
            256,
            kernel_size=5,
            stride=2,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.conv4 = ConvIFBlock(
            256,
            512,
            kernel_size=5,
            stride=2,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

        self.bottleneck = nn.Sequential(
            SEWResBlock(
                512,
                connect_function="ADD",
                multiply_factor=multiply_factor,
                v_threshold=v_threshold,
                v_reset=v_reset,
                surrogate_function=surrogate_function,
                detach_reset=detach_reset,
            ),
            SEWResBlock(
                512,
                connect_function="ADD",
                multiply_factor=multiply_factor,
                v_threshold=v_threshold,
                v_reset=v_reset,
                surrogate_function=surrogate_function,
                detach_reset=detach_reset,
            ),
        )

        self.deconv4 = NNUpsampleIFBlock(
            512,
            256,
            kernel_size=5,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.deconv3 = NNUpsampleIFBlock(
            256,
            128,
            kernel_size=5,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.deconv2 = NNUpsampleIFBlock(
            128,
            64,
            kernel_size=5,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )
        self.deconv1 = NNUpsampleIFBlock(
            64,
            32,
            kernel_size=5,
            multiply_factor=multiply_factor,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

        self.predict_depth4 = DepthPredictionBlock(256, kernel_size=3, multiply_factor=multiply_factor, bias=True)
        self.predict_depth3 = DepthPredictionBlock(128, kernel_size=3, multiply_factor=multiply_factor, bias=True)
        self.predict_depth2 = DepthPredictionBlock(64, kernel_size=3, multiply_factor=multiply_factor, bias=True)
        self.predict_depth1 = DepthPredictionBlock(32, kernel_size=3, multiply_factor=multiply_factor, bias=True)

        self.Ineurons = neuron.IFNode(
            v_threshold=float("inf"),
            v_reset=0.0,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
        )

    def _prepare_input(self, x):
        if x.dim() == 5:
            return x[:, 0, :, :, :]
        if x.dim() == 4:
            return x
        raise ValueError(f"StereoSpike attend une entree 4D ou 5D, recu shape={tuple(x.shape)}")

    def forward(self, x):
        frame = self._prepare_input(x)
        input_size = frame.shape[-2:]

        out_bottom = self.bottom(frame)

        out_conv1 = self.conv1(out_bottom)
        out_conv2 = self.conv2(out_conv1)
        out_conv3 = self.conv3(out_conv2)
        out_conv4 = self.conv4(out_conv3)

        out_rconv = self.bottleneck(out_conv4)

        out_deconv4 = self.deconv4(out_rconv, out_conv3.shape[-2:])
        out_add4 = out_deconv4 + out_conv3
        self.Ineurons(self.predict_depth4(out_add4, input_size))
        depth4 = self.Ineurons.v.clone()

        out_deconv3 = self.deconv3(out_add4, out_conv2.shape[-2:])
        out_add3 = out_deconv3 + out_conv2
        self.Ineurons(self.predict_depth3(out_add3, input_size))
        depth3 = self.Ineurons.v.clone()

        out_deconv2 = self.deconv2(out_add3, out_conv1.shape[-2:])
        out_add2 = out_deconv2 + out_conv1
        self.Ineurons(self.predict_depth2(out_add2, input_size))
        depth2 = self.Ineurons.v.clone()

        out_deconv1 = self.deconv1(out_add2, out_bottom.shape[-2:])
        out_add1 = out_deconv1 + out_bottom
        self.Ineurons(self.predict_depth1(out_add1, input_size))
        depth1 = self.Ineurons.v.clone()

        spike_tensors = [out_rconv, out_add4, out_add3, out_add2, out_add1]
        return [depth1, depth2, depth3, depth4], spike_tensors

    def predict(self, x):
        predictions, _ = self.forward(x)
        return predictions[0]

    def set_init_depths_potentials(self, depth_prior):
        self.Ineurons.v = depth_prior


if __name__ == "__main__":
    model = StereoSpike()
    functional.reset_net(model)

    x = torch.randn(1, 1, 4, 260, 346)
    preds, spikes = model(x)

    print([p.shape for p in preds])
    print([s.shape for s in spikes])
