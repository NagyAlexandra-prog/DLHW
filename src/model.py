"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class TileMIL(nn.Module):
    """A page as a bag of full-resolution text tiles (multiple-instance learning).

    Every tile goes through the same ImageNet backbone and the mean + max
    pooling of PretrainedCNN; an attention layer weighs the tiles, and their
    weighted average becomes one logit for the page. Only the page has a
    label, so the attention learns by itself which tiles decide it (the
    character error rate is an average over the page's characters, so most
    of them should count; a badly blurred corner can still pull it down).

    Input (B, N, 1, T, T) from data.Tiles; tiles filled with PAD (< 0) are
    padding and get no weight. The attention and the output layer sit in
    `head`, so src/optim.py trains them at the head's learning rate.
    """

    def __init__(self, arch: str = "convnext_tiny", pretrained: bool = True, dropout: float = 0.0,
                 prior: float = 0.5, attn_dim: int = 128):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        d = 2 * width
        self.drop = nn.Dropout(dropout)
        self.head = nn.ModuleDict({
            "attn": nn.Sequential(nn.Linear(d, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1)),
            "out": nn.Linear(d, 1),
        })
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # attention starts uniform (a plain mean over the tiles), the output at the training mean
        nn.init.zeros_(self.head["attn"][2].weight)
        nn.init.zeros_(self.head["attn"][2].bias)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head["out"].weight, std=1e-3)
        nn.init.constant_(self.head["out"].bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n = x.shape[:2]
        real = x.flatten(2).amin(2) >= 0                     # (B, N): False for padding tiles
        tiles = x.flatten(0, 1)[real.flatten()]              # only the real tiles go through
        tiles = (tiles.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std
        f = self.tail(self.trunk(tiles))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1).float()
        feats = f.new_zeros(b * n, f.shape[1])
        feats[real.flatten()] = f
        feats = feats.view(b, n, -1)
        a = self.head["attn"](feats).squeeze(-1).float().masked_fill(~real, float("-inf"))
        pooled = (torch.softmax(a, dim=1).unsqueeze(-1) * feats).sum(1)
        return self.head["out"](self.drop(pooled)).squeeze(1)


class MusiqIQA(nn.Module):
    """MUSIQ (Ke et al., 2021), a multi-scale image-quality transformer, with lab 4's head.

    The page is cut into 32 px patches at three scales at once: resized to 224
    and 384 px on the long side, and at the input's own resolution (all of its
    patches). A 14-layer transformer reads all of them together; its summary
    (CLS) token goes to one logit, as in the other networks. The weights come
    from pyiqa, pretrained on KonIQ-10k (perceived quality of photographs:
    blur, noise, exposure), not on ImageNet classes.

    pyiqa's own forward patches the image only in eval mode and expects
    patches in training mode, so the patching is done here, the same way in
    both modes, and its 0-100 quality head is replaced by ours.
    """

    def __init__(self, weights: str = "koniq10k", pretrained: bool = True, dropout: float = 0.0,
                 prior: float = 0.5):
        super().__init__()
        from pyiqa.archs.musiq_arch import MUSIQ   # only this model needs pyiqa
        # KonIQ / SPAQ / PaQ-2-PiQ checkpoints end in one output, AVA in ten: num_class follows
        self.net = MUSIQ(pretrained=weights if pretrained else False,
                         num_class=10 if weights == "ava" else 1,
                         longer_side_lengths=[224, 384], max_seq_len_from_original_res=-1)
        self.net.head = nn.Identity()               # its quality head out, ours in
        width = self.net.embedding.out_features
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(width, 1)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from pyiqa.data.multiscale_trans_util import get_multiscale_patches
        net = self.net
        # (N, 1, H, W) grey in [0, 1] -> RGB in [-1, 1], as MUSIQ was trained
        x = (x.expand(-1, 3, -1, -1) - 0.5) * 2
        x = get_multiscale_patches(x.float(), **net.data_preprocess_opts)    # (N, tokens, 32*32*3 + 3)
        b, seq_len, _ = x.shape
        spatial, scale, mask = x[:, :, -3], x[:, :, -2], x[:, :, -1].bool()
        x = x[:, :, :-3].reshape(-1, 3, net.patch_size, net.patch_size)
        x = net.block1(net.root_pool(net.gn_root(net.conv_root(x))))
        x = x.permute(0, 2, 3, 1).reshape(b, seq_len, -1)                    # TensorFlow's channel order
        x = net.transformer_encoder(net.embedding(x), spatial, scale, mask)
        return self.head(self.drop(x[:, 0])).squeeze(1)


def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage, and that stage's width."""
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)

    if arch.startswith("resnet"):
        # TODO 1: input block + first three residual stages
        trunk = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
        )

        # TODO 2: final residual stage and its output width
        return trunk, net.layer4, net.fc.in_features

    if arch.startswith("convnext"):
        # features = [stem, stage1, down, stage2, down, stage3, down, stage4]:
        # trunk = everything up to stage 3, tail = last downsampling + stage 4.
        # ConvNeXt's own classifier is replaced by the mean + max head.
        return net.features[:6], net.features[6:], net.classifier[-1].in_features

    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()

        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)

        # TODO 3: mean + max pooling gives 2 * width features
        self.head = nn.Linear(2 * width, 1)

        # TODO 4: ImageNet normalization statistics
        self.register_buffer(
            "rgb_mean",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        )

        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

        # TASK 2a: the parts that do not learn
        # TODO 7: select which parts to freeze
        self.frozen = {
            "none": [],
            "trunk": [self.trunk],
            "backbone": [self.trunk, self.tail],
        }[freeze]

        # TODO 8: disable gradients for frozen parts
        for part in self.frozen:
              part.requires_grad_(False)
    
    def train(self, mode: bool = True) -> "PretrainedCNN":
      super().train(mode)

      # TODO 9: keep frozen parts in evaluation mode
      for part in self.frozen:
          part.eval()

      return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them

        # TODO 5: expand grayscale to RGB and apply ImageNet normalization
        x = (x.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std

        f = self.tail(self.trunk(x))

        # TODO 6: global mean and max pooling
        f = torch.cat([
            f.mean((2, 3)),
            f.amax((2, 3))
        ], dim=1)

        return self.head(self.drop(f)).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway)."""
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    if name == "tilemil":
        return TileMIL(m["backbone"], pretrained=pretrained and m.get("pretrained", True),
                       dropout=m.get("dropout", 0.0), prior=prior)
    if name == "musiq":
        return MusiqIQA(m.get("weights", "koniq10k"), pretrained=pretrained and m.get("pretrained", True),
                        dropout=m.get("dropout", 0.0), prior=prior)
    return PretrainedCNN(name, pretrained=pretrained and m.get("pretrained", True),
                         freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior)

def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
