import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
import numpy as np
import cv2
from PIL import Image


class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None,
                 submodule=None, outermost=False, innermost=False,
                 norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4,
                             stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc,
                                        kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, num_downs, ngf=64,
                 norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        unet_block = UnetSkipConnectionBlock(
            ngf * 8, ngf * 8, input_nc=None, submodule=None,
            norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(
                ngf * 8, ngf * 8, input_nc=None, submodule=unet_block,
                norm_layer=norm_layer, use_dropout=use_dropout)
        unet_block = UnetSkipConnectionBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block,
            norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block,
            norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block,
            norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(
            output_nc, ngf, input_nc=input_nc, submodule=unet_block,
            outermost=True, norm_layer=norm_layer)

    def forward(self, input):
        return self.model(input)


class AIProcessor:
    def __init__(self, model_variant="default", weights_dir=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_variant = model_variant
        if weights_dir is None:
            weights_dir = os.path.join(os.path.dirname(__file__), "..", "weights")
        self.weights_dir = os.path.normpath(weights_dir)
        self.model = None
        self._load_model()

    def _resolve_weight_path(self, name):
        candidates = [
            os.path.join(self.weights_dir, name),
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        alt = os.path.join(os.path.dirname(__file__), "..", name)
        if os.path.isfile(alt):
            return os.path.normpath(alt)
        return candidates[0]

    def _load_model(self):
        norm_layer = functools.partial(
            nn.InstanceNorm2d, affine=False, track_running_stats=False)
        net = UnetGenerator(3, 1, 8, 64, norm_layer=norm_layer, use_dropout=False)

        if self.model_variant == "default":
            weight_path = self._resolve_weight_path("netG.pth")
            if not os.path.isfile(weight_path):
                raise FileNotFoundError(
                    f"Weight file not found: {weight_path}. "
                    "Download from: https://drive.google.com/drive/folders/1Srf-WYUixK0wiUddc9y3pNKHHno5PN6R"
                )
            ckpt = torch.load(weight_path, map_location=self.device)
            for key in list(ckpt.keys()):
                if "module." in key:
                    ckpt[key.replace("module.", "")] = ckpt[key]
                    del ckpt[key]
            net.load_state_dict(ckpt)

        elif self.model_variant == "improved":
            weight_path = self._resolve_weight_path("improved.bin")
            if not os.path.isfile(weight_path):
                raise FileNotFoundError(
                    f"Weight file not found: {weight_path}. "
                    "Download from: https://drive.google.com/file/d/1cf90_fPW-elGOKu5mTXT5N1dum-XY_46"
                )
            ckpt = torch.load(weight_path, map_location=self.device)
            base = net.model.model[1]
            for _ in range(6):
                inc, outc = base.model[5].in_channels, base.model[5].out_channels
                base.model[5] = Upsample(inc, outc)
                base = base.model[3]
            net.load_state_dict(ckpt)

        else:
            raise ValueError(f"Unknown model variant: {self.model_variant}")

        net.to(self.device)
        net.eval()
        self.model = net

    @torch.no_grad()
    def process(self, image_np, load_size=512, invert=False):
        if self.model is None:
            raise RuntimeError("Model not loaded")

        h, w = image_np.shape[:2]
        load_size = max(load_size, 512)
        if w < 128 or h < 128:
            load_size = max(load_size, 1024)

        if image_np.shape[2] == 3:
            lab = cv2.cvtColor(image_np, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe_obj = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            l = clahe_obj.apply(l)
            lab = cv2.merge([l, a, b])
            img_pre = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            img_pre = image_np

        img_rgb = cv2.cvtColor(img_pre, cv2.COLOR_BGR2RGB) if img_pre.shape[2] == 3 else img_pre
        pil_img = Image.fromarray(img_rgb)

        aus_resize = pil_img.size
        if load_size > 0:
            pil_img = pil_img.resize((load_size, load_size), Image.BICUBIC)

        from torchvision import transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        tensor = transform(pil_img).unsqueeze(0).to(self.device)

        try:
            output = self.model(tensor)
        except ValueError as e:
            if "spatial element" in str(e):
                raise ValueError(
                    f"AI model requires at least 512x512 input, got {load_size}x{load_size}. "
                    "Increase 'AI Input Size' slider."
                ) from e
            raise
        output_np = output[0].cpu().float().numpy()
        if output_np.shape[0] == 1:
            output_np = np.tile(output_np, (3, 1, 1))
        output_np = (np.transpose(output_np, (1, 2, 0)) + 1) / 2.0 * 255.0
        output_np = output_np.astype(np.uint8)
        output_gray = cv2.cvtColor(output_np, cv2.COLOR_RGB2GRAY)

        if aus_resize:
            output_gray = cv2.resize(output_gray, aus_resize, interpolation=cv2.INTER_LINEAR)

        if invert:
            output_gray = 255 - output_gray

        return output_gray

    def is_available(self):
        return self.model is not None


class Smooth(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        kernel = torch.tensor([[kernel]], dtype=torch.float)
        kernel /= kernel.sum()
        self.register_buffer("kernel", kernel)
        self.pad = nn.ReplicationPad2d(1)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(-1, 1, h, w)
        x = self.pad(x)
        x = F.conv2d(x, self.kernel)
        return x.view(b, c, h, w)


class Upsample(nn.Module):
    def __init__(self, inc, outc, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        self.up = nn.Upsample(scale_factor=scale_factor, mode="bilinear")
        self.smooth = Smooth()
        self.conv = nn.Conv2d(inc, outc, kernel_size=3, stride=1, padding=1)
        self.mlp = nn.Sequential(
            nn.Conv2d(outc, 4 * outc, kernel_size=1, stride=1, padding=0),
            nn.GELU(),
            nn.Conv2d(4 * outc, outc, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        x = self.smooth(self.up(x))
        x = self.conv(x)
        x = self.mlp(x) + x
        return x
