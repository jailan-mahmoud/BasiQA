"""HyperIQA model for several views per image: global views plus full-resolution patches (Strategy 6.1).

The data (PatchScoreDataset) gives each image as a stack of V views of the same size, with a mask
marking which are global views. One network scores every view (the same weights for both kinds,
so the pretrained and baseline weights load unchanged), and the image score is

    score = w * mean(global view scores) + (1 - w) * mean(patch scores)

with w = patch_fusion.global_weight. The fusion is linear, so training with one global view and a
few patches and testing with 10 global views and more patches estimate the same quantity.

The loss is on the fused score. patch_fusion.view_loss_weight > 0 adds the same loss on every view
separately (each view against the image score), which keeps each view's own score meaningful.

Config:
    patch_fusion:
      global_weight: 0.5
      view_loss_weight: 0
"""
from collections import OrderedDict

import torch

from utils.registry import MODEL_REGISTRY
from .hyperiqa_model import HyperIQAModel, TargetNet


@MODEL_REGISTRY.register()
class HyperIQAPatchModel(HyperIQAModel):

    def __init__(self, opt):
        fusion = opt.get('patch_fusion', {}) or {}
        self.global_weight = float(fusion.get('global_weight', 0.5))
        self.view_loss_weight = float(fusion.get('view_loss_weight', 0.0))
        super().__init__(opt)

    def feed_data(self, data):
        self.image = data['image'].to(self.device)          # (B, V, 3, S, S)
        self.is_global = data['is_global'].to(self.device)  # (B, V)
        self.score = data['score'].to(self.device)
        self.weight = data['weight'].to(self.device).float() if 'weight' in data else None

    @staticmethod
    def view_scores(net, image):
        """Score every view: (B, V, 3, S, S) -> (B, V)."""
        b, v = image.shape[:2]
        out = net(image.flatten(0, 1))
        return TargetNet(out).to(image.device)(out['target_in_vec']).reshape(b, v)

    def fuse(self, scores, is_global):
        g = is_global.float()
        p = 1 - g
        g_mean = (scores * g).sum(1) / g.sum(1).clamp(min=1)
        p_mean = (scores * p).sum(1) / p.sum(1).clamp(min=1)
        has_patch = p.sum(1) > 0
        w = torch.where(has_patch, torch.full_like(g_mean, self.global_weight), torch.ones_like(g_mean))
        return w * g_mean + (1 - w) * p_mean

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        views = self.view_scores(self.net_g, self.image)
        self.output = self.fuse(views, self.is_global)

        loss_dict = OrderedDict()
        if self.weight is None:
            l_pix = self.cri_pix(self.output.float(), self.score.float())
        else:  # weighted mean over the batch (Strategy 6.3)
            l_pix = self.cri_pix(self.output.float().view(-1, 1), self.score.float().view(-1, 1),
                                 self.weight.view(-1, 1))
        loss_dict['l_pix'] = l_pix
        l_total = l_pix
        if self.view_loss_weight > 0:
            target = self.score.float().unsqueeze(1).expand_as(views)
            l_view = self.cri_pix(views.float(), target)
            loss_dict['l_view'] = l_view
            l_total = l_total + self.view_loss_weight * l_view

        l_total.backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        was_training = net.training
        net.eval()
        with torch.no_grad():
            self.view_output = self.view_scores(net, self.image)
            self.output = self.fuse(self.view_output, self.is_global)
        if was_training:
            net.train()
