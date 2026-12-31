# coding: utf-8

"""
The module that predicting a dense motion from sparse motion representation given by kp_source and kp_driving
"""

from torch import nn
import torch.nn.functional as F
import torch
from .util import Hourglass, make_coordinate_grid, kp2gaussian


class DenseMotionNetwork(nn.Module):
    def __init__(self, block_expansion, num_blocks, max_features, num_kp, feature_channel, reshape_depth, compress, estimate_occlusion_map=True):
        super(DenseMotionNetwork, self).__init__()
        self.hourglass = Hourglass(block_expansion=block_expansion, in_features=(num_kp+1)*(compress+1), max_features=max_features, num_blocks=num_blocks)  # ~60+G

        self.mask = nn.Conv3d(self.hourglass.out_filters, num_kp + 1, kernel_size=7, padding=3)  # 65G! NOTE: computation cost is large
        self.compress = nn.Conv3d(feature_channel, compress, kernel_size=1)  # 0.8G
        self.norm = nn.BatchNorm3d(compress, affine=True)
        self.num_kp = num_kp
        self.flag_estimate_occlusion_map = estimate_occlusion_map

        if self.flag_estimate_occlusion_map:
            self.occlusion = nn.Conv2d(self.hourglass.out_filters*reshape_depth, 1, kernel_size=7, padding=3)
        else:
            self.occlusion = None
        # Set by prepare_warping_for_export() when exporting a static batch=1 ONNX graph
        # so all intermediate tensors stay strictly <=5D for TensorRT / TensorRT-RTX.
        self._export_static_batch_one = False

    def _get_identity_grid(self, d, h, w, ref):
        static_grid = getattr(self, "_static_identity_grid", None)
        if (
            static_grid is not None
            and static_grid.shape == (1, d, h, w, 3)
        ):
            return static_grid.to(device=ref.device, dtype=ref.dtype)
        return make_coordinate_grid((d, h, w), ref=ref).view(1, d, h, w, 3)

    def create_sparse_motions(self, feature, kp_driving, kp_source, identity_grid=None):
        bs, _, d, h, w = feature.shape  # (bs, 4, 16, 64, 64)
        if identity_grid is None:
            identity_grid = self._get_identity_grid(d, h, w, kp_source)
        if self._export_static_batch_one:
            # Strictly 5D: (1, d, h, w, 3) +/- (num_kp, 1, 1, 1, 3) -> (num_kp+1, d, h, w, 3)
            coordinate_grid = identity_grid - kp_driving.view(self.num_kp, 1, 1, 1, 3)
            driving_to_source = coordinate_grid + kp_source.view(self.num_kp, 1, 1, 1, 3)
            return torch.cat([identity_grid, driving_to_source], dim=0)

        identity_grid_6d = identity_grid.view(1, 1, d, h, w, 3)
        coordinate_grid = identity_grid_6d - kp_driving.view(bs, self.num_kp, 1, 1, 1, 3)

        # NOTE: there lacks an one-order flow
        driving_to_source = coordinate_grid + kp_source.view(bs, self.num_kp, 1, 1, 1, 3)    # (bs, num_kp, d, h, w, 3)

        # adding background feature
        bg_grid = identity_grid_6d.repeat(bs, 1, 1, 1, 1, 1)
        sparse_motions = torch.cat([bg_grid, driving_to_source], dim=1)  # (bs, 1+num_kp, d, h, w, 3)
        return sparse_motions

    def create_deformed_feature(self, feature, sparse_motions):
        bs, c, d, h, w = feature.shape
        if self._export_static_batch_one:
            # Stay strictly 5D when batch=1 (avoids rank-6/7 tensors in ONNX/TRT).
            feature_repeat = feature.repeat(self.num_kp + 1, 1, 1, 1, 1)
            sparse_motions_5d = sparse_motions.view((self.num_kp + 1, d, h, w, 3))
            return F.grid_sample(feature_repeat, sparse_motions_5d, align_corners=False)

        feature_repeat = (
            feature.unsqueeze(1)
            .expand(-1, self.num_kp + 1, -1, -1, -1, -1)
            .reshape(bs * (self.num_kp + 1), c, d, h, w)
        )
        sparse_motions_5d = sparse_motions.view((bs * (self.num_kp + 1), d, h, w, 3))
        sparse_deformed = F.grid_sample(feature_repeat, sparse_motions_5d, align_corners=False)
        return sparse_deformed.view((bs, self.num_kp + 1, c, d, h, w))

    def create_heatmap_representations(self, spatial_size, kp_driving, kp_source, identity_grid=None):
        if self._export_static_batch_one:
            # Operate on (num_kp, 3) so kp2gaussian stays strictly <=5D: (num_kp, d, h, w, 3) -> (num_kp, d, h, w).
            kp_d_2d = kp_driving.view(self.num_kp, 3)
            kp_s_2d = kp_source.view(self.num_kp, 3)
            gaussian_driving = kp2gaussian(
                kp_d_2d, spatial_size=spatial_size, kp_variance=0.01, coordinate_grid=identity_grid
            )
            gaussian_source = kp2gaussian(
                kp_s_2d, spatial_size=spatial_size, kp_variance=0.01, coordinate_grid=identity_grid
            )
            heatmap = gaussian_driving - gaussian_source  # (num_kp, d, h, w)
            zeros = torch.zeros(
                (1, spatial_size[0], spatial_size[1], spatial_size[2]),
                dtype=heatmap.dtype,
                device=heatmap.device,
            )
            return torch.cat([zeros, heatmap], dim=0).unsqueeze(1)  # (1+num_kp, 1, d, h, w)

        gaussian_driving = kp2gaussian(
            kp_driving, spatial_size=spatial_size, kp_variance=0.01, coordinate_grid=identity_grid
        )  # (bs, num_kp, d, h, w)
        gaussian_source = kp2gaussian(
            kp_source, spatial_size=spatial_size, kp_variance=0.01, coordinate_grid=identity_grid
        )  # (bs, num_kp, d, h, w)
        heatmap = gaussian_driving - gaussian_source  # (bs, num_kp, d, h, w)

        # adding background feature
        zeros = torch.zeros(
            (heatmap.shape[0], 1, spatial_size[0], spatial_size[1], spatial_size[2]),
            dtype=heatmap.dtype,
            device=heatmap.device,
        )
        heatmap = torch.cat([zeros, heatmap], dim=1)  # (bs, 1+num_kp, d, h, w)
        return heatmap.unsqueeze(2)         # (bs, 1+num_kp, 1, d, h, w)

    def forward(self, feature, kp_driving, kp_source):
        bs, _, d, h, w = feature.shape  # (bs, 32, 16, 64, 64)

        feature = self.compress(feature)  # (bs, 4, 16, 64, 64)
        feature = self.norm(feature)  # (bs, 4, 16, 64, 64)
        feature = F.relu(feature)  # (bs, 4, 16, 64, 64)

        out_dict = dict()
        identity_grid = self._get_identity_grid(d, h, w, kp_source)

        # 1. deform 3d feature
        sparse_motion = self.create_sparse_motions(
            feature, kp_driving, kp_source, identity_grid=identity_grid
        )
        deformed_feature = self.create_deformed_feature(feature, sparse_motion)

        # 2. gaussian heatmap representation
        heatmap = self.create_heatmap_representations(
            (d, h, w), kp_driving, kp_source, identity_grid=identity_grid
        )

        if self._export_static_batch_one:
            # Stay strictly <=5D throughout the motion aggregation for TensorRT / TRT-RTX.
            input = torch.cat([heatmap, deformed_feature], dim=1).view(1, -1, d, h, w)
        else:
            input = torch.cat([heatmap, deformed_feature], dim=2).view(bs, -1, d, h, w)

        prediction = self.hourglass(input)

        mask = self.mask(prediction)
        mask = F.softmax(mask, dim=1)  # (bs, 1+num_kp, d=16, h=64, w=64)
        out_dict['mask'] = mask

        if self._export_static_batch_one:
            sparse_motion_5d = sparse_motion.view(self.num_kp + 1, d, h, w, 3)
            mask_5d = mask.view(self.num_kp + 1, d, h, w, 1)
            deformation = (sparse_motion_5d * mask_5d).sum(dim=0, keepdim=True)  # (1, d, h, w, 3)
        else:
            mask_6d = mask.unsqueeze(2)                                   # (bs, num_kp+1, 1, d, h, w)
            sparse_motion_6d = sparse_motion.permute(0, 1, 5, 2, 3, 4)    # (bs, num_kp+1, 3, d, h, w)
            deformation = (sparse_motion_6d * mask_6d).sum(dim=1)         # (bs, 3, d, h, w)
            deformation = deformation.permute(0, 2, 3, 4, 1)              # (bs, d, h, w, 3)

        out_dict['deformation'] = deformation

        if self.flag_estimate_occlusion_map:
            bs, _, d, h, w = prediction.shape
            prediction_reshape = prediction.view(bs, -1, h, w)
            occlusion_map = torch.sigmoid(self.occlusion(prediction_reshape))  # Bx1x64x64
            out_dict['occlusion_map'] = occlusion_map

        return out_dict
