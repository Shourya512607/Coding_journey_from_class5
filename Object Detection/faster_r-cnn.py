import torch
import torch.nn as nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection._utils import BoxCoder

def apply_regression_pred_to_anchors_or_proposals(box_coder, bbox_transform_pred, anchors_or_proposals):
    pred_boxes = box_coder.decode(
        bbox_transform_pred,
        [anchors_or_proposals]
    )
    return pred_boxes


class RPN(nn.Module):
    def __init__(self, in_channels=512):
        super(RPN, self).__init__()

        self.scales = [128, 256, 512]
        self.aspect_ratios = [0.5, 1, 2]
        self.num_anchors = len(self.scales) * len(self.aspect_ratios)

        self.anchor_generator = AnchorGenerator(
            sizes = (self.scales,),
            aspect_ratios = (self.aspect_ratios,)
        )

        self.box_coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
        
        # in_channels in the out_channels field and a weird 3x3 conv is there to refine the features for the 1x1 convs and to give neighbouring relations to 1x1 conv for them to predict easily.
        self.rpn_conv = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        # self.num_anchors because the RPN needs to make objectness preds at all anchors(9 anchors) in each cell.
        self.cls_conv = nn.Conv2d(in_channels, self.num_anchors, 1, 1)
        # Same thing but *4 to adjust the four corners of bounding boxes like(x1, y1, x2, y2).
        self.bbox_conv = nn.Conv2d(in_channels, self.num_anchors*4, 1, 1)

    def generate_anchors(self, image, feat):
        image_sizes = [(image.shape[-2], image.shape[-1])]
        image_list = ImageList(image, image_sizes)
        anchors = self.anchor_generator(image_list, [feat])[0]
        

    def forward(self, image, feat, target):
        rpn_feat = nn.ReLU()(self.rpn_conv(feat))
        cls_logits = self.cls_conv(rpn_feat)
        bbox_offset_preds = self.bbox_conv(rpn_feat)
        anchors = self.generate_anchors(image, feat)

        # cls_logits -> B, Anchors, H, W ... H and W = height and width of the feature map
        cls_logits = cls_logits.permute(0, 2, 3, 1)
        cls_logits = torch.flatten(cls_logits, 0, 3).unsqueeze(1)

        # bbox_offset_preds -> B, Anchors, H, W, 4
        bbox_offset_preds = bbox_offset_preds.permute(0, 2, 3, 1)
        bbox_offset_preds = bbox_offset_preds.unflatten(-1, (self.num_anchors, 4))
        bbox_offset_preds = torch.flatten(bbox_offset_preds, 0, 3)

        proposals = apply_regression_pred_to_anchors_or_proposals(
            self.box_coder,
            bbox_offset_preds.detach(),
            anchors
        ).squeeze(1)