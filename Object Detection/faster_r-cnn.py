import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection._utils import BoxCoder, BalancedPositiveNegativeSampler
from torchvision.ops import nms, clip_boxes_to_image, box_iou, roi_align

# This is the function that converts Anchor_Box to Proposal_Box inside RPN and converts Proposal_Box into Detection_bbox inside RoI head.
def apply_regression_pred_to_anchors_or_proposals(box_coder, bbox_transform_pred, anchors_or_proposals):
    shape = bbox_transform_pred.shape
    pred_boxes = box_coder.decode(
        bbox_transform_pred.reshape(-1, shape[-1]),
        [anchors_or_proposals.reshape(-1, 4)]
    )
    return pred_boxes.reshape(shape)

def boxes_to_transformation_targets(box_coder, anchors_or_proposals, gt_boxes):
    targets = box_coder.encode(
        [gt_boxes],
        [anchors_or_proposals]
    )
    return targets[0]


class RPN(nn.Module):
    def __init__(self, in_channels=512):
        super(RPN, self).__init__()

        self.scales = [128, 256, 512]
        self.aspect_ratios = [0.5, 1, 2]
        self.num_anchors = len(self.scales) * len(self.aspect_ratios)
        self.pre_nms_top_n = 2000
        self.post_nms_top_n = 1000
        self.nms_thresh = 0.7

        self.anchor_generator = AnchorGenerator(
            sizes = (self.scales,),
            aspect_ratios = (self.aspect_ratios,)
        )

        self.sampler = BalancedPositiveNegativeSampler(
            batch_size_per_image=256,
            positive_fraction=0.5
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
        return anchors

    def assign_targets_to_anchors(self, anchors, gt_boxes):
        iou = box_iou(anchors, gt_boxes)
        matched_iou, matched_idxs = iou.max(dim=1)
        labels = torch.where(matched_iou>=0.7, 1, torch.where(matched_iou < 0.3, 0, -1))
        labels[iou.argmax(dim=0)] = 1
        matched_gt_boxes = gt_boxes[matched_idxs]
        return labels, matched_gt_boxes

    def rpn_loss(self, cls_scores, bbox_offset_preds, labels, regression_targets, positive_masks, negative_masks):
        sampled_mask = positive_masks | negative_masks

        objectness_loss = F.binary_cross_entropy_with_logits(cls_scores[sampled_mask], labels[sampled_mask].float())
        box_loss = F.smooth_l1_loss(
            bbox_offset_preds[sampled_mask],
            regression_targets[positive_masks],
            beta = 1/9,
            reduction="sum"
        )
        box_loss = box_loss/sampled_mask.sum()
        return objectness_loss + box_loss

    def forward(self, image, feat, target):
        rpn_feat = nn.ReLU()(self.rpn_conv(feat))
        cls_logits = self.cls_conv(rpn_feat)
        bbox_offset_preds = self.bbox_conv(rpn_feat)
        anchors = self.generate_anchors(image, feat)

        # cls_logits -> B, Anchors, H, W ... H and W = height and width of the feature map
        cls_logits = cls_logits.permute(0, 2, 3, 1)
        cls_logits = torch.flatten(cls_logits, 0, 3)

        # bbox_offset_preds -> B, Anchors, H, W, 4
        bbox_offset_preds = bbox_offset_preds.permute(0, 2, 3, 1)
        bbox_offset_preds = bbox_offset_preds.unflatten(-1, (self.num_anchors, 4))
        bbox_offset_preds = torch.flatten(bbox_offset_preds, 0, 3)

        labels, matched_gt_boxes = self.assign_targets_to_anchors(anchors, target["bboxes"][0])
        positive_masks, negative_masks = self.sampler([labels])
        positive_masks = positive_masks[0].bool()
        negative_masks = negative_masks[0].bool()

        # Converts Anchor boxes into proposals for the RoI.
        proposals = apply_regression_pred_to_anchors_or_proposals(
            self.box_coder,
            bbox_offset_preds.detach(),
            anchors
        ).squeeze(1)

        regression_targets = boxes_to_transformation_targets(self.box_coder, anchors, matched_gt_boxes)

        scores = cls_logits.sigmoid().flatten() # objectness

        # Clipping boxes so that they can fit inside the image an average of 500x375 according to the VOC 2007 dataset.
        proposals = clip_boxes_to_image(proposals, image.shape[-2:])

        # Pre-NMS selection for the best 2000 proposals to be used for detection
        num_top = min(self.pre_nms_top_n, scores.numel())
        scores, top_indices = scores.topk(num_top) # Format : index: 0 and scores: 0.9
        proposals = proposals[top_indices] 

        # Post NMS processsing step selecting only 1000 best proposals. Includes during-NMS processing as well.
        keep = nms(proposals, scores, self.nms_thresh)    
        keep = keep[:self.post_nms_top_n]
        proposals = proposals[keep]
        scores = scores[keep]

        # Calculation of loss for the RPN.
        losses = self.rpn_loss(cls_logits, bbox_offset_preds, labels, regression_targets, positive_masks, negative_masks)

        return proposals, losses

class ROIHead(nn.Module):
    def __init__(self, num_classes=21, in_channels=512):
        super(ROIHead, self).__init__()
        self.num_classes = num_classes
        self.pool_size = 7
        self.fc_inner_dim = 1024
        self.fc6 = nn.Linear(in_channels * self.pool_size * self.pool_size, self.fc_inner_dim)
        self.fc7 = nn.Linear(self.fc_inner_dim, self.fc_inner_dim)
        self.fc_cls = nn.Linear(self.fc_inner_dim, num_classes)
        self.fc_bbox = nn.Linear(self.fc_inner_dim, num_classes*4)
        self.box_coder = BoxCoder(weights=(10., 10., 5., 5.))
        self.roi_sampler = BalancedPositiveNegativeSampler(128, 0.25)

    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        iou = box_iou(proposals, gt_boxes)
        max_iou, matched_idx = iou.max(dim=1)
        labels = gt_labels[matched_idx].clone()
        labels[max_iou < 0.5] = 0
        matched_boxes = gt_boxes[matched_idx]
        return labels, matched_boxes

    def sample_rois(self, labels):
        positive, negative = self.roi_sampler([labels])
        pos_idx = torch.where(negative[0])[0]
        neg_idx = torch.where(negative[0])[0]
        return torch.cat([pos_idx, neg_idx])

    def roi_loss(self, cls_logits, bbox_preds, labels, bbox_targets):
        cls_loss = F.cross_entropy(cls_logits, labels)
        bbox_preds = bbox_preds.reshape(-1, self.num_classes, 4)
        positive = labels > 0

        if positive.any():
            reg_loss = F.smooth_l1_loss(bbox_preds[positive, labels[positive]], bbox_targets[positive])
        else:
            reg_loss = bbox_preds.sum() * 0 
        return cls_loss + reg_loss
    
    def forward(self, feat, proposals, gt_boxes=None, gt_labels=None):
        if self.training:
            proposals = torch.cat([proposals, gt_boxes], dim=0)
            labels, matched_boxes = self.assign_targets_to_proposals(proposals, gt_boxes, gt_labels)
            sampled_idx = self.sample_rois(labels)
            proposals = proposals[sampled_idx]
            labels = labels[sampled_idx]
            matched_boxes = matched_boxes[sampled_idx]
            bbox_targets = boxes_to_transformation_targets(self.box_coder, proposals, matched_boxes)

        roi_feats = roi_align(feat, [proposals], output_size=(7, 7), spatial_scale=1/16, sampling_ratio=2, aligned=True)
        x = roi_feats.flatten(start_dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        cls_logits = self.fc_cls(x)
        bbox_preds = self.fc_bbox(x)

        if self.training:
            loss = self.roi_loss(cls_logits, bbox_preds, labels, bbox_targets)
            return cls_logits, bbox_preds, loss

        bbox_preds = bbox_preds.reshape(-1, self.num_classes, 4)
        boxes = apply_regression_pred_to_anchors_or_proposals(self.box_coder, bbox_preds, proposals[:, None, :])
        return cls_logits, boxes