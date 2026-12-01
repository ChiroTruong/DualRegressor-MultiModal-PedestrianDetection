cp datasets.py datasets.py.bak

cat << 'EOF' > datasets.py
import sys, os, json

import numpy as np
from PIL import Image

import torch
import torch.utils.data as data

if sys.version_info[0] == 2:
    import xml.etree.cElementTree as ET
else:
    import xml.etree.ElementTree as ET

from utils.utils import *


class KAISTPed(data.Dataset):
    """KAIST / DVTOD Detection Dataset Object"""
    def __init__(self, args, condition='train', image_size=(640, 512), iou_match_thresh=0.5):
        self.args = args
        assert condition in args.dataset.OBJ_LOAD_CONDITIONS
        
        self.mode = condition
        self.image_set = args[condition].img_set
        self.img_transform = args[condition].img_transform
        self.co_transform = args[condition].co_transform        
        self.cond = args.dataset.OBJ_LOAD_CONDITIONS[condition]
        self.annotation = args[condition].annotation
        self._parser = LoadBox()
        self.iou_match_thresh = iou_match_thresh

        cfg_size = getattr(args.dataset, 'image_size', image_size)
        self.target_w, self.target_h = int(cfg_size[0]), int(cfg_size[1])

        self._annopath = os.path.join('%s', 'annotations_paired', '%s', '%s', '%s.txt')
        self._imgpath = os.path.join('%s', 'images', '%s', '%s', '%s.jpg')
        
        self.ids = list()
        for line in open(os.path.join('./imageSets', self.image_set)):
            if not line.strip():
                continue
            self.ids.append((self.args.path.DB_ROOT, line.strip().split('/')))

    def __str__(self):
        return self.__class__.__name__ + '_' + self.image_set

    def __getitem__(self, index): 
        vis, lwir, boxes_vis, boxes_lwir, labels = self.pull_item(index)
        return vis, lwir, boxes_vis, boxes_lwir, labels, torch.ones(1, dtype=torch.int) * index

    @staticmethod
    def _parse_bbox(raw_coords, img_w, img_h):
        bndbox = [float(v) for v in raw_coords]
        bndbox[2] = min(bndbox[2] + bndbox[0], float(img_w))
        bndbox[3] = min(bndbox[3] + bndbox[1], float(img_h))
        bndbox = [cur_pt / img_w if i % 2 == 0 else cur_pt / img_h for i, cur_pt in enumerate(bndbox)]
        return [min(max(v, 0.0), 1.0) for v in bndbox]

    @staticmethod
    def _compute_iou(box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _align_modal_boxes(self, vis_raw, lwir_raw, vis_w, vis_h, lwir_w, lwir_h):
        boxes_vis = [[0.0, 0.0, 0.0, 0.0, -1.0]]
        boxes_lwir = [[0.0, 0.0, 0.0, 0.0, -1.0]]

        vis_candidates = []
        lwir_candidates = []

        for row in vis_raw:
            if len(row) < 5:
                continue
            name = row[0]
            coords = self._parse_bbox(row[1:5], vis_w, vis_h)
            if name == 'unpaired':
                boxes_vis.append(coords + [1.0])
                boxes_lwir.append([0.0, 0.0, 0.0, 0.0, 1.0])
            else:
                vis_candidates.append(coords)

        for row in lwir_raw:
            if len(row) < 5:
                continue
            name = row[0]
            coords = self._parse_bbox(row[1:5], lwir_w, lwir_h)
            if name == 'unpaired':
                boxes_vis.append([0.0, 0.0, 0.0, 0.0, 2.0])
                boxes_lwir.append(coords + [2.0])
            else:
                lwir_candidates.append(coords)

        # Ghép cặp các object xuất hiện ở cả 2 phổ theo IoU giảm dần
        pairs = []
        for i, vb in enumerate(vis_candidates):
            for j, lb in enumerate(lwir_candidates):
                iou = self._compute_iou(vb, lb)
                if iou >= self.iou_match_thresh:
                    pairs.append((iou, i, j))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_v = set()
        matched_l = set()
        for _, i, j in pairs:
            if i in matched_v or j in matched_l:
                continue
            matched_v.add(i)
            matched_l.add(j)
            boxes_vis.append(vis_candidates[i] + [3.0])
            boxes_lwir.append(lwir_candidates[j] + [3.0])

        # Các box không có cặp ở phổ kia -> gán nhãn đơn phổ (1 cho vis, 2 cho lwir)
        for i, vb in enumerate(vis_candidates):
            if i not in matched_v:
                boxes_vis.append(vb + [1.0])
                boxes_lwir.append([0.0, 0.0, 0.0, 0.0, 1.0])

        for j, lb in enumerate(lwir_candidates):
            if j not in matched_l:
                boxes_vis.append([0.0, 0.0, 0.0, 0.0, 2.0])
                boxes_lwir.append(lb + [2.0])

        return np.array(boxes_vis, dtype=np.float32), np.array(boxes_lwir, dtype=np.float32)

    def pull_item(self, index):
        frame_id = self.ids[index]
        parts = frame_id[-1]
        split_id, img_id = parts[0], '/'.join(parts[1:])

        vis = Image.open(self._imgpath % (*frame_id[:-1], split_id, 'visible', img_id))
        lwir = Image.open(self._imgpath % (*frame_id[:-1], split_id, 'lwir', img_id)).convert('L')
    
        vis_w, vis_h = vis.size
        lwir_w, lwir_h = lwir.size

        vis_boxes = [line.strip().split(' ') for line in open(self._annopath % (*frame_id[:-1], split_id, 'visible', img_id))][1:]
        lwir_boxes = [line.strip().split(' ') for line in open(self._annopath % (*frame_id[:-1], split_id, 'lwir', img_id))][1:]

        boxes_vis, boxes_lwir = self._align_modal_boxes(vis_boxes, lwir_boxes, vis_w, vis_h, lwir_w, lwir_h)

        # Ép cả 2 phổ về image_size = (640, 512) sau khi box đã chuẩn hóa về [0, 1]
        if vis.size != (self.target_w, self.target_h):
            vis = vis.resize((self.target_w, self.target_h), Image.BILINEAR)
        if lwir.size != (self.target_w, self.target_h):
            lwir = lwir.resize((self.target_w, self.target_h), Image.BILINEAR)

        width, height = self.target_w, self.target_h

        ## Apply transforms
        if self.img_transform is not None:
            vis, lwir, boxes_vis, boxes_lwir, _ = self.img_transform(vis, lwir, boxes_vis, boxes_lwir)

        if self.co_transform is not None:
            ### Follow MLPD semi-unpaired augmentation ###
            pair = 1
            vis, lwir, boxes_vis, boxes_lwir, pair = self.co_transform(vis, lwir, boxes_vis, boxes_lwir, pair)

            if pair != 1:
                if len(boxes_vis.shape) != 1 and len(boxes_lwir.shape) != 1:
                    boxes_vis[1:, 4] = 1
                    boxes_vis_neg = boxes_vis[1:].detach().clone()
                    boxes_vis_neg[:, 4] = 2
                    boxes_vis = torch.cat((boxes_vis, boxes_vis_neg), dim=0)

                    boxes_lwir[1:, 4] = 1
                    boxes_lwir_pos = boxes_lwir[1:].detach().clone()
                    boxes_lwir_pos[:, 4] = 2
                    boxes_lwir = torch.cat((boxes_lwir, boxes_lwir_pos), dim=0)

            boxes_vis = torch.tensor(list(map(list, boxes_vis)))
            boxes_lwir = torch.tensor(list(map(list, boxes_lwir)))

        ## Set ignore flags trên hệ tọa độ chuẩn (640, 512), chỉ check phổ có tồn tại object
        ignore = torch.zeros(boxes_vis.size(0), dtype=torch.bool)
               
        for ii, (box_vis, box_lwir) in enumerate(zip(boxes_vis, boxes_lwir)):
            lbl = int(round(float(box_vis[4])))
            if lbl == -1:
                ignore[ii] = 1
                continue

            if lbl in (1, 3):
                x_vis = box_vis[0] * width
                y_vis = box_vis[1] * height
                w_vis = (box_vis[2] - box_vis[0]) * width
                h_vis = (box_vis[3] - box_vis[1]) * height
                if x_vis < self.cond['xRng'][0] or \
                   y_vis < self.cond['xRng'][0] or \
                   x_vis + w_vis > self.cond['xRng'][1] or \
                   y_vis + h_vis > self.cond['xRng'][1] or \
                   w_vis < self.cond['wRng'][0] or \
                   w_vis > self.cond['wRng'][1] or \
                   h_vis < self.cond['hRng'][0] or \
                   h_vis > self.cond['hRng'][1]:
                    ignore[ii] = 1

            if lbl in (2, 3):
                x_lwir = box_lwir[0] * width
                y_lwir = box_lwir[1] * height
                w_lwir = (box_lwir[2] - box_lwir[0]) * width
                h_lwir = (box_lwir[3] - box_lwir[1]) * height
                if x_lwir < self.cond['xRng'][0] or \
                   y_lwir < self.cond['xRng'][0] or \
                   x_lwir + w_lwir > self.cond['xRng'][1] or \
                   y_lwir + h_lwir > self.cond['xRng'][1] or \
                   w_lwir < self.cond['wRng'][0] or \
                   w_lwir > self.cond['wRng'][1] or \
                   h_lwir < self.cond['hRng'][0] or \
                   h_lwir > self.cond['hRng'][1]:
                    ignore[ii] = 1
        
        boxes_vis[ignore, 4] = -1
        boxes_lwir[ignore, 4] = -1

        labels = boxes_vis[:, 4]
        boxes_t_vis = boxes_vis[:, 0:4]
        boxes_t_lwir = boxes_lwir[:, 0:4]
        
        return vis, lwir, boxes_t_vis, boxes_t_lwir, labels

    def __len__(self):
        return len(self.ids)

    def collate_fn(self, batch):
        vis = list()
        lwir = list()
        boxes_vis = list()
        boxes_lwir = list()
        labels = list()
        index = list()

        for b in batch:
            vis.append(b[0])
            lwir.append(b[1])
            boxes_vis.append(b[2])
            boxes_lwir.append(b[3])
            labels.append(b[4])
            index.append(b[5])

        vis = torch.stack(vis, dim=0)
        lwir = torch.stack(lwir, dim=0)
  
        return vis, lwir, boxes_vis, boxes_lwir, labels, index


class LoadBox(object):
    def __init__(self, bbs_format='xyxy'):
        assert bbs_format in ['xyxy', 'xywh']                
        self.bbs_format = bbs_format
        self.pts = ['x', 'y', 'w', 'h']

    def __call__(self, target, width, height):
        res = [[0, 0, 0, 0, -1]]

        for obj in target.iter('object'):           
            name = obj.find('name').text.lower().strip()            
            bbox = obj.find('bndbox')
            bndbox = [int(bbox.find(pt).text) for pt in self.pts]

            if self.bbs_format in ['xyxy']:
                bndbox[2] = min(bndbox[2] + bndbox[0], width)
                bndbox[3] = min(bndbox[3] + bndbox[1], height)

            bndbox = [cur_pt / width if i % 2 == 0 else cur_pt / height for i, cur_pt in enumerate(bndbox)]
            bndbox.append(1)
            res += [bndbox]
            
        return np.array(res, dtype=np.float32)
EOF
