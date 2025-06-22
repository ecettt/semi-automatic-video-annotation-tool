import json
import numpy as np

def iou(boxA, boxB):
    xA1, yA1, wA, hA = boxA
    xA2, yA2 = xA1 + wA, yA1 + hA
    xB1, yB1, wB, hB = boxB
    xB2, yB2 = xB1 + wB, yB1 + hB

    x_left = max(xA1, xB1)
    y_top = max(yA1, yB1)
    x_right = min(xA2, xB2)
    y_bottom = min(yA2, yB2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    inter_area = (x_right - x_left) * (y_bottom - y_top)
    boxA_area = wA * hA
    boxB_area = wB * hB
    union_area = boxA_area + boxB_area - inter_area

    return inter_area / union_area

def evaluate_predictions(gt_path, pred_path, iou_threshold=0.5):
    with open(gt_path) as f_gt, open(pred_path) as f_pred:
        gt_data = json.load(f_gt)
        pred_data = json.load(f_pred)

    gt_by_image = {}
    for ann in gt_data['annotations']:
        gt_by_image.setdefault(ann['image_id'], []).append(ann['bbox'])

    pred_by_image = {}
    for ann in pred_data['annotations']:
        pred_by_image.setdefault(ann['image_id'], []).append(ann['bbox'])

    ious = []
    TP = 0
    FP = 0
    FN = 0

    for image_id in set(gt_by_image.keys()).union(pred_by_image.keys()):
        gt_boxes = gt_by_image.get(image_id, [])
        pred_boxes = pred_by_image.get(image_id, [])
        matched_gt = set()

        for pred_box in pred_boxes:
            best_iou = 0
            best_gt_idx = -1
            for i, gt_box in enumerate(gt_boxes):
                if i in matched_gt:
                    continue
                score = iou(pred_box, gt_box)
                if score > best_iou:
                    best_iou = score
                    best_gt_idx = i

            if best_iou >= iou_threshold:
                TP += 1
                ious.append(best_iou)
                matched_gt.add(best_gt_idx)
            else:
                FP += 1

        FN += len(gt_boxes) - len(matched_gt)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    mean_iou = np.mean(ious) if ious else 0

    print(f"IoU threshold: {iou_threshold}")
    print(f"True Positives: {TP}")
    print(f"False Positives: {FP}")
    print(f"False Negatives: {FN}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {f1:.3f}")
    print(f"Mean IoU: {mean_iou:.3f}")

if __name__ == "__main__":
    gt_path = "/Users/ecetipici/Downloads/new_manual.json"         # ground truth COCO json dosyanızın adı
    pred_path = "/Users/ecetipici/semi-automatic-video-annotation-tool/coco_annotations_conf_0.50.json"     # model tahmin çıktısı json dosyanızın adı
    evaluate_predictions(gt_path, pred_path, iou_threshold=0.5)