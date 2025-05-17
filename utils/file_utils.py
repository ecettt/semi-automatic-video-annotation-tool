# utils/export_utils.py
import os
import json
import cv2
from datetime import datetime

def export_to_coco(annotations, video_path, video_width, video_height, export_path, show_popup=None):
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    export_dir = os.path.dirname(export_path)
    images_dir = os.path.join(export_dir, "images_coco")
    os.makedirs(images_dir, exist_ok=True)

    label_set = {bbox.label for bboxes in annotations.keyframes.values() for bbox in bboxes}
    label_map = {label: idx for idx, label in enumerate(sorted(label_set))}

    coco_data["categories"] = [
        {"id": idx, "name": label, "supercategory": "object"} for label, idx in label_map.items()
    ]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if show_popup:
            show_popup("Failed to open video file", 2000)
        return

    ann_id = 1
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in annotations.keyframes:
            bboxes = annotations.keyframes[frame_idx]

            image_info = {
                "id": frame_idx,
                "width": video_width,
                "height": video_height,
                "file_name": f"annotated_images/frame_{frame_idx:05d}.jpg",
                "date_captured": datetime.now().isoformat()
            }
            coco_data["images"].append(image_info)

            for bbox in bboxes:
                annotation = {
                    "id": ann_id,
                    "image_id": frame_idx,
                    "category_id": label_map[bbox.label],
                    "bbox": [bbox.x, bbox.y, bbox.width, bbox.height],
                    "area": bbox.width * bbox.height,
                    "iscrowd": 0
                }
                coco_data["annotations"].append(annotation)
                ann_id += 1

            img_path = os.path.join(images_dir, f"{frame_idx:05d}.jpg")
            cv2.imwrite(img_path, frame)

        frame_idx += 1
    cap.release()

    with open(export_path, 'w') as f:
        json.dump(coco_data, f, indent=4)

    if show_popup:
        show_popup(f"Exported annotations to {export_path}", 3000)


def export_to_yolo(annotations, video_path, export_path, show_popup=None):
    os.makedirs(export_path, exist_ok=True)

    image_dir = os.path.join(export_path, "images_yolo")
    label_dir = os.path.join(export_path, "labels")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    label_set = {bbox.label for bboxes in annotations.keyframes.values() for bbox in bboxes}
    label_map = {label: idx for idx, label in enumerate(sorted(label_set))}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if show_popup:
            show_popup("Failed to open video file", 2000)
        return

    for frame_number, bboxes in annotations.keyframes.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            continue

        img_path = os.path.join(image_dir, f"{frame_number:06d}.jpg")
        cv2.imwrite(img_path, frame)

        height, width = frame.shape[:2]
        yolo_lines = []
        for bbox in bboxes:
            class_id = label_map[bbox.label]
            x_center = (bbox.x + bbox.width / 2) / width
            y_center = (bbox.y + bbox.height / 2) / height
            w_norm = bbox.width / width
            h_norm = bbox.height / height
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        label_path = os.path.join(label_dir, f"{frame_number:06d}.txt")
        with open(label_path, 'w') as f:
            f.write("\n".join(yolo_lines))

    data_yaml_path = os.path.join(export_path, "data.yaml")
    with open(data_yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(export_path)}\n")
        f.write("train: images\nval: images\n")
        f.write(f"nc: {len(label_map)}\n")
        f.write(f"names: {list(label_map.keys())}\n")

    if show_popup:
        show_popup(f"Exported annotations to {export_path}", 3000)