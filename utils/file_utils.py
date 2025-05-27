# utils/export_utils.py
import os
import json
import cv2
from datetime import datetime
import numpy as np

def export_to_coco(annotations, video_path, video_width, video_height, export_path, show_popup=None):
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    export_dir = os.path.dirname(export_path)
    images_dir = os.path.join(export_dir, "images_coco")
    os.makedirs(images_dir, exist_ok=True)

    ann_id = 1
    label_set = set()

    for bboxes in annotations.keyframes.values():
        label_set.update([bbox.label for bbox in bboxes])
    for masks in annotations.segmentation_keyframes.values():
        label_set.update([mask.label for mask in masks])
    for polygons in annotations.polygon_keyframes.values():
        label_set.update([polygon.label for polygon in polygons])

    label_map = {label: idx + 1 for idx, label in enumerate(sorted(label_set))}

    coco_data["categories"] = [
        {"id": idx, "name": label, "supercategory": "object"} for label, idx in label_map.items()
    ]

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        has_annotations = (
            frame_idx in annotations.keyframes or
            frame_idx in annotations.segmentation_keyframes or
            frame_idx in annotations.polygon_keyframes
        )

        if has_annotations:
            image_filename = f"frame_{frame_idx:05d}.jpg"
            image_path = os.path.join(images_dir, image_filename)
            cv2.imwrite(image_path, frame)

            coco_data["images"].append({
                "id": frame_idx,
                "width": video_width,
                "height": video_height,
                "file_name": os.path.join("images_coco", image_filename),
                "date_captured": datetime.now().isoformat()
            })

            if frame_idx in annotations.keyframes:
                for bbox in annotations.keyframes[frame_idx]:
                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": frame_idx,
                        "category_id": label_map[bbox.label],
                        "bbox": [bbox.x, bbox.y, bbox.width, bbox.height],
                        "area": bbox.width * bbox.height,
                        "iscrowd": 0
                    })
                    ann_id += 1

            if frame_idx in annotations.segmentation_keyframes:
                for mask in annotations.segmentation_keyframes[frame_idx]:
                    binary_mask = mask.mask
                    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    polygons = []
                    for contour in contours:
                        if contour.size >= 6:
                            polygon = contour.flatten().tolist()
                            polygons.append(polygon)

                    if not polygons:
                        continue

                    x, y, w, h = cv2.boundingRect(binary_mask)
                    area = float(np.sum(binary_mask))

                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": frame_idx,
                        "category_id": label_map[mask.label],
                        "segmentation": polygons,
                        "bbox": [x, y, w, h],
                        "area": area,
                        "iscrowd": 0
                    })
                    ann_id += 1

            if frame_idx in annotations.polygon_keyframes:
                for polygon in annotations.polygon_keyframes[frame_idx]:
                    if len(polygon.points) < 3:
                        continue
                    segmentation = [coord for point in polygon.points for coord in point]
                    if len(segmentation) < 6:
                        continue
                    x_coords = [pt[0] for pt in polygon.points]
                    y_coords = [pt[1] for pt in polygon.points]
                    x_min, y_min = min(x_coords), min(y_coords)
                    width, height = max(x_coords) - x_min, max(y_coords) - y_min
                    contour = np.array(polygon.points, dtype=np.int32)
                    area = float(cv2.contourArea(contour))

                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": frame_idx,
                        "category_id": label_map[polygon.label],
                        "segmentation": [segmentation],
                        "bbox": [x_min, y_min, width, height],
                        "area": area,
                        "iscrowd": 0
                    })
                    ann_id += 1

        frame_idx += 1

    cap.release()

    with open(export_path, "w") as f:
        json.dump(coco_data, f, indent=2)

    if show_popup:
        show_popup(f"Exported annotations to {export_path}", 3000)


def export_to_yolo(annotations, video_path, export_path, show_popup=None):
    os.makedirs(export_path, exist_ok=True)

    image_dir = os.path.join(export_path, "images_yolo")
    label_dir = os.path.join(export_path, "labels")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    label_set = set()
    for bboxes in annotations.keyframes.values():
        label_set.update(bbox.label for bbox in bboxes)
    for masks in annotations.segmentation_keyframes.values():
        label_set.update(mask.label for mask in masks)
    for polygons in annotations.polygon_keyframes.values():
        label_set.update(polygon.label for polygon in polygons)

    label_map = {label: idx for idx, label in enumerate(sorted(label_set))}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if show_popup:
            show_popup("Failed to open video file", 2000)
        return

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        has_annotations = (
                frame_idx in annotations.keyframes or
                frame_idx in annotations.segmentation_keyframes or
                frame_idx in annotations.polygon_keyframes
        )

        if has_annotations:
            height, width = frame.shape[:2]

            img_filename = f"{frame_idx:06d}.jpg"
            img_path = os.path.join(image_dir, img_filename)
            cv2.imwrite(img_path, frame)

            yolo_lines = []

            #bounding box annotations
            if frame_idx in annotations.keyframes:
                for bbox in annotations.keyframes[frame_idx]:
                    class_id = label_map[bbox.label]
                    x_center = (bbox.x + bbox.width / 2) / width
                    y_center = (bbox.y + bbox.height / 2) / height
                    w_norm = bbox.width / width
                    h_norm = bbox.height / height
                    yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

            # polygon annotations
            if frame_idx in annotations.polygon_keyframes:
                for polygon in annotations.polygon_keyframes[frame_idx]:
                    if len(polygon.points) < 3:
                        continue
                    class_id = label_map[polygon.label]
                    norm_points = [f"{x / width:.6f} {y / height:.6f}" for x, y in polygon.points]
                    yolo_lines.append(f"{class_id} {' '.join(norm_points)}")

            # Segmentation mask annotations (converted to polygon)
            if frame_idx in annotations.segmentation_keyframes:
                for mask in annotations.segmentation_keyframes[frame_idx]:
                    binary_mask = mask.mask
                    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for contour in contours:
                        if contour.shape[0] < 3:
                            continue
                        class_id = label_map[mask.label]
                        points = contour.reshape(-1, 2)
                        norm_points = [f"{x / width:.6f} {y / height:.6f}" for x, y in points]
                        yolo_lines.append(f"{class_id} {' '.join(norm_points)}")

            # Write YOLO label file
            label_path = os.path.join(label_dir, f"{frame_idx:06d}.txt")
            with open(label_path, 'w') as f:
                f.write("\n".join(yolo_lines))

        frame_idx += 1

    cap.release()

    # YAML file for YOLO training
    data_yaml_path = os.path.join(export_path, "data.yaml")
    with open(data_yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(export_path)}\n")
        f.write("train: images_yolo\nval: images_yolo\n")
        f.write(f"nc: {len(label_map)}\n")
        f.write(f"names: {list(label_map.keys())}\n")

    if show_popup:
        show_popup(f"Exported annotations to {export_path}", 3000)


def export_to_pascal_voc(annotations, video_path, export_path, show_popup=None):

    os.makedirs(export_path, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if show_popup:
            show_popup("Failed to open video file", 2000)
        return

    has_annotations = sorted(set(annotations.keyframes.keys()) | set(annotations.segmentation_keyframes.keys()))

    for frame_number in has_annotations:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            continue

        bboxes = annotations.keyframes.get(frame_number, [])

        # Create XML content
        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<annotation>
    <folder>annotations</folder>
    <filename>{frame_number:06d}.jpg</filename>
    <path>{os.path.join(export_path, f"{frame_number:06d}.jpg")}</path>
    <source>
        <database>Unknown</database>
    </source>
    <size>
        <width>{frame.shape[1]}</width>
        <height>{frame.shape[0]}</height>
        <depth>3</depth>
    </size>
    <segmented>0</segmented>
"""

        # Add object annotations for each bounding box
        for bbox in bboxes:
            xml_content += f"""
    <object>
        <name>{bbox.label}</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <bndbox>
            <xmin>{int(bbox.x)}</xmin>
            <ymin>{int(bbox.y)}</ymin>
            <xmax>{int(bbox.x + bbox.width)}</xmax>
            <ymax>{int(bbox.y + bbox.height)}</ymax>
        </bndbox>
    </object>
"""
        # Add segmentation mask annotations (converted to polygons)
        if frame_number in annotations.segmentation_keyframes:
            for mask in annotations.segmentation_keyframes[frame_number]:
                binary_mask = mask.mask
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if contour.shape[0] < 3:
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    xml_content += f"""
    <object>
        <name>{mask.label}</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <bndbox>
            <xmin>{int(x)}</xmin>
            <ymin>{int(y)}</ymin>
            <xmax>{int(x + w)}</xmax>
            <ymax>{int(y + h)}</ymax>
        </bndbox>
    </object>
"""

        xml_content += "</annotation>"

        # Save XML file
        xml_filename = os.path.join(export_path, f"{frame_number:06d}.xml")
        with open(xml_filename, 'w') as f:
            f.write(xml_content)

        # Save image file
        img_filename = os.path.join(export_path, f"{frame_number:06d}.jpg")
        cv2.imwrite(img_filename, frame)

    cap.release()

    if show_popup:
        show_popup(f"Exported annotations to {export_path}", 3000)

