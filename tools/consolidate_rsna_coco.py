"""RSNA Pneumonia localization: one COCO image record per image file.

The RSNA COCO files list the same image several times, each record with only some
of its boxes. This writes copies with one record per file name and every box kept
(only the annotation image_id changes). Missing width/height are read from the image.

Run once on Sol, from the repository root:
    ./nvidia.sh python ../tools/consolidate_rsna_coco.py
Output: base/dataset/RSNA-Pneumonia/rsna_{train,val,test}_image_level.json
"""
import argparse
import copy
import json
import os
import sys

from PIL import Image

SOURCE_DIR = "/data/jliang12/nuislam/data_files_splits/rsna_pneumonia"
SOURCES = {"train": "rsnaPneumoniaDetection_Train.json", "val": "rsnaPneumoniaDetection_Valid.json", "test": "rsnaPneumoniaDetection_Test.json"}


def consolidate(data, image_root):
    result = copy.deepcopy(data)
    images, by_name, new_id = [], {}, {}
    for image in data["images"]:
        if image["id"] in new_id:
            raise ValueError("Duplicate image id: " + str(image["id"]))
        name = image["file_name"]
        if name not in by_name:
            by_name[name] = copy.deepcopy(image)
            images.append(by_name[name])
        else:
            for field in set(by_name[name]) | set(image):
                if field != "id" and by_name[name].get(field) != image.get(field):
                    raise ValueError("Different " + field + " for the same image: " + name)
        new_id[image["id"]] = by_name[name]["id"]
    for image in images:
        if image.get("width") is None or image.get("height") is None:
            with Image.open(os.path.join(image_root, image["file_name"])) as im:
                image["width"], image["height"] = im.size
    seen = set()
    for annotation in result["annotations"]:
        if annotation["id"] in seen:
            raise ValueError("Duplicate annotation id: " + str(annotation["id"]))
        seen.add(annotation["id"])
        annotation["image_id"] = new_id[annotation["image_id"]]
    result["images"] = images
    return result


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "base"))
    from config.config_datasets import DATASETS_CONFIG

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source_dir", default=SOURCE_DIR)
    parser.add_argument("--image_root", default=DATASETS_CONFIG["loc_rsnapneumonia_root"])
    parser.add_argument("--output_dir", default=os.path.join(root, "base", "dataset", "RSNA-Pneumonia"))
    args = parser.parse_args()

    merged_splits = {}
    for split, source in SOURCES.items():
        with open(os.path.join(args.source_dir, source)) as f:
            data = json.load(f)
        merged_splits[split] = consolidate(data, args.image_root)
        print(split, len(data["images"]), "image records ->", len(merged_splits[split]["images"]), "images,",
              len(merged_splits[split]["annotations"]), "boxes (same as before)")
    names = {split: {image["file_name"] for image in merged["images"]} for split, merged in merged_splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if names[a] & names[b]:
            raise SystemExit("Image found in both " + a + " and " + b + ": " + str(len(names[a] & names[b])))
    os.makedirs(args.output_dir, exist_ok=True)
    for split, merged in merged_splits.items():
        output = os.path.join(args.output_dir, "rsna_" + split + "_image_level.json")
        with open(output + ".partial", "w") as f:
            json.dump(merged, f)
        os.replace(output + ".partial", output)
        print("Wrote", output)
    print("Done. No image is in two splits.")


if __name__ == "__main__":
    main()
