import os
import glob
import json
import xml.etree.ElementTree as ET

with open("outputs/user_acceptance/random_selected_manifest.json") as f:
    selected = json.load(f)

print("=== GROUND TRUTH & ROADGUARD PREDICTIONS ON 15 RANDOM BLIND IMAGES ===")

with open("outputs/user_acceptance/random_blind_results.json") as f:
    results = json.load(f)

for idx, item in enumerate(selected):
    fn = item["filename"]
    stem = os.path.splitext(fn)[0]
    xml_matches = glob.glob(f"data/archives/rdd2022_india/**/{stem}.xml", recursive=True)
    gt_objs = []
    if xml_matches:
        tree = ET.parse(xml_matches[0])
        root = tree.getroot()
        for obj in root.findall("object"):
            gt_objs.append(obj.find("name").text)

    rg_res = results[idx]
    events = rg_res.get("events", [])
    pred_classes = [e["damage_class"] for e in events]
    pred_confs = [round(e.get("confidence", 0), 2) for e in events]
    det_confs = [round(e.get("detection_confidence", 0), 2) for e in events]

    print(f"\n#{idx+1:02d}: {fn}")
    print(f"  Ground Truth: {gt_objs if gt_objs else 'Clean road / No defects labeled'}")
    print(f"  RoadGuard:    {len(events)} detected -> Classes: {pred_classes} (GoogLeNet conf: {pred_confs}, Det conf: {det_confs})")
