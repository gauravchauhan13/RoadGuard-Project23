import json

with open("outputs/user_acceptance/representative_results.json") as f:
    rep = json.load(f)

for r in rep:
    src = r["source_image_path"]
    base = src.replace("\\", "/").split("/")[-1]
    if any(k in base for k in ["02_alligator_crack", "05_potholes", "demo_road_sample_02_potholes", "04_longitudinal_crack", "03_road_damage"]):
        print(f"\n=== Image: {base} ===")
        for ev in r["events"]:
            ev_id = ev.get("event_id", "EV")
            det_c = ev.get("detection", {}).get("class")
            det_conf = ev.get("detection", {}).get("confidence")
            fin_c = ev.get("damage_class")
            fin_conf = ev.get("confidence")
            cls_info = ev.get("classification", {})
            probs = cls_info.get("probabilities", [])
            print(f"  {ev_id}: Detector={det_c} ({det_conf:.2f}) -> GoogLeNet={fin_c} ({fin_conf:.2f})")
            if len(probs) == 4:
                print(f"    D00: {probs[0]:.4f}")
                print(f"    D10: {probs[1]:.4f}")
                print(f"    D20: {probs[2]:.4f}")
                print(f"    D40: {probs[3]:.4f}")
