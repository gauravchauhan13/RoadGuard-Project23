import json

with open("outputs/user_acceptance/threshold_sweep_results.json") as f:
    sweep = json.load(f)

print("=== THRESHOLD STABILITY SWEEP SUMMARY (0.10, 0.15, 0.20, 0.25) ===")
for img, ths in sweep.items():
    print(f"\nImage: {img}")
    for th in ["0.10", "0.15", "0.20", "0.25"]:
        d = ths.get(th, {})
        cnt = d.get("total_defects", 0)
        classes = d.get("classes", [])
        confs = d.get("confs", [])
        lat = d.get("latency_ms", 0)
        events = d.get("events", [])
        det_confs = [round(e.get("detection_confidence", 0), 3) for e in events]
        cls_confs = [round(e.get("confidence", 0), 3) for e in events]
        print(f"  @{th} -> {cnt:2d} defects: {classes} | DetConfs={det_confs} | ClsConfs={cls_confs} | Lat={lat:.0f}ms")
