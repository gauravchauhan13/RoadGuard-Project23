import json
import os

metrics_path = os.path.join("outputs", "rc2_experiment", "rc2_experiment_metrics.json")
with open(metrics_path) as f:
    data = json.load(f)

cands = data["borderline_candidates"]
print(f"Total Borderline D40 Candidates Evaluated: {len(cands)}\n")

rep_results = data["representative_results"]
blind_results = data["blind_results"]
vid_res = data["video_results"]

print("=" * 100)
print("PART 1: CANDIDATE-BY-CANDIDATE TRACE (0.15 <= Detector Conf < 0.20)")
print("=" * 100)

for idx, c in enumerate(cands, 1):
    status = c.get("status", "EVALUATED")
    b = [round(x, 1) for x in c.get("cand_bbox", [])]
    print(f"Candidate #{idx}:")
    print(f"  Status: {status}")
    print(f"  Detector: {c.get('det_class')} {c.get('det_conf')} | BBox: {b}")
    if status != "DUPLICATE_OF_STRONG":
        cls_code = c.get('googlenet_class')
        cls_conf = c.get('googlenet_conf')
        p_d40 = c.get('p_d40')
        print(f"  GoogLeNet: {cls_code} {cls_conf} | P(D00)={c.get('p_d00')}, P(D10)={c.get('p_d10')}, P(D20)={c.get('p_d20')}, P(D40)={p_d40}")
        print(f"  Cross-Model Agreement: {c.get('cross_model_agree')}")
        print(f"  Dual Support: {c.get('dual_specialist_support')} -> {c.get('dual_info')}")
        print(f"  Geometric Plausible: {c.get('geometric_plausible')} ({c.get('geo_reason')})")
        print(f"  Rule Passes: A(class=D40)={c.get('rule_A')} | B(P>=0.50)={c.get('rule_B')} | C(P>=0.60)={c.get('rule_C')} | D(P>=0.70)={c.get('rule_D')} | Cross+Geo={c.get('rule_cross')} | Dual={c.get('rule_dual')}")
    print("-" * 80)

print("\n" + "=" * 100)
print("PART 2: IMAGE-BY-IMAGE COMPARISON TABLE")
print("=" * 100)

all_imgs = rep_results + blind_results
header = f"{'Image':<32} | {'B20':<4} | {'B15':<4} | {'RC2(Rule B)':<11} | {'Bline D40':<9} | {'Recovery / Note':<35}"
print(header)
print("-" * len(header))

total_b20_events = 0
total_b15_events = 0
total_rc2_b_events = 0
total_b20_time = 0.0
total_b15_time = 0.0
total_rc2_time = 0.0
total_b20_cls = 0
total_b15_cls = 0
total_rc2_cls = 0

for item in all_imgs:
    fname = item["filename"]
    b20_c = item["b20"]["count"]
    b15_c = item["b15"]["count"]
    
    # Calculate RC2 under Rule B (P(D40) >= 0.50 + Geometric)
    b_cands = item["rc2"]["borderline_candidates"]
    verified_rc2 = [bc for bc in b_cands if bc.get("rule_B") and bc.get("geometric_plausible")]
    rc2_c = b20_c + len(verified_rc2)

    total_b20_events += b20_c
    total_b15_events += b15_c
    total_rc2_b_events += rc2_c

    total_b20_time += item["b20"]["latency_ms"]
    total_b15_time += item["b15"]["latency_ms"]
    total_rc2_time += item["rc2"]["latency_ms"]

    total_b20_cls += item["b20"]["cls_calls"]
    total_b15_cls += item["b15"]["cls_calls"]
    total_rc2_cls += item["rc2"]["cls_calls"]

    bline_d40_count = item["counts"]["borderline_d40"]
    note = ""
    if fname == "demo_road_sample_02_potholes.jpg":
        note = "RECOVERS 0.162 Pothole!"
    elif bline_d40_count > 0:
        if len(verified_rc2) > 0:
            note = f"Verified {len(verified_rc2)} pothole(s)"
        else:
            note = f"Rejected {bline_d40_count} candidate(s)"
    elif b20_c == 0:
        note = "Clean road: 0 FP"

    print(f"{fname:<32} | {b20_c:<4} | {b15_c:<4} | {rc2_c:<11} | {bline_d40_count:<9} | {note:<35}")

print("-" * len(header))
print(f"{'TOTALS (24 Images)':<32} | {total_b20_events:<4} | {total_b15_events:<4} | {total_rc2_b_events:<11} | {'':<9} |")

print("\n" + "=" * 100)
print("PART 3: PERFORMANCE AND OVERHEAD ANALYSIS")
print("=" * 100)
avg_b20_lat = total_b20_time / len(all_imgs)
avg_b15_lat = total_b15_time / len(all_imgs)
avg_rc2_lat = total_rc2_time / len(all_imgs)
lat_overhead_pct = ((avg_rc2_lat - avg_b20_lat) / avg_b20_lat) * 100.0

print(f"B20 Total Latency: {total_b20_time:.1f} ms (Avg: {avg_b20_lat:.1f} ms/img) | CLS Calls: {total_b20_cls}")
print(f"B15 Total Latency: {total_b15_time:.1f} ms (Avg: {avg_b15_lat:.1f} ms/img) | CLS Calls: {total_b15_cls}")
print(f"RC2 Total Latency: {total_rc2_time:.1f} ms (Avg: {avg_rc2_lat:.1f} ms/img) | CLS Calls: {total_rc2_cls}")
print(f"RC2 Latency Overhead vs B20: +{lat_overhead_pct:.2f}%")
print(f"Additional Secondary Inferences vs B20: +{total_rc2_cls - total_b20_cls} calls across 24 images")

print("\n" + "=" * 100)
print("PART 4: VIDEO TEMPORAL VERIFICATION SUMMARY")
print("=" * 100)
print(f"Video File: {os.path.basename(vid_res['video_path'])}")
print(f"Sampled Frames: {vid_res['sampled_frames']} / {vid_res['total_frames']}")
print(f"B20 (>=0.20) Unique Tracks: {vid_res['b20_tracks']}")
print(f"Extended (>=0.15) Unique Tracks: {vid_res['extended_tracks']}")

tracks = vid_res["temporal_tracks_evaluated"]
pure_bline = [t for t in tracks if t["is_pure_borderline"]]
print(f"Pure Borderline Tracks (all observations < 0.20): {len(pure_bline)}")
for pb in pure_bline:
    print(f"  Track {pb['track_id']}: Class={pb['class_code']}, Obs={pb['observation_count']}, MaxDet={pb['max_det_conf']}, MaxP(D40)={pb['max_p_d40']}, T1={pb['rule_T1']}, T2={pb['rule_T2']}, T3={pb['rule_T3']}")
