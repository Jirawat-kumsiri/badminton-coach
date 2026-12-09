#!/usr/bin/env python3
"""Badminton form checker: overhead swing ("hit") and defensive receive stance ("def").

Usage:
    pip install ultralytics opencv-python
    python badminton_coach.py clip.mov --mode hit --hand R
    python badminton_coach.py clip.mov --mode def --hand R

Outputs (in <clip>_coach/):
    skeleton.mp4   the clip with skeleton, racket-wrist trail and joint angles
    report.html    checklist with good / adjust / fix, targets, tips and the frame of each problem
    poses.json     cached keypoints; re-run with --from-json to re-grade without pose detection

Filming: hit = side view, def = front view; whole body in frame, one main person.
"""
import argparse, base64, json, math, os, statistics, sys

import cv2
import numpy as np

# COCO-17 keypoints (YOLO pose)
SIDE = {"R": dict(S=6, E=8, W=10, H=12, K=14, A=16, oS=5, oE=7, oW=9, oH=11, oK=13, oA=15),
        "L": dict(S=5, E=7, W=9, H=11, K=13, A=15, oS=6, oE=8, oW=10, oH=12, oK=14, oA=16)}
EDGES = [(5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10), (0, 5), (0, 6)]
LABEL = {"good": "ดี", "warn": "ควรปรับ", "bad": "ต้องแก้", "na": "ไม่มีข้อมูล"}


# ---------------------------------------------------------------- pose extraction
def extract(video, model_name, conf):
    from ultralytics import YOLO
    model = YOLO(model_name)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames, i = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r = model(img, verbose=False, conf=conf)[0]
        rec = {"i": i}
        if r.keypoints is not None and len(r.keypoints.xy):
            boxes = r.boxes.xyxy.cpu().numpy()
            b = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))  # largest person
            rec["k"] = r.keypoints.xy[b].cpu().numpy().round(1).tolist()
            rec["c"] = r.keypoints.conf[b].cpu().numpy().round(3).tolist()
        frames.append(rec)
        i += 1
        if n:
            print(f"\rpose {i}/{n}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return {"fps": fps, "W": W, "H": H, "d": frames}


# ---------------------------------------------------------------- geometry
def pt(f, i):
    return np.array(f["k"][i], dtype=float)


def mid(f, a, b):
    return (pt(f, a) + pt(f, b)) / 2


def dist(a, b):
    return float(np.hypot(*(a - b)))


def angle(f, a, b, c):
    u, v = pt(f, a) - pt(f, b), pt(f, c) - pt(f, b)
    d = np.linalg.norm(u) * np.linalg.norm(v) or 1.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / d))))


def pct(vals, p):
    v = sorted(x for x in vals if x is not None and math.isfinite(x))
    return v[min(len(v) - 1, round(p * (len(v) - 1)))] if v else float("nan")


def med(vals):
    return pct(vals, 0.5)


def rate(v, good, warn, higher_better):
    if v is None or not math.isfinite(v):
        return "na"
    if higher_better:
        return "good" if v >= good else "warn" if v >= warn else "bad"
    return "good" if v <= good else "warn" if v <= warn else "bad"


# ---------------------------------------------------------------- grading
def analyze(P, mode, hand):
    F, fps = P["d"], P["fps"]
    I = SIDE[hand]
    ok = [i for i, f in enumerate(F) if "k" in f]
    if len(ok) < 0.3 * len(F):
        raise SystemExit("จับตัวคนได้น้อยเกินไป: ถ่ายให้เห็นทั้งตัว แสงพอ และมีคนเด่นคนเดียว")
    S, E, Wr, Hp, K, A = I["S"], I["E"], I["W"], I["H"], I["K"], I["A"]
    arm = pct([dist(pt(F[i], S), pt(F[i], E)) + dist(pt(F[i], E), pt(F[i], Wr)) for i in ok], 0.9)
    upper = pct([dist(pt(F[i], S), pt(F[i], E)) for i in ok], 0.9)
    torso = med([dist(mid(F[i], 5, 6), mid(F[i], 11, 12)) for i in ok])
    leg = pct([dist(pt(F[i], Hp), pt(F[i], K)) + dist(pt(F[i], K), pt(F[i], A)) for i in ok], 0.9)
    has = lambda i: 0 <= i < len(F) and "k" in F[i]
    rng = lambda a, b: [i for i in range(max(0, a), min(len(F) - 1, b) + 1) if has(i)]
    reach = lambda i: (pt(F[i], S)[1] - pt(F[i], Wr)[1]) / arm
    elb = lambda i: angle(F[i], S, E, Wr)
    sec = lambda s: int(round(s * fps))
    items, reps = [], []

    if mode == "hit":
        R = [reach(i) if has(i) else -9 for i in range(len(F))]
        win = sec(0.4)
        for i in ok:
            if R[i] < 0.35:
                continue
            if all(R[j] <= R[i] for j in range(max(0, i - win), min(len(F), i + win + 1))):
                if not reps or i - reps[-1] > sec(0.8):
                    reps.append(i)
        if not reps:
            raise SystemExit("ไม่พบจังหวะตีเหนือหัว: ตรวจ --mode/--hand และให้เห็นแขนชัด")
        per = []
        for c in reps:
            near = rng(c - sec(0.25), c + sec(0.1))
            ext = max(near, key=elb)
            prep = rng(c - sec(1.0), c - sec(0.15))
            cocked = [i for i in prep if pt(F[i], Wr)[1] < pt(F[i], S)[1] and elb(i) < 110]
            prep = cocked or prep or [c]
            drop = med([math.degrees(math.asin(max(-1, min(1, (pt(F[i], E)[1] - pt(F[i], S)[1]) / upper)))) for i in prep])
            kw = rng(c - sec(1.0), c) or [c]
            kf = min(kw, key=lambda i: angle(F[i], Hp, K, A))
            pw = rng(c - sec(1.0), c - sec(0.15)) or [c]
            off = max((pt(F[i], I["oS"])[1] - pt(F[i], I["oW"])[1]) / arm for i in pw)
            aft = rng(c + 1, c + sec(1.0)) or [c]
            low = max((pt(F[i], Wr)[1] - pt(F[i], S)[1]) / torso for i in aft)
            a0 = pt(F[c], A)
            step = max(dist(pt(F[i], A), a0) / leg for i in aft)
            per.append(dict(c=c, reach=R[c], elbC=elb(c), ext=R[ext], extF=ext, drop=drop, prepF=prep[len(prep) // 2],
                            knee=angle(F[kf], Hp, K, A), kneeF=kf, off=off, low=low, lowF=aft[-1], step=step, stepF=aft[-1]))

        def agg(key, worst_high):
            v = med([p[key] for p in per])
            w = (max if worst_high else min)(per, key=lambda p: p[key])
            return v, w

        v, w = agg("reach", False)
        items.append(("จุดกระทบสูงพอไหม", f"ข้อมือสูงกว่าไหล่ {v*100:.0f}% ของความยาวแขน", "≥ 75%", rate(v, .75, .55, True),
                      "เอื้อมตีให้สูงขึ้น แขนเหยียดขึ้นเหนือหัว เยื้องไปข้างหน้าเล็กน้อย (ราว 12–1 นาฬิกา)", w["c"]))
        v, w = agg("elbC", False)
        items.append(("แขนเหยียดตอนกระทบ", f"ข้อศอก {v:.0f}°", "≥ 150°", rate(v, 150, 130, True),
                      "เหยียดศอกให้สุดตอนกระทบลูก ถ้ายังงออยู่ จุดกระทบจะต่ำและแรงหาย", w["c"]))
        v, w = agg("ext", False)
        items.append(("แขนเหยียดขึ้นบน ไม่ใช่ดันไปข้างหน้า", f"ตอนแขนตรงที่สุด ข้อมือสูงกว่าไหล่ {v*100:.0f}%", "≥ 70%", rate(v, .7, .45, True),
                      "ถ้าแขนตรงสุดตอนอยู่ระดับไหล่ แปลว่ากำลังผลักไม้ไปข้างหน้า ให้เหยียดสุดตอนไม้อยู่เหนือหัว", w["extF"]))
        v, w = agg("drop", True)
        items.append(("ข้อศอกตอนเตรียมตี", f"ต่ำกว่าแนวไหล่ {v:.0f}°" if v >= 0 else f"สูงกว่าแนวไหล่ {-v:.0f}°", "ไม่ต่ำกว่าไหล่เกิน 12°",
                      rate(v, 12, 25, False), "ยกศอกข้างถือไม้ให้อยู่ราวระดับไหล่ตั้งแต่ท่าเตรียม แล้วให้ศอกนำขึ้นก่อนตอนสวิง", w["prepF"]))
        v, w = agg("knee", True)
        items.append(("ย่อเข่าขาหลังก่อนตี", f"เข่าข้างถือไม้งอสุด {v:.0f}°", "≤ 150°", rate(v, 150, 165, False),
                      "ย่อเข่าขาหลังและทิ้งน้ำหนักไว้ก่อนสวิง เพื่อดันแรงจากพื้นขึ้นมา", w["kneeF"]))
        v, w = agg("off", False)
        items.append(("แขนอีกข้างตอนเตรียม", "ยกสูงกว่าไหล่" if v > 0 else "อยู่ต่ำกว่าไหล่", "ชูขึ้นเหนือไหล่", rate(v, .3, .05, True),
                      "ชูแขนข้างที่ไม่ถือไม้ขึ้นชี้ลูกตอนเตรียม แล้วดึงลงแนบตัวตอนตี ช่วยให้ลำตัวหมุน", w["prepF"]))
        v, w = agg("low", False)
        items.append(("ส่งไม้หลังตี", "ไม้ลงมาถึงระดับสะโพก" if v >= .9 else "ไม้ลงมาแค่ระดับอก" if v >= .4 else "แขนค้างอยู่ระดับไหล่หรือสูงกว่า",
                      "ไม้ไหลลงถึงสะโพกอีกข้าง", rate(v, .9, .4, True), "หลังกระทบให้ปล่อยไม้ไหลลงข้ามตัวไปทางสะโพกอีกข้าง อย่าหยุดแขนค้างไว้ข้างหน้า", w["lowF"]))
        v, w = agg("step", False)
        items.append(("ถ่ายน้ำหนัก ก้าวเท้าตาม", f"เท้าข้างถือไม้ขยับ {v*100:.0f}% ของความยาวขา", "≥ 35%", rate(v, .35, .2, True),
                      "หลังตีให้เท้าข้างถือไม้ก้าวหรือเตะสลับขึ้นมาข้างหน้า เพื่อถ่ายน้ำหนักและกลับมาตั้งหลักเร็ว", w["stepF"]))
    else:
        speed = {i: dist(pt(F[i], Wr), pt(F[i - 1], Wr)) / arm * fps for i in ok if has(i - 1)}
        still = [i for i in ok if speed.get(i, 9) < 0.8] or ok
        move = [i for i in ok if speed.get(i, 0) > 2]

        def pick(frames, fn, worst_high):
            vals = {i: fn(i) for i in frames}
            return med(list(vals.values())), (max if worst_high else min)(vals, key=vals.get)

        v, f = pick(ok, lambda i: (angle(F[i], 11, 13, 15) + angle(F[i], 12, 14, 16)) / 2, True)
        items.append(("ย่อเข่า", f"เข่าเฉลี่ย {v:.0f}°", "≤ 150°", rate(v, 150, 162, False),
                      "ย่อเข่าลง ลดสะโพกต่ำ ลงน้ำหนักที่ปลายเท้า พร้อมพุ่งได้ทุกทิศ", f))

        def lean(i):
            d = mid(F[i], 5, 6) - mid(F[i], 11, 12)
            return math.degrees(math.atan2(abs(d[0]), abs(d[1]) or 1e-6))
        v, f = pick(ok, lean, False)
        items.append(("โน้มตัวไปข้างหน้า", f"ลำตัวเอียงจากแนวตั้ง {v:.0f}° (ภาพ 2D)", "≥ 12° (ถ่ายด้านข้างจะวัดได้ชัด)", rate(v, 12, 6, True),
                      "โน้มลำตัวไปข้างหน้าเล็กน้อย ไม่ยืนตัวตรง ไหล่อยู่เหนือเข่า", f))
        v, f = pick(ok, lambda i: dist(pt(F[i], 15), pt(F[i], 16)) / (dist(pt(F[i], 5), pt(F[i], 6)) or 1), False)
        items.append(("ความกว้างของเท้า", f"กว้าง {v:.1f} เท่าของไหล่", "≥ 1.3 เท่า (ถ่ายด้านหน้า)", rate(v, 1.3, 1.05, True),
                      "แยกเท้ากว้างกว่าไหล่เล็กน้อย ให้ฐานมั่นคงและก้าวออกได้ทั้งสองข้าง", f))
        v, f = pick(still, lambda i: (mid(F[i], 11, 12)[1] - pt(F[i], Wr)[1]) / torso, False)
        items.append(("ตำแหน่งมือถือไม้ตอนรอ", "มืออยู่ข้างหน้าระดับเอวขึ้นไป" if v >= .25 else "มืออยู่ระดับสะโพก" if v >= 0 else "มือห้อยต่ำกว่าสะโพก",
                      "ข้างหน้าตัว ระดับเอว–อก", rate(v, .25, 0, True),
                      "ยกไม้มาไว้ข้างหน้าระดับเอว ศอกงอเล็กน้อย หัวไม้ชี้ขึ้นหรือชี้ไปข้างหน้า (โปรแกรมไม่เห็นหัวไม้ ต้องเช็กในวิดีโอเอง)", f))
        if len(move) > 3:
            v, f = pct([elb(i) for i in move], 0.9), max(move, key=elb)
        else:
            v, f = float("nan"), ok[0]
        items.append(("วงสวิงกระชับ", f"ข้อศอกเหยียดสุดระหว่างสวิง {v:.0f}°" if math.isfinite(v) else "ไม่พบการสวิง", "≤ 145° (ศอกยังงอ)",
                      rate(v, 145, 160, False), "ใช้วงสั้นๆ ศอกงอไว้ ส่งแรงด้วยข้อมือ แขนท่อนล่าง และนิ้ว จะกลับมารับลูกถัดไปได้ทัน", f))
        v, f = pick(still, lambda i: (mid(F[i], 11, 12)[1] - pt(F[i], I["oW"])[1]) / torso, False)
        items.append(("แขนอีกข้าง", "ยกไว้ข้างหน้า" if v >= .2 else "ปล่อยห้อยข้างตัว", "ยกไว้ข้างหน้า ช่วยทรงตัว", rate(v, .2, -.1, True),
                      "ยกแขนข้างที่ไม่ถือไม้ขึ้นมาไว้ข้างหน้านิดหน่อย ช่วยทรงตัวและหมุนไปฝั่งแบ็คแฮนด์ได้เร็วขึ้น", f))
    return [dict(title=t, value=v, target=g, status=s, tip=tip, frame=int(fr)) for t, v, g, s, tip, fr in items], reps


# ---------------------------------------------------------------- drawing & output
def draw(img, f, hand, trail, hit_now):
    I = SIDE[hand]
    h, w = img.shape[:2]
    lw = max(3, w // 220)
    racket = {(I["S"], I["E"]), (I["E"], I["W"])}
    other = {(I["oS"], I["oE"]), (I["oE"], I["oW"])}
    for a, b in zip(trail, trail[1:]):
        cv2.line(img, a, b, (0, 220, 255), max(2, lw // 2))
    if "k" not in f:
        return img
    k, c = f["k"], f["c"]
    for a, b in EDGES:
        if c[a] < .3 or c[b] < .3:
            continue
        key = (min(a, b), max(a, b))
        col = (63, 210, 255) if key in {tuple(sorted(e)) for e in racket} else (255, 211, 111) if key in {tuple(sorted(e)) for e in other} else (255, 255, 255)
        cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), col, lw, cv2.LINE_AA)
    for j, p in enumerate(k):
        if c[j] >= .3:
            cv2.circle(img, tuple(map(int, p)), int(lw * 1.2), (255, 255, 255), -1, cv2.LINE_AA)
    txt = f"elbow {angle(f, I['S'], I['E'], I['W']):.0f}  knee {angle(f, I['H'], I['K'], I['A']):.0f}/{angle(f, I['oH'], I['oK'], I['oA']):.0f}"
    fs = w / 900
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(img, (10, 10), (30 + tw, 30 + th * 2 if hit_now else 30 + th), (0, 0, 0), -1)
    cv2.putText(img, txt, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    if hit_now:
        cv2.putText(img, "CONTACT", (20, 25 + th * 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 220, 255), 2, cv2.LINE_AA)
    return img


def render(video, P, hand, reps, items, out):
    cap = cv2.VideoCapture(video)
    fps, W, H = P["fps"], P["W"], P["H"]
    scale = min(1.0, 720 / max(W, H))
    size = (int(W * scale) // 2 * 2, int(H * scale) // 2 * 2)
    vw = cv2.VideoWriter(os.path.join(out, "skeleton.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    want = {it["frame"] for it in items}
    shots, trail, i = {}, [], 0
    wr = SIDE[hand]["W"]
    while True:
        ok, img = cap.read()
        if not ok or i >= len(P["d"]):
            break
        f = P["d"][i]
        if "k" in f:
            trail.append(tuple(map(int, f["k"][wr])))
        trail = trail[-int(fps * 0.4):]
        img = draw(img, f, hand, trail, any(abs(i - c) <= 1 for c in reps))
        small = cv2.resize(img, size)
        vw.write(small)
        if i in want:
            shots[i] = base64.b64encode(cv2.imencode(".jpg", cv2.resize(img, (size[0] // 2 * 2, size[1] // 2 * 2)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
        i += 1
    vw.release()
    return shots


def report_html(items, reps, P, mode, hand, shots, out):
    score = {"good": 1, "warn": .5, "bad": 0}
    graded = [it for it in items if it["status"] != "na"]
    total = round(sum(score[it["status"]] for it in graded) / max(1, len(graded)) * 100)
    order = {"bad": 0, "warn": 1, "good": 2, "na": 3}
    fps = P["fps"]
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rows = []
    for it in sorted(items, key=lambda x: order[x["status"]]):
        img = shots.get(it["frame"])
        rows.append(f"""<div class="it"><div class="hd"><h3>{esc(it['title'])}</h3><span class="chip {it['status']}">{LABEL[it['status']]}</span></div>
<p class="v">{esc(it['value'])} <em>· เป้า {esc(it['target'])}</em></p>{'' if it['status']=='good' else f"<p class='tip'>{esc(it['tip'])}</p>"}
{f'<figure><img src="data:image/jpeg;base64,{img}" alt=""><figcaption>เฟรม {it["frame"]} · {it["frame"]/fps:.2f} s</figcaption></figure>' if img else ''}</div>""")
    rep_line = f"พบการตี {len(reps)} ครั้ง ค่าที่แสดงเป็นค่ากลางของทุกครั้ง · " if mode == "hit" else ""
    html = f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ผลตรวจท่าแบด</title><style>
body{{margin:0;font:16px/1.55 system-ui,"Noto Sans Thai",sans-serif;background:#f3f6f4;color:#13201b}}
header{{background:#0f6b4f;color:#fff;padding:20px 5vw}}h1{{margin:0;font-size:28px}}header p{{margin:6px 0 0;opacity:.9}}
main{{max-width:900px;margin:0 auto;padding:20px 5vw;display:grid;gap:14px}}
.it{{background:#fff;border:1px solid #dbe4df;border-radius:14px;padding:14px 16px}}.hd{{display:flex;justify-content:space-between;gap:10px;align-items:start}}
h3{{margin:0;font-size:18px}}.chip{{color:#fff;border-radius:999px;padding:2px 10px;font-size:13px;white-space:nowrap}}
.good{{background:#1f9d61}}.warn{{background:#d98a00}}.bad{{background:#d64535}}.na{{background:#7a8a84}}
.v{{margin:6px 0 0}}.v em{{color:#5a6b64;font-style:normal}}.tip{{margin:4px 0 0;color:#38473f}}
figure{{margin:10px 0 0}}img{{max-width:100%;max-height:420px;border-radius:10px;display:block}}figcaption{{font-size:13px;color:#5a6b64}}
</style></head><body><header><h1>คะแนน {total} / 100 · {'ท่าตี' if mode=='hit' else 'ท่ารับ'}</h1>
<p>{rep_line}ถือมือ{'ขวา' if hand=='R' else 'ซ้าย'} · ตัวเลขประมาณจากภาพ 2D มุมกล้องมีผล</p></header><main>{''.join(rows)}</main></body></html>"""
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    return total


def main():
    ap = argparse.ArgumentParser(description="Badminton form checker")
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["hit", "def"], default="hit", help="hit = overhead swing, def = receive stance")
    ap.add_argument("--hand", choices=["R", "L"], default="R")
    ap.add_argument("--model", default="yolo11m-pose.pt", help="YOLO pose weights (downloaded automatically)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--from-json", help="reuse poses.json from an earlier run")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.video)[0] + "_coach"
    os.makedirs(out, exist_ok=True)
    if a.from_json:
        P = json.load(open(a.from_json))
    else:
        P = extract(a.video, a.model, a.conf)
        json.dump(P, open(os.path.join(out, "poses.json"), "w"))
    items, reps = analyze(P, a.mode, a.hand)
    shots = render(a.video, P, a.hand, reps, items, out)
    total = report_html(items, reps, P, a.mode, a.hand, shots, out)
    print(f"\nคะแนน {total}/100" + (f" · พบการตี {len(reps)} ครั้ง" if a.mode == "hit" else ""))
    for it in items:
        print(f"  [{LABEL[it['status']]:>8}] {it['title']}: {it['value']}  (เป้า {it['target']})")
    print(f"\nไฟล์ผลลัพธ์: {out}/report.html , {out}/skeleton.mp4")


if __name__ == "__main__":
    main()
