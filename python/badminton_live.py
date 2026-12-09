#!/usr/bin/env python3
"""Real-time badminton form coach from a webcam (or a video file).

    pip install ultralytics opencv-python pillow
    python badminton_live.py --mode def            # receive stance, camera in front
    python badminton_live.py --mode hit            # overhead swing, camera at the side
    python badminton_live.py --mode hit --source clip.mov --save out.mp4   # test on a clip

Keys: q = quit, m = switch hit/def, h = switch hand.
Phone as camera: macOS Continuity Camera (--source 1), or an IP-camera app (--source http://...).
Needs badminton_coach.py in the same folder.
"""
import argparse, collections, math, os, time

import cv2
import numpy as np

from badminton_coach import SIDE, angle, dist, mid, pt, pct

FONT_PATHS = ["/System/Library/Fonts/Supplemental/Thonburi.ttc", "/System/Library/Fonts/Thonburi.ttc",
              "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/LeelawUI.ttf",
              "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf", "/usr/share/fonts/opentype/noto/NotoSansThai-Regular.ttf",
              "/usr/share/fonts/truetype/tlwg/Loma.ttf", "/usr/share/fonts/opentype/tlwg/Loma.otf"]
GOOD, WARN, BAD = (97, 157, 31), (0, 138, 217), (53, 69, 214)  # BGR


class Painter:
    """Draws Thai text with Pillow when a Thai font exists; otherwise falls back to English."""
    def __init__(self):
        self.font = None
        try:
            from PIL import ImageFont
            for p in FONT_PATHS:
                if os.path.exists(p):
                    self.ImageFont, self.path = ImageFont, p
                    self.font = True
                    break
        except ImportError:
            pass
        self.cache = {}

    def lines(self, img, rows, x, y, size):
        """rows: list of (thai, english, bgr)."""
        if self.font:
            from PIL import Image, ImageDraw
            f = self.cache.get(size) or self.cache.setdefault(size, self.ImageFont.truetype(self.path, size))
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil, "RGBA")
            for th, _, col in rows:
                w = d.textlength(th, font=f)
                d.rounded_rectangle([x - 8, y - 4, x + w + 12, y + size + 10], 10, fill=(0, 0, 0, 170))
                d.text((x, y), th, font=f, fill=(col[2], col[1], col[0]))
                y += size + 18
            img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        else:
            s = size / 34
            for _, en, col in rows:
                (w, h), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
                cv2.rectangle(img, (x - 8, y - 4), (x + w + 12, y + h + 14), (0, 0, 0), -1)
                cv2.putText(img, en, (x, y + h + 4), cv2.FONT_HERSHEY_SIMPLEX, s, col, 2, cv2.LINE_AA)
                y += h + 26


def status(v, good, warn, higher):
    if not math.isfinite(v):
        return WARN
    ok = (v >= good) if higher else (v <= good)
    mid_ = (v >= warn) if higher else (v <= warn)
    return GOOD if ok else WARN if mid_ else BAD


class Coach:
    def __init__(self, fps, mode, hand):
        self.fps, self.mode, self.hand = fps, mode, hand
        self.buf = collections.deque(maxlen=int(fps * 4))   # recent frames with keypoints
        self.idx = 0
        self.last_rep = None          # (frame index of contact, result rows)
        self.pending = None           # contact frame waiting for follow-through data
        self.card_until = 0
        self.scales = None

    def push(self, k, c):
        self.buf.append({"i": self.idx, "k": k, "c": c})
        self.idx += 1
        if len(self.buf) % 15 == 0 or self.scales is None:
            self._scales()

    def _scales(self):
        I = SIDE[self.hand]
        F = list(self.buf)
        if len(F) < 5:
            return
        self.scales = dict(
            arm=pct([dist(pt(f, I["S"]), pt(f, I["E"])) + dist(pt(f, I["E"]), pt(f, I["W"])) for f in F], .9),
            upper=pct([dist(pt(f, I["S"]), pt(f, I["E"])) for f in F], .9),
            torso=pct([dist(mid(f, 5, 6), mid(f, 11, 12)) for f in F], .5),
            leg=pct([dist(pt(f, I["H"]), pt(f, I["K"])) + dist(pt(f, I["K"]), pt(f, I["A"])) for f in F], .9))

    # ---- live cues for the current frame
    def cues(self):
        if not self.buf or not self.scales:
            return [("ยืนให้เห็นทั้งตัวในกล้อง", "Step back: show your whole body", WARN)]
        f, I, s = self.buf[-1], SIDE[self.hand], self.scales
        rows = []
        if self.mode == "def":
            knee = (angle(f, 11, 13, 15) + angle(f, 12, 14, 16)) / 2
            rows.append((f"ย่อเข่า {knee:.0f}°  (เป้า ≤150°)", f"Knees {knee:.0f} deg (target <=150)", status(knee, 150, 162, False)))
            hand_h = (mid(f, 11, 12)[1] - pt(f, I["W"])[1]) / s["torso"]
            rows.append(("ไม้อยู่ข้างหน้า ระดับเอว" if hand_h >= .25 else "ยกไม้ขึ้น! อย่าห้อยต่ำ", "Racket hand up" if hand_h >= .25 else "RACKET UP!", status(hand_h, .25, 0, True)))
            recent = list(self.buf)[-int(self.fps * .6):]
            swing = [angle(g, I["S"], I["E"], I["W"]) for g, h in zip(recent[1:], recent) if dist(pt(g, I["W"]), pt(h, I["W"])) / s["arm"] * self.fps > 2]
            if swing:
                e = max(swing)
                rows.append((f"วงสวิง: ศอก {e:.0f}° " + ("กระชับดี" if e <= 145 else "สั้นลงอีก งอศอกไว้"), f"Swing elbow {e:.0f} deg" + ("" if e <= 145 else " - SHORTER"), status(e, 145, 160, False)))
            width = dist(pt(f, 15), pt(f, 16)) / (dist(pt(f, 5), pt(f, 6)) or 1)
            rows.append((f"เท้ากว้าง {width:.1f} เท่าไหล่", f"Stance {width:.1f}x shoulders", status(width, 1.3, 1.05, True)))
        else:
            reach = (pt(f, I["S"])[1] - pt(f, I["W"])[1]) / s["arm"]
            e = angle(f, I["S"], I["E"], I["W"])
            if reach > 0 and e < 110:  # racket cocked behind head
                drop = math.degrees(math.asin(max(-1, min(1, (pt(f, I["E"])[1] - pt(f, I["S"])[1]) / s["upper"]))))
                rows.append((f"ศอกต่ำกว่าไหล่ {drop:.0f}° " + ("ดี" if drop <= 12 else "ยกศอกขึ้น!"), f"Elbow {drop:.0f} deg below shoulder" + ("" if drop <= 12 else " - ELBOW UP"), status(drop, 12, 25, False)))
                knee = angle(f, I["H"], I["K"], I["A"])
                rows.append((f"เข่าหลัง {knee:.0f}° " + ("ดี" if knee <= 150 else "ย่อลงอีก"), f"Back knee {knee:.0f} deg", status(knee, 150, 165, False)))
            else:
                rows.append(("พร้อมตี: ยกไม้ไว้หลังหัว", "Ready: racket up behind head", WARN))
        return rows

    # ---- per-swing grading for hit mode (runs ~1 s after contact)
    def update_hit(self):
        if self.mode != "hit" or not self.scales or len(self.buf) < self.fps:
            return
        I, s, F, fps = SIDE[self.hand], self.scales, list(self.buf), int(round(self.fps))
        reach = lambda f: (pt(f, I["S"])[1] - pt(f, I["W"])[1]) / s["arm"]
        if self.pending is None:
            w = int(.4 * fps)
            if len(F) > 2 * w:
                c = F[-w - 1]
                win = F[-2 * w - 1:]
                if reach(c) > .35 and reach(c) >= max(reach(g) for g in win) and (self.last_rep is None or c["i"] - self.last_rep > .8 * fps):
                    self.pending = c["i"]
            return
        if self.idx - self.pending < int(fps * 1.0):
            return
        c = self.pending
        self.pending, self.last_rep = None, c
        by = {f["i"]: f for f in F}
        rng = lambda a, b: [by[i] for i in range(a, b + 1) if i in by]
        cf = by.get(c)
        if cf is None:
            return
        elb = lambda f: angle(f, I["S"], I["E"], I["W"])
        near = rng(c - int(.25 * fps), c + int(.1 * fps)) or [cf]
        ext = max(near, key=elb)
        prep = rng(c - fps, c - int(.15 * fps))
        cocked = [f for f in prep if pt(f, I["W"])[1] < pt(f, I["S"])[1] and elb(f) < 110] or prep or [cf]
        drop = float(np.median([math.degrees(math.asin(max(-1, min(1, (pt(f, I["E"])[1] - pt(f, I["S"])[1]) / s["upper"])))) for f in cocked]))
        knee = min(angle(f, I["H"], I["K"], I["A"]) for f in (rng(c - fps, c) or [cf]))
        aft = rng(c + 1, c + fps) or [cf]
        low = max((pt(f, I["W"])[1] - pt(f, I["S"])[1]) / s["torso"] for f in aft)
        step = max(dist(pt(f, I["A"]), pt(cf, I["A"])) / s["leg"] for f in aft)
        r, ec, ex = reach(cf), elb(cf), reach(ext)
        self.card = [
            (f"จุดกระทบสูง {r*100:.0f}%", f"Contact height {r*100:.0f}%", status(r, .75, .55, True)),
            (f"ศอกตอนกระทบ {ec:.0f}°", f"Elbow at contact {ec:.0f}", status(ec, 150, 130, True)),
            (f"เหยียดสุดที่ความสูง {ex*100:.0f}%" + ("" if ex >= .7 else " (ดันไปข้างหน้า)"), f"Full extension at {ex*100:.0f}%", status(ex, .7, .45, True)),
            (f"ศอกตอนเตรียม ต่ำกว่าไหล่ {drop:.0f}°", f"Prep elbow drop {drop:.0f}", status(drop, 12, 25, False)),
            (f"ย่อเข่าหลัง {knee:.0f}°", f"Back knee {knee:.0f}", status(knee, 150, 165, False)),
            ("ส่งไม้ลงถึงสะโพก" if low >= .9 else "ส่งไม้ยังไม่สุด", "Follow-through " + ("ok" if low >= .9 else "short"), status(low, .9, .4, True)),
            (f"ก้าวเท้าตาม {step*100:.0f}%", f"Step-through {step*100:.0f}%", status(step, .35, .2, True)),
        ]
        self.card_until = time.time() + 3.5
        self.reps = getattr(self, "reps", 0) + 1


def skeleton(img, k, c, hand):
    from badminton_coach import EDGES
    I = SIDE[hand]
    lw = max(3, img.shape[1] // 250)
    rk = {tuple(sorted(e)) for e in [(I["S"], I["E"]), (I["E"], I["W"])]}
    for a, b in EDGES:
        if c[a] < .3 or c[b] < .3:
            continue
        col = (63, 210, 255) if tuple(sorted((a, b))) in rk else (255, 255, 255)
        cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), col, lw, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hit", "def"], default="def")
    ap.add_argument("--hand", choices=["R", "L"], default="R")
    ap.add_argument("--source", default="0", help="camera index, video file or stream URL")
    ap.add_argument("--model", default="yolo11n-pose.pt", help="n = fastest; s/m = more accurate, slower")
    ap.add_argument("--save", help="write the annotated stream to this mp4")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    is_file = isinstance(src, str) and os.path.exists(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if not is_file:
        fps = 15.0  # typical processing rate on a laptop CPU; refined below
    coach, paint = Coach(fps, a.mode, a.hand), Painter()
    writer, t_prev, rate_est = None, time.time(), []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r = model(img, verbose=False, conf=.3)[0]
        if r.keypoints is not None and len(r.keypoints.xy):
            boxes = r.boxes.xyxy.cpu().numpy()
            b = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            k, c = r.keypoints.xy[b].cpu().numpy().tolist(), r.keypoints.conf[b].cpu().numpy().tolist()
            coach.push(k, c)
            coach.update_hit()
            skeleton(img, k, c, coach.hand)
        size = max(22, img.shape[1] // 32)
        title = [(f"โหมด: {'ท่าตี' if coach.mode == 'hit' else 'ท่ารับ'} · มือ{'ขวา' if coach.hand == 'R' else 'ซ้าย'}" + (f" · ตีแล้ว {getattr(coach, 'reps', 0)} ครั้ง" if coach.mode == 'hit' else ''),
                  f"{'HIT' if coach.mode == 'hit' else 'RECEIVE'} mode, hand {coach.hand}", (255, 255, 255))]
        rows = coach.card if coach.mode == "hit" and time.time() < coach.card_until else coach.cues()
        paint.lines(img, title + rows, 20, 16, size)
        if not is_file:  # adapt fps to real processing speed for timing windows
            now = time.time(); rate_est.append(1 / max(1e-3, now - t_prev)); t_prev = now
            if len(rate_est) == 30:
                coach.fps = float(np.median(rate_est)); rate_est.clear()
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        if not a.no_show:
            cv2.imshow("Badminton coach (q quit, m mode, h hand)", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                coach.mode = "def" if coach.mode == "hit" else "hit"; coach.card_until = 0
            if key == ord("h"):
                coach.hand = "L" if coach.hand == "R" else "R"; coach._scales()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
