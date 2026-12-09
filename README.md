# Badminton Coach

Pose-based badminton form checker: overhead swing (hit) and defensive receive stance.

## Live on the phone (web)

Open the GitHub Pages site on your phone, tap **เริ่มกล้อง** and allow the camera.
Runs MediaPipe Pose on-device; draws the skeleton and speaks Thai cues.

- Hit mode: camera at the side. Live "elbow up" cue while preparing; a 7-point card after each swing.
- Receive mode: camera in front. Knee bend, racket height, swing size, stance width; voice cue when a fault lasts > 1.5 s.

## Python

```
pip install ultralytics opencv-python pillow
python python/badminton_coach.py clip.mov --mode hit --hand R   # report.html + skeleton.mp4
python python/badminton_live.py --mode def                       # webcam, real time
```
