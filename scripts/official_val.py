"""Ultralytics' own validation of a detector, used to cross-check scripts/eval_pretrained_video.py."""
import sys

if __name__ == "__main__":
    from ultralytics import YOLO
    r = YOLO(sys.argv[1]).val(data=sys.argv[2], imgsz=640, batch=16, device=0, workers=0, plots=False,
                              verbose=False, project="C:/as_aodval/runs", name="val", exist_ok=True, conf=0.001)
    print("OFFICIAL mAP50 %.4f mAP50-95 %.4f P %.4f R %.4f" % (r.box.map50, r.box.map, r.box.mp, r.box.mr))
    print("per-class AP50:", {r.names[int(c)]: round(float(a), 4) for c, a in zip(r.box.ap_class_index, r.box.ap50)})
