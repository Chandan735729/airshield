"""Explanations: Grad-CAM for the YOLO detectors, the AST audio model and the drone CRNN;
a per-patch activation map for the OWLv2 detector (which scores every image patch directly)."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _norm(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def _overlay(image_bgr: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((cv2.resize(_norm(cam), image_bgr.shape[1::-1]) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 0.55, heat, 0.45, 0)


def yolo_gradcam(detector, frame: np.ndarray, label: str) -> np.ndarray | None:
    """Grad-CAM over the feature maps entering the YOLO detection head, targeting the strongest
    anchor scores of the detector class that maps to `label`."""
    from ultralytics.data.augment import LetterBox

    classes = [i for i, n in enumerate(detector.names) if detector.mapping.get(n) == label]
    if not classes:
        return None
    net = detector.model.model
    device = next(net.parameters()).device
    size = detector.imgsz
    boxed = LetterBox((size, size), auto=False)(image=frame)
    x = torch.from_numpy(boxed[:, :, ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(device)

    head, feats = net.model[-1], []
    handle = head.register_forward_pre_hook(lambda _m, inputs: feats.extend(inputs[0]))
    flags = [p.requires_grad for p in net.parameters()]
    was_training = net.training
    try:
        net.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = net(x)
            decoded = out[0] if isinstance(out, (tuple, list)) else out  # (1, 4+nc, anchors)
            score = sum(decoded[0, 4 + k].topk(10).values.sum() for k in classes)
            grads = torch.autograd.grad(score, feats, allow_unused=True)
    finally:
        handle.remove()
        for p, f in zip(net.parameters(), flags):
            p.requires_grad_(f)
        net.train(was_training)

    total = None
    for f, g in zip(feats, grads):
        if g is None:
            continue
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * f).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        total = cam if total is None else total + cam
    if total is None:
        return None
    cam = total.detach().float().cpu().numpy()
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = int(round((size - nh) / 2 - 0.1)), int(round((size - nw) / 2 - 0.1))
    return _overlay(frame, cam[top:top + nh, left:left + nw])


def owlv2_map(detector, frame: np.ndarray, label: str) -> np.ndarray:
    return _overlay(frame, detector.heatmap(frame, label))


def _spectrogram_images(spec: np.ndarray, cam: np.ndarray):
    """spec, cam: (mels, frames). Returns (plain, overlay) BGR images, low pitch at the bottom."""
    spec = ((spec - spec.min()) / (np.ptp(spec) + 1e-8) * 255).astype(np.uint8)
    base = cv2.resize(cv2.applyColorMap(spec[::-1], cv2.COLORMAP_MAGMA), (900, 300))
    return base, _overlay(base, cam[::-1].copy())


def ast_gradcam(analyzer, window: np.ndarray, class_indices: list[int]):
    """Grad-CAM over the AST patch tokens entering the last transformer block."""
    model = analyzer.ast
    cfg = model.config
    feats = analyzer.extractor([window], sampling_rate=16000, return_tensors="pt")["input_values"]
    store = {}
    body = model.audio_spectrogram_transformer
    layer = (body.layers if hasattr(body, "layers") else body.encoder.layer)[-1]

    def grab(_m, args, kwargs):
        hidden = (args[0] if args else kwargs["hidden_states"]).detach().float().requires_grad_(True)
        store["h"] = hidden
        return ((hidden.to(analyzer.dtype), *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": hidden.to(analyzer.dtype)})

    handle = layer.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        with torch.enable_grad():
            logits = model(input_values=feats.to(analyzer.device, analyzer.dtype)).logits.float()
            grad = torch.autograd.grad(logits[0, class_indices].max(), store["h"])[0]
    finally:
        handle.remove()
    freq = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    time = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    tokens, g = store["h"][0, 2:], grad[0, 2:]
    cam = F.relu((tokens * g.mean(0, keepdim=True)).sum(-1)).reshape(freq, time).detach().cpu().numpy()
    spec = feats[0].numpy().T  # (mels, frames)
    used = min(spec.shape[1], int(len(window) / 160))
    cam = cv2.resize(cam, (spec.shape[1], spec.shape[0]))[:, :used]
    return _spectrogram_images(spec[:, :used], cam)


def crnn_gradcam(analyzer, chunk: np.ndarray):
    """Grad-CAM on the drone CRNN: last convolution block, 1 s chunk."""
    net = analyzer.crnn
    wav = torch.from_numpy(chunk)[None].to(analyzer.device)
    logmel = ((analyzer.to_db(analyzer.mel(wav)) + 40) / 40).unsqueeze(1)
    store = {}
    handle = net.encoder.enc3.register_forward_hook(lambda _m, _i, o: store.update(a=o))
    try:
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):  # cuDNN RNN backward needs train mode
            logit = net(logmel)[0, 0]
            grad = torch.autograd.grad(logit, store["a"])[0]
    finally:
        handle.remove()
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().cpu().numpy()  # (mel/4, T/2)
    spec = logmel[0, 0].detach().cpu().numpy()
    cam = cv2.resize(cam, (spec.shape[1], spec.shape[0]))
    return _spectrogram_images(spec, cam)
