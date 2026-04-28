import cv2
import numpy as np
import glob
import os
from PIL import Image as PILImage

_EXIF_ROTATE = {
    3: cv2.ROTATE_180,
    6: cv2.ROTATE_90_CLOCKWISE,
    8: cv2.ROTATE_90_CLOCKWISE,
}


# ── Step 1: 로드 + EXIF 회전 + 리사이즈 ──────────────────────────────────────

def load_images(data_dir: str, max_dim: int = 1920) -> list[np.ndarray]:
    paths = sorted(glob.glob(os.path.join(data_dir, "*.jpg")))
    images = []
    for p in paths:
        try:
            orient = (PILImage.open(p)._getexif() or {}).get(274, 1)
        except Exception:
            orient = 1
        img = cv2.imread(p)
        if img is None:
            continue
        if orient in _EXIF_ROTATE:
            img = cv2.rotate(img, _EXIF_ROTATE[orient])
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            s = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        images.append(img)
    h0, w0 = images[0].shape[:2]
    print(f"[INFO] {len(images)} images  ({w0}×{h0})")
    return images


# ── Step 2: Cylindrical Projection ───────────────────────────────────────────

def cylindrical_warp(img: np.ndarray, f: float) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    Xc, Yc = np.meshgrid(np.arange(w, dtype=np.float32) - cx,
                          np.arange(h, dtype=np.float32) - cy)
    Xi = (f * np.tan(Xc / f) + cx).astype(np.float32)
    r  = np.sqrt((Xi - cx) ** 2 + f ** 2)
    Yi = (Yc * r / f + cy).astype(np.float32)
    warped = cv2.remap(img, Xi, Yi, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped[(Xi < 0) | (Xi >= w) | (Yi < 0) | (Yi >= h)] = 0
    return warped


# ── Step 3: SIFT ──────────────────────────────────────────────────────────────

def detect_and_describe(images):
    sift = cv2.SIFT_create(nfeatures=4000)
    kps_list, desc_list = [], []
    for i, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, desc = sift.detectAndCompute(gray, None)
        kps_list.append(kp)
        desc_list.append(desc)
        print(f"  img {i:02d}: {len(kp)} kp")
    return kps_list, desc_list


# ── Step 4: FLANN 매칭 ────────────────────────────────────────────────────────

def match_features(d1, d2, ratio=0.75):
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    raw = flann.knnMatch(d1, d2, k=2)
    return [m for m, n in raw if m.distance < ratio * n.distance]


# ── Step 5: findHomography로 translation 추정 ─────────────────────────────────

def estimate_translation(kp1, kp2, matches, min_match=15):
    if len(matches) < min_match:
        return None, 0
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=4.0)
    if H is None:
        return None, 0
    return (H[0, 2], H[1, 2]), int(mask.sum())


# ── Step 6: 인접 쌍 translation 계산 (실패 시 재시도 + 보간) ─────────────────

def build_translations(kps_list, desc_list):
    n = len(kps_list)
    translations = [None] * (n - 1)

    for i in range(n - 1):
        m = match_features(desc_list[i], desc_list[i + 1])
        t, inl = estimate_translation(kps_list[i], kps_list[i + 1], m)

        if t is None and i + 2 < n:
            m2 = match_features(desc_list[i], desc_list[i + 2])
            t2, inl2 = estimate_translation(kps_list[i], kps_list[i + 2], m2)
            if t2 is not None:
                t = (t2[0] / 2.0, t2[1] / 2.0)
                inl = inl2

        translations[i] = t
        if t:
            print(f"  pair {i:02d}-{i+1:02d}: tx={t[0]:+6.1f}  ty={t[1]:+6.1f}  inliers={inl}")
        else:
            print(f"  pair {i:02d}-{i+1:02d}: FAILED")

    # None 보간
    for i in range(n - 1):
        if translations[i] is not None:
            continue
        prev = next((translations[j] for j in range(i-1,-1,-1) if translations[j]), None)
        nxt  = next((translations[j] for j in range(i+1,n-1) if translations[j]), None)
        if prev and nxt:
            translations[i] = ((prev[0]+nxt[0])/2, (prev[1]+nxt[1])/2)
        elif prev:
            translations[i] = prev
        elif nxt:
            translations[i] = nxt
        else:
            translations[i] = (0.0, 0.0)

    return translations


# ── Step 7: 누적 오프셋 + y-drift 보정 ───────────────────────────────────────

def compute_offsets(translations, ref_idx):
    n = len(translations) + 1
    offsets = [(0.0, 0.0)] * n
    offsets[ref_idx] = (0.0, 0.0)

    for i in range(ref_idx, n - 1):          # ref → right
        tx, ty = translations[i]
        ox, oy = offsets[i]
        offsets[i + 1] = (ox - tx, oy - ty)

    for i in range(ref_idx - 1, -1, -1):     # ref → left
        tx, ty = translations[i]
        ox, oy = offsets[i + 1]
        offsets[i] = (ox + tx, oy + ty)

    # y-drift 보정: ref 기준으로 선형 추세 제거 (ref 이미지는 y=0 유지)
    ys = [oy for _, oy in offsets]
    slope, _ = np.polyfit(range(n), ys, 1)
    if abs(slope) > 0.5:
        print(f"[INFO] y-drift correction: {slope:.2f} px/frame")
        offsets = [(ox, oy - ys[ref_idx] - slope * (i - ref_idx))
                   for i, (ox, oy) in enumerate(offsets)]

    return offsets


# ── Step 8: 캔버스 합성 + alpha blending ─────────────────────────────────────

def composite(cyl_images, offsets):
    h0, w0 = cyl_images[0].shape[:2]
    xs = [ox for ox, _ in offsets]
    ys = [oy for _, oy in offsets]
    x_min = int(np.floor(min(xs)))
    y_min = int(np.floor(min(ys)))
    cw = int(np.ceil(max(xs))) - x_min + w0
    ch = int(np.ceil(max(ys))) - y_min + h0
    print(f"[INFO] canvas: {cw}×{ch}")

    canvas     = np.zeros((ch, cw, 3), dtype=np.float32)
    weight_sum = np.zeros((ch, cw),    dtype=np.float32)

    for img, (ox, oy) in zip(cyl_images, offsets):
        h, w = img.shape[:2]
        px = int(round(ox - x_min))
        py = int(round(oy - y_min))

        sx0 = max(0, -px);        sx1 = min(w, cw - px)
        sy0 = max(0, -py);        sy1 = min(h, ch - py)
        dx0 = max(0, px);         dx1 = dx0 + (sx1 - sx0)
        dy0 = max(0, py);         dy1 = dy0 + (sy1 - sy0)

        if sx1 <= sx0 or sy1 <= sy0:
            continue

        patch = img[sy0:sy1, sx0:sx1].astype(np.float32)
        ph, pw = patch.shape[:2]

        # 좁은 페더존만 블렌딩 (FEATHER px 이상은 weight=1 고정)
        FEATHER = 40
        dx = np.minimum(np.arange(pw), pw - 1 - np.arange(pw)).astype(np.float32)
        dx = np.minimum(dx, FEATHER)
        dy = np.minimum(np.arange(ph), ph - 1 - np.arange(ph)).astype(np.float32)
        dy = np.minimum(dy, FEATHER)
        weight = (np.minimum(dx[np.newaxis, :], dy[:, np.newaxis]) / FEATHER).clip(0.0, 1.0)
        weight *= (patch.sum(axis=2) > 0).astype(np.float32)  # 유효 픽셀만

        canvas    [dy0:dy1, dx0:dx1] += patch * weight[:, :, np.newaxis]
        weight_sum[dy0:dy1, dx0:dx1] += weight

    result = (canvas / np.maximum(weight_sum, 1e-6)[:, :, np.newaxis]).astype(np.uint8)

    # 검은 테두리 크롭
    _, thr = cv2.threshold(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), 1, 255, cv2.THRESH_BINARY)
    pts = cv2.findNonZero(thr)
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
        result = result[y:y+h, x:x+w]
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    DATA_DIR = "./data"
    OUTPUT   = "./result.jpg"
    MAX_DIM  = 1920
    FOV_DEG  = 40.0
    REF_FRAC = 0.5

    images = load_images(DATA_DIR, MAX_DIM)
    if len(images) < 2:
        return

    w0 = images[0].shape[1]
    f  = w0 / (2.0 * np.tan(np.radians(FOV_DEG / 2)))
    print(f"[INFO] focal length: {f:.1f} px")

    print("\n[STEP 2] Cylindrical warping...")
    cyl = [cylindrical_warp(img, f) for img in images]

    print("\n[STEP 3] SIFT detection...")
    kps, descs = detect_and_describe(cyl)

    print("\n[STEP 4/5] Matching + translation estimation...")
    translations = build_translations(kps, descs)

    ref = int(len(images) * REF_FRAC)
    print(f"\n[STEP 6] Accumulating offsets (ref={ref})...")
    offsets = compute_offsets(translations, ref)

    # 최소 x 간격 미달 이미지 제거 (near-duplicate ghosting 방지)
    min_sep = w0 * 0.12   # 이미지 폭의 12% 이상 이동한 것만 사용 (ghosting 감소)
    selected_cyl, selected_off = [cyl[0]], [offsets[0]]
    last_ox = offsets[0][0]
    for i in range(1, len(cyl)):
        ox = offsets[i][0]
        if abs(ox - last_ox) >= min_sep:
            selected_cyl.append(cyl[i])
            selected_off.append(offsets[i])
            last_ox = ox
    print(f"[INFO] kept {len(selected_cyl)}/{len(cyl)} images after near-duplicate filter")

    print("\n[STEP 7] Compositing...")
    result = composite(selected_cyl, selected_off)

    cv2.imwrite(OUTPUT, result)
    print(f"\n[DONE] {OUTPUT}  ({result.shape[1]}×{result.shape[0]})")

    disp = result.copy()
    if disp.shape[1] > 1800:
        s = 1800 / disp.shape[1]
        disp = cv2.resize(disp, (1800, int(disp.shape[0] * s)))
    cv2.imshow("Panorama", disp)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
