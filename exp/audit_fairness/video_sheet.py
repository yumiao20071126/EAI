"""Contact sheet (grid of evenly spaced frames) from an mp4. Usage: video_sheet.py <mp4> <out.jpg> [n_frames] [tile_w]"""
import sys, cv2, numpy as np
src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
tw = int(sys.argv[4]) if len(sys.argv) > 4 else 480
cap = cv2.VideoCapture(src)
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = np.linspace(0, N - 1, n).astype(int)
tiles = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    if not ok:
        continue
    h, w = f.shape[:2]
    f = cv2.resize(f, (tw, int(h * tw / w)))
    cv2.putText(f, f"frame {i}/{N} (~step {2*i})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(f)
cols = 2
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.concatenate([np.concatenate(tiles[k:k + cols], 1) for k in range(0, len(tiles), cols)], 0)
cv2.imwrite(dst, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
print(dst, grid.shape, N)
