"""What the model is shown of a screen: the whole picture once, afterwards only the rectangles that changed."""
import base64
import io
import os

from PIL import Image, ImageChops

CELL = 16  # px: changes closer than this end up in the same rectangle
MIN_SIDE = 32  # px: smaller crops are unreadable for the vision model, so they get some surroundings
MAX_BOXES = 8
FORCE_FULL = "/app/data/full_pictures"
NOISE = 24  # per channel difference that JPEG artefacts stay below
FULL_AT = 0.5  # changed share of the screen above which the whole picture is cheaper to understand


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def changed_boxes(old, new):
    """Tight rectangles (x1, y1, x2, y2) around everything that differs between two images of the same size."""
    r, g, b = ImageChops.difference(old, new).split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > NOISE else 0)
    if not mask.getbbox():
        return []
    w, h = new.size
    cells = {(x, y) for y in range((h + CELL - 1) // CELL) for x in range((w + CELL - 1) // CELL)
             if mask.crop((x * CELL, y * CELL, min(w, (x + 1) * CELL), min(h, (y + 1) * CELL))).getbbox()}
    boxes = []
    while cells:  # connected groups of changed cells
        group, todo = [], [cells.pop()]
        while todo:
            x, y = todo.pop()
            group.append((x, y))
            near = {(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)} & cells
            cells -= near
            todo += near
        xs, ys = [c[0] for c in group], [c[1] for c in group]
        region = (min(xs) * CELL, min(ys) * CELL, min(w, (max(xs) + 1) * CELL), min(h, (max(ys) + 1) * CELL))
        x1, y1, x2, y2 = mask.crop(region).getbbox()
        boxes.append((region[0] + x1, region[1] + y1, region[0] + x2, region[1] + y2))

    def grow(lo, hi, limit):
        if hi - lo < MIN_SIDE:
            lo = max(0, min(lo - (MIN_SIDE - (hi - lo)) // 2, limit - MIN_SIDE))
            hi = min(limit, lo + MIN_SIDE)
        return lo, hi

    out = []
    for x1, y1, x2, y2 in boxes:
        (x1, x2), (y1, y2) = grow(x1, x2, w), grow(y1, y2, h)
        out.append((x1, y1, x2, y2))
    while len(out) > 1:  # join overlapping ones, then the cheapest pairs while there are too many
        cost, i, j = min((_area(_union(a, b)) - _area(a) - _area(b), i, j)
                         for i, a in enumerate(out) for j, b in enumerate(out) if i < j)
        overlap = any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                      for i2, a in enumerate(out) for b in out[i2 + 1:])
        if overlap:
            i, j = next((i, j) for i, a in enumerate(out) for j, b in enumerate(out)
                        if i < j and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])
        elif len(out) <= MAX_BOXES:
            break
        joined = _union(out[i], out[j])
        out = [b for k, b in enumerate(out) if k not in (i, j)] + [joined]
    return sorted(out, key=lambda b: (b[1], b[0]))


def _picture(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


class Screen:
    """One device's screen as the model knows it: a full picture plus the changes sent since."""

    def __init__(self, name):
        self.name = name
        self.forget()

    def forget(self):
        self.seen = None  # the screen as of the last message
        self.messages = []  # messages holding its pictures; the first one has the full picture
        self.sent = 0.0  # changed area sent since then, in screens

    def update(self, jpeg, history):
        """-> (content parts to append, note for the log, message holder to register with `attached`)."""
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        known = self.seen is not None and self.seen.size == img.size and any(m is self.messages[0] for m in history)
        boxes = changed_boxes(self.seen, img) if known else None
        if known and not boxes:
            return [{"type": "text", "text": f"The {self.name} screen looks the same as in the pictures you already have."}], "変化なし", False
        w, h = img.size
        share = sum(map(_area, boxes)) / (w * h) if known else 1
        force = os.path.exists(FORCE_FULL)  # benchmarking switch: always send whole pictures
        if not known or force or share > FULL_AT or self.sent + share > 1.5 or len(self.messages) > 8:
            for m in self.messages:  # superseded: keep only their text
                if isinstance(m["content"], list):
                    m["content"] = "\n".join(p["text"] for p in m["content"] if p["type"] == "text") + "\n(pictures omitted)"
            self.forget()
            self.seen = img
            return [{"type": "text", "text": f"Full {self.name} screen:"}, _picture(img)], "全体", True
        parts = [{"type": "text", "text": f"Only these parts of the {self.name} screen changed since your last picture of it "
                                          f"(everything else is as before):"}]
        for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
            parts.append({"type": "text", "text": f"Part {i}: x {round(x1 * 1000 / w)}-{round(x2 * 1000 / w)}, "
                                                  f"y {round(y1 * 1000 / h)}-{round(y2 * 1000 / h)}"})
            parts.append(_picture(img.crop((x1, y1, x2, y2))))
        self.seen = img
        self.sent += share
        return parts, f"変化した{len(boxes)}か所(画面の{share:.0%})", True

    def attached(self, message):
        self.messages.append(message)
