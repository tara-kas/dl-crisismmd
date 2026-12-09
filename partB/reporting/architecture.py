"""Draw the four actual Part B networks as bottom-up layer diagrams."""

import argparse
from math import hypot
from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--language", choices=("zh", "en"), default="zh")
english = parser.parse_args().language == "en"


def local(zh, en):
    return en if english else zh


OUTPUT = ROOT / "runs" / "report" / "figures" / local("02_network_architecture_zh.pdf", "02_network_architecture_en.pdf")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 1140, 817
for name, filename in (("Latin", "DejaVuSans.ttf"), ("LatinBold", "DejaVuSans-Bold.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(Path(get_data_path()) / "fonts" / "ttf" / filename)))
if not english:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

c = Canvas(str(OUTPUT), pagesize=(W, H), pageCompression=1)
c.setTitle(local("CrisisMMD B 部分：四组五分类网络的逐层结构",
                 "CrisisMMD Part B | Five-class humanitarian classification"))
c.setSubject(local("从下往上阅读的 TextCNN、ResNet18、图文融合与类别加权网络图",
                   "Text-only, image-only, fusion and class-weighted fusion architectures"))
c.setLineJoin(1)
c.setLineCap(1)

ink = "#202020"
fine = "#404344"
muted = "#51545A"
white = "#FFFFFF"
grey = "#F2F2F0"
pink = "#F7DFE2"
blue = "#CDE7F4"
butter = "#F5EFC3"
peach = "#F8DEC0"
green = "#DFEDDE"
violet = "#E8DEF1"
gold = "#F5C693"
rust = "#91480C"


def font_for(s, bold):
    if not english and not s.isascii():
        return "STSong-Light"
    return "LatinBold" if bold else "Latin"


def text(x, y, s, size=16, bold=False, color=ink, align="center", limit=None):
    face = font_for(s, bold)
    span = pdfmetrics.stringWidth(s, face, size)
    if limit is not None and span > limit:
        size *= limit / span
        span = limit
    if align == "center":
        x -= span / 2
    elif align == "right":
        x -= span
    c.setFont(face, size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, s)
    return span


def shape(x, y, w, h, fill, *, line=ink, weight=1.9, corner=4):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(line))
    c.setLineWidth(weight)
    c.roundRect(x, y, w, h, corner, fill=1, stroke=1)


def box(x, y, w, h, caption, fill, size=16, *, bold=False, second=None, subsize=13):
    shape(x - w / 2, y - h / 2, w, h, fill)
    if second is None:
        text(x, y - size * .34, caption, size, bold, limit=w - 7)
    else:
        text(x, y + 1, caption, size, bold, limit=w - 7)
        text(x, y - subsize - 2, second, subsize, color=fine, limit=w - 6)


def arrow(points, *, color=ink, width=2.0, pointed=True, corner=4, tip=6.8):
    """An orthogonal polyline, with rounded bends and a filled terminal arrow."""
    c.setStrokeColor(HexColor(color))
    c.setFillColor(HexColor(color))
    c.setLineWidth(width)
    path = c.beginPath()
    path.moveTo(*points[0])
    for before, at, after in zip(points, points[1:], points[2:]):
        dx1, dy1 = at[0] - before[0], at[1] - before[1]
        dx2, dy2 = after[0] - at[0], after[1] - at[1]
        d1, d2 = hypot(dx1, dy1), hypot(dx2, dy2)
        radius = min(corner, d1 / 2, d2 / 2)
        entry = at[0] - radius * dx1 / d1, at[1] - radius * dy1 / d1
        exit_ = at[0] + radius * dx2 / d2, at[1] + radius * dy2 / d2
        path.lineTo(*entry)
        path.curveTo(*at, *at, *exit_)
    x, y = points[-1]
    dx, dy = x - points[-2][0], y - points[-2][1]
    norm = hypot(dx, dy)
    dx, dy = dx / norm, dy / norm
    shrink = tip * .68 if pointed else 0
    path.lineTo(x - dx * shrink, y - dy * shrink)
    c.drawPath(path)
    if pointed:
        base = x - tip * dx, y - tip * dy
        r = tip * .50
        tri = c.beginPath()
        tri.moveTo(x, y)
        tri.lineTo(base[0] - r * dy, base[1] + r * dx)
        tri.lineTo(base[0] + r * dy, base[1] - r * dx)
        tri.close()
        c.drawPath(tri, fill=1, stroke=0)


def up(x, y0, y1, **kwargs):
    arrow([(x, y0), (x, y1)], **kwargs)


def shell(x, lo, hi, w, kind, attribute=None):
    left = x - w / 2
    shape(left, lo, w, hi - lo, grey, weight=2.0, corner=10)
    # A break in the top rule labels the enclosure without crossing its output.
    for edge, label, bold, size, right in (
        (left + 8, kind, True, 13.3, False),
        (left + w - 8, attribute, False, 12.5, True),
    ):
        if not label:
            continue
        length = pdfmetrics.stringWidth(label, font_for(label, bold), size)
        x0 = edge - length if right else edge
        c.setFillColor(HexColor(white))
        c.rect(x0 - 2.2, hi, length + 4.4, 8, fill=1, stroke=0)
        c.setFillColor(HexColor(grey))
        c.rect(x0 - 2.2, hi - 5.4, length + 4.4, 5.5, fill=1, stroke=0)
        text(x0, hi - 3.75, label, size, bold, color=fine, align="left")


def input_block(x, raw, process, sub):
    text(x, 64, raw, 18, True)
    up(x, 82, 98)
    box(x, 119, 145, 40, process, pink, 16, second=sub, subsize=13.3)
    up(x, 140, 161)


def text_path(x):
    shell(x, 150, 405, 155, "TextCNN", local("可训练", "trainable"))
    input_block(x, local("推文文字", "Tweet text"), local("分词", "Tokenize"),
                local("最多 64 个词元", "up to 64 tokens"))
    box(x, 180, 130, 34, local("128 维词嵌入", "Token embedding"), pink,
        local(16, 14.5), second=local(None, "128-D per token"), subsize=12)

    # All three widths see the same embeddings. ReLU and pooling act per branch.
    up(x, 198, 212, pointed=False)
    for delta, kernel in ((-46, 3), (0, 4), (46, 5)):
        kx = x + delta
        if delta == 0:
            up(kx, 212, 223, tip=6)
        else:
            arrow([(x, 210), (kx, 210), (kx, 223)], tip=6)
        box(kx, 236, 40, 24, f"k={kernel}", peach, 14.0)
        up(kx, 249, 265, tip=6.4)
    box(x, 279, 134, 26, local("逐路 ReLU", "ReLU per branch"), butter, 15)
    up(x, 293, 308)
    box(x, 324, 134, 30, local("逐路全局最大池化", "Global max pool"), green,
        local(15, 14.5), second=local(None, "per branch"), subsize=11.5)
    up(x, 340, 353)
    box(x, 373, 134, 38, local("三路拼接 · 192 维", "Concatenate"), violet, 15,
        second=local(None, "3 × 64 = 192"), subsize=13)


def image_path(x):
    shell(x, 150, 405, 155, local("ResNet18", "ResNet-18"), local("冻结", "frozen"))
    input_block(x, local("RGB 配图", "RGB image"), local("缩放与中心裁剪", "Resize, center crop"),
                local("像素归一化", "normalize pixels"))
    box(x, 180, 131, 34, local("卷积与最大池化", "Conv + max pool"), blue, 15.5)
    # Show one residual block with a distinct shortcut around F(x). The four
    # stages each contain two such blocks, with projections where needed.
    shape(x - 65, 208, 130, 131, "#FBFBFA", line="#757575", weight=1.1, corner=8)
    up(x, 198, 225)
    arrow([(x, 216), (x - 52, 216), (x - 52, 275), (x - 10, 275)], tip=6.8)
    box(x, 240, 86, 28, local("残差变换 F", "Residual F(x)"), peach, local(14.5, 13))
    up(x, 255, 265, width=1.75, tip=6)
    c.setStrokeColor(HexColor(ink))
    c.setFillColor(HexColor(white))
    c.setLineWidth(1.9)
    c.circle(x, 275, 9, fill=1, stroke=1)
    c.setLineWidth(1.7)
    c.line(x - 4.6, 275, x + 4.6, 275)
    c.line(x, 270.4, x, 279.6)
    up(x, 285, 292, tip=5.4)
    box(x, 305, 78, 24, "ReLU", butter, 15)
    c.setFillColor(HexColor("#FBFBFA"))
    c.rect(x + 25, 333, 31, 11, stroke=0, fill=1)
    text(x + 40, 335, "×8", 12.5, True, color=fine)
    up(x, 318, 352)
    box(x, 373, 134, 38, local("全局平均池化", "Global average pool"), green,
        local(15.4, 14), second=local("512 维 · 缓存", "512-D, cached"), subsize=13)


def classifier(x, input_dim):
    shell(x, 477, 673, 173, local("分类器", "Classifier"))
    linear = local("全连接", "Linear")
    boxes = (
        (504, 31, f"{linear} {input_dim} → 128", blue),
        (548, 27, "ReLU", butter),
        (591, 29, "Dropout (0.3)", butter),
        (643, 39, f"{linear} 128 → 5", blue),
    )
    for i, (y, h, caption, fill) in enumerate(boxes):
        if i:
            prev_y, prev_h, _, _ = boxes[i - 1]
            up(x, prev_y + prev_h / 2 + 1, y - h / 2 - 1)
        box(x, y, 150, h, caption, fill, 16.3, second=local("五类分数", "5 class logits") if i == 3 else None,
            subsize=13)
    up(x, 663.5, local(697, 695))


def fusion(x, left, right):
    for encoder_x, port in ((left, x - 47), (right, x + 47)):
        arrow([(encoder_x, 392.5), (encoder_x, 422), (port, 422), (port, 433)])
    box(x, 453, 225, 37, local("图文拼接   192 + 512 = 704 维", "Concatenate features"), violet, 15.5,
        bold=True, second=local(None, "192 text + 512 image = 704"), subsize=13)
    up(x, 472, 487)


c.setFillColor(HexColor(white))
c.rect(0, 0, W, H, fill=1, stroke=0)
text(25, 787, local("CrisisMMD B 部分 · 四组五分类网络",
                    "CrisisMMD Part B · Five-class humanitarian classification"), 24, True, align="left")
text(W - 25, 790, local("从下向上读 ↑", "Read from bottom to top ↑"), 15, color=muted, align="right")

networks = (
    (local("B1  纯文字", "B1  Text only"), 111, 192),
    (local("B2  纯图像", "B2  Image only"), 303, 512),
    (local("B3  图文融合", "B3  Text–image fusion"), 575, 704),
    (local("B4  加权图文融合", "B4  Class-weighted fusion"), 935, 704),
)
for idx, (name, x, dim) in enumerate(networks):
    text(x, 752, name, 20.5, True)
    if idx == 0:
        text_path(x)
    elif idx == 1:
        image_path(x)
    else:
        text_path(x - 82.5)
        image_path(x + 82.5)
    classifier(x, dim)
    if idx < 2:
        up(x, 392.5, 487)
    else:
        fusion(x, x - 82.5, x + 82.5)
    loss_name = local("加权交叉熵", "Class-weighted") if idx == 3 else local("普通交叉熵", "Standard")
    box(x, 715, 135, local(33, 38), loss_name, gold if idx == 3 else "#F3F0DB",
        local(17.5, 15.5), bold=True, second=local(None, "cross-entropy"), subsize=14.2)

# Class weights enter only the B4 training loss, from the side.
text(1081, 720, local("类别权重 w[y]", "Weight w[y]"), 15, True, color=rust)
text(1081, 702, local("按真实标签取值", "for true class y"), 13.5, color=rust)
arrow([(local(1044, 1032), 715), (1004, 715)], color=rust, width=2.25, tip=7.6)

c.setLineWidth(.65)
c.setStrokeColor(HexColor("#C7C7C4"))
c.line(25, 47, W - 25, 47)
text(25, 28, local("k 为一维卷积核宽度，每路输出 64 个通道。ResNet18 使用 ImageNet 预训练权重。",
                   "Each 1D convolution (k = 3, 4 or 5) has 64 output channels. ResNet-18 uses ImageNet weights."),
     13.4, color=fine, align="left", limit=590)
text(25, 10, local("图像分支有 4 个阶段，每阶段 2 个残差块。维度变化时，捷径先做投影再相加。",
                   "Each of its four stages has two residual blocks. Shortcuts use a projection when shapes change."),
     13.4, color=fine, align="left", limit=590)
text(625, 28, local("B4 训练时按真实标签 y 选权重 w[y]，给该样本的交叉熵加权。",
                    "B4 weights each training example's loss by w[y], using its true class y."),
     13.4, color=fine, align="left", limit=490)
text(625, 10, local("预测时，四组都取五类分数中最高的一类。",
                    "At inference, all four models select the class with the highest score."),
     13.4, color=fine, align="left", limit=490)

c.showPage()
c.save()
