import os
import struct
import random
from PIL import Image, ImageDraw
import xml.etree.ElementTree as ET
from pydantic import BaseModel
from scipy.interpolate import make_interp_spline
import numpy as np
import math
import string
import glob
import jsonlines
from rich.progress import track

all_punctuation = set(string.punctuation + '，。！？：“”‘’（）【】——、 ')

COLOR_TABLE = [(0, 0, 0),
               (0, 0, 0), (0, 0, 0), (64, 64, 64), (96, 96, 96), (128, 128, 128), (0, 0, 64), (0, 0, 128), (0, 64, 0),  # gray
               # (255, 0, 0), (255, 192, 0), (192, 64, 0), (255, 0, 255), (255, 0, 128),  # red
               # (0, 0, 255), (0, 0, 160), (0, 64, 192), (64, 64, 192), (64, 64, 204), (0, 192, 255), (64, 0, 192), (0, 64, 128), (0, 128, 128),
               # (64, 0, 128)  # blue
               ]

# COLOR_TABLE = [(0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0), (0, 0, 0),
#                (64, 64, 64), (0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0),
#                (0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0), (0, 0, 0), (64, 64, 64), (0, 0, 0), (0, 0, 0),
#                 (255, 0, 0), (255, 192, 0), (192, 64, 0), (255, 0, 255), (255, 0, 128),
#                (0, 0, 255), (0, 0, 160), (0, 64, 192), (64, 64, 192), (64, 64, 204), (0, 192, 255), (64, 0, 192), (0, 64, 128), (0, 128, 128),
#                (64, 0, 128)]


def resize_image(img, max_height=64):
    # 获取原始尺寸
    original_width, original_height = img.size

    if original_height > max_height:
        # 计算新的宽度
        aspect_ratio = original_width / original_height
        new_width = int(aspect_ratio * max_height)

        # 缩放图像
        img = img.resize((new_width, max_height), Image.Resampling.LANCZOS)

    return img


def compact(image, color=0, padding=5):
    img_array = np.array(image)
    # 找到边缘的非零像素
    non_zero_indices = np.where(img_array != color)
    # 获取边界框的坐标
    min_y, max_y = np.min(non_zero_indices[0]), np.max(non_zero_indices[0])
    min_x, max_x = np.min(non_zero_indices[1]), np.max(non_zero_indices[1])
    h, w, _ = img_array.shape
    l = max(0, min_x - padding)
    t = max(0, min_y - padding)
    r = min(max_x + padding, w)
    b = min(max_y + padding, h)
    out = image.crop((l, t, r, b))
    return out


def _bezier_curve(t, p0, p1, p2, p3):
    """Compute a point in a cubic Bezier curve."""
    x = ((1 - t) ** 3) * p0[0] + 3 * ((1 - t) ** 2) * t * p1[0] + 3 * (1 - t) * (t ** 2) * p2[0] + (t ** 3) * p3[0]
    y = ((1 - t) ** 3) * p0[1] + 3 * ((1 - t) ** 2) * t * p1[1] + 3 * (1 - t) * (t ** 2) * p2[1] + (t ** 3) * p3[1]
    return x, y


def draw_bezier_line(draw, x1, x2, y, fill, width):
    """Draw a Bezier line between two endpoints with random control points."""
    # 随机生成两个控制点
    width_, height_ = draw.im.size
    control_point1 = (random.randint(x1 + 10, x2 - 10), random.randint(height_ // 5, height_ * 4 // 5))
    control_point2 = (random.randint(x1 + 10, x2 - 10), random.randint(height_ // 5, height_ * 4 // 5))

    # 计算并绘制贝塞尔曲线
    points = []
    for t in [i / 100.0 for i in range(101)]:
        points.append(_bezier_curve(t, (x1, y), control_point1, control_point2, (x2, y)))

    draw.line(points, fill=fill, width=width)


def draw_spine_line(draw, start, end, points=2, max_offset=10, **kwargs):
    """
    生成并画出一条处处可导的 B 样条曲线。

    参数：
    - draw: ImageDraw 对象，用于绘制。
    - start: 起始坐标 (x1, y1)。
    - end: 结束坐标 (x2, y2)
    - points: 中间随机点数，默认为10。
    - max_offset: 每个插值点的最大偏移量，默认为10。
    - kwargs: 传递给 line 方法的其他参数，例如 fill 和 width。
    """
    x_values = [start[0]]
    y_values = [start[1]]
    segs = points + 1

    # 在两个点之间生成更多随机点
    for i in range(points):
        t = (i + 1) / segs
        ix = start[0] + (end[0] - start[0]) * t
        iy = start[1] + (end[1] - start[1]) * t
        # 控制偏移量
        offset_x = random.gauss(0, max_offset)
        offset_y = random.gauss(0, max_offset)
        x_values.append(ix + offset_x)
        y_values.append(iy + offset_y)
    x_values.append(end[0])
    y_values.append(end[1])

    x_values = np.array(x_values)
    y_values = np.array(y_values)

    # 使用 B 样条生成平滑曲线
    t = np.linspace(0, 1, len(x_values))
    x_spline = make_interp_spline(t, x_values, k=3)
    y_spline = make_interp_spline(t, y_values, k=3)
    # 生成新的平滑点
    t_new = np.linspace(0, 1, 50)
    x_smooth = x_spline(t_new)
    y_smooth = y_spline(t_new)
    # 将结果转换为位图坐标
    smooth_points = list(zip(x_smooth, y_smooth))
    # 绘制平滑曲线
    draw.line(smooth_points, **kwargs)


def draw_spiral(draw, point1, point2, fill='black', width=10):
    # 螺旋参数
    center_x, center_y = (point1[0] + point2[0]) // 2, (point1[1] + point2[1]) // 2

    w, h = abs(point1[0] - point2[0]), abs(point1[1] - point2[1])

    radius_increment = 50  # 控制变径

    # 存储上一个点的坐标
    previous_x, previous_y = None, None

    wf = w / max(w, h)
    hf = h / max(w, h)

    # 绘制螺旋线
    for angle in range(1000, 300, -30):
        radian = math.radians(angle)
        radius = radius_increment * angle / 360
        x = center_x + int(radius * wf * math.cos(radian))
        y = center_y + int(radius * hf * math.sin(radian))
        # draw_spine_line(draw, (previous_x, previous_y), (x, y), points=2, max_offset=5, fill="black")
        if previous_x:
            draw.line((previous_x, previous_y, x, y), fill=fill, width=width)
        previous_x, previous_y = x, y


def parse_ocrml(ocrml):
    # xml_data = "康熙，是<ins>清朝</ins>第四位皇帝<del>爱新觉罗·玄烨的</del>年<rep>耗<sep/>号</rep>"
    # 支持以下几种ml标记
    # 康熙，是清朝第四位皇帝<del>爱新觉罗·玄烨的</del>年号 #删除，不跨行
    # 让读者更加<swp>地去<sep/>深入</swp>了 #交换，不跨行
    # 阅读中建立<ins>起</ins>自己的思想 #插入 换行
    # ，每个人<rep>忧<sep/>优</rep>点 #替换 换行
    # 每个人都有才<rep>能<sep/>华</rep> #替换 换行

    wrapped_xml = f"<root>{ocrml}</root>"
    root = ET.fromstring(wrapped_xml)
    results = []

    if root.text:
        results.append(Item(type="PlainText", text=[root.text]))
    for elem in root:
        if elem.tag == 'del':
            results.append(Item(type="DeleteText", text=[elem.text]))
        elif elem.tag == 'ins':
            results.append(Item(type="InsertText", text=[elem.text]))
        elif elem.tag == 'swp':
            results.append(Item(type="SwapText", text=[elem.text, elem[0].tail]))
        elif elem.tag == 'rep':
            results.append(Item(type="ReplaceText", text=[elem.text, elem[0].tail]))
        if elem.tail:
            results.append(Item(type="PlainText", text=[elem.tail]))

    return results


class Item(BaseModel):
    type: str = 'PlainText'
    text: list = []
    start: int = 0
    end: int = 0
    mid: int = 0
    sep: int = 0
    l: int = 0
    t: int = 0
    r: int = 0
    b: int = 0
    children: list = []


class PotFont:
    def __init__(self, fontpaths):
        self.chars = {}
        self.name = os.path.basename(fontpaths[0])
        self.tbl = str.maketrans("，！？；：（）％—〈〉", ",!?;:()%-<>")

        bottom_chars = ',。.、.…gypqj'
        top_chars = '\'\"“”‘’°²³'

        self.sizex = 0
        self.sizey = 0

        for fontpath in fontpaths:
            self._load_pot_file(fontpath)

        self.size = (self.sizex, self.sizey)

        sizey = self.size[1]

        for k, v in self.chars.items():
            if k in bottom_chars:
                v['y'] = (sizey - v['height']) - sizey // 5
            elif k in top_chars:
                v['y'] = sizey // 5
            else:
                v['y'] = (sizey - v['height']) // 2
            v['height'] += v['y']

    def _load_pot_file(self, fontpath):
        with open(fontpath, 'rb') as f:
            while True:
                # 读取样本大小
                sample_size_data = f.read(2)
                if not sample_size_data:
                    break
                sample_size = struct.unpack('H', sample_size_data)[0]
                tag = f.read(4)[:2][::-1].decode('gbk').strip("\x00")
                label = tag
                # print(label)
                strokes = []
                # 读取笔画数量
                stroke_num_data = f.read(2)
                stroke_num = struct.unpack('H', stroke_num_data)[0]
                # 样本的bbox
                min_x, min_y = 1e9, 1e9
                max_x, max_y = 0, 0

                for _ in range(stroke_num):
                    stroke = []
                    while True:
                        # 读取坐标 (x, y)
                        coords_data = f.read(4)
                        x, y = struct.unpack('hh', coords_data)

                        # 检查笔画结束标志
                        if x == -1 and y == 0:
                            break

                        if x > max_x:
                            max_x = x
                        if y > max_y:
                            max_y = y
                        if x < min_x:
                            min_x = x
                        if y < min_y:
                            min_y = y

                        stroke.append([int(x), int(y)])
                    # print(stroke)
                    strokes.append(stroke)

                # 跳过字符结束标志 (-1, -1)
                coords_data = f.read(4)

                x, y = struct.unpack('hh', coords_data)
                assert x == -1 and y == -1

                strokes_ = []
                for stroke in strokes:
                    stroke_ = []
                    for x, y in stroke:
                        x -= min_x
                        y -= min_y
                        stroke_.append((x, y))
                    strokes_.append(stroke_)

                width = max_x - min_x
                height = max_y - min_y
                # self.font_chars.append((strokes_, label, (0, 0, max_x - min_x + pad + pad, max_y - min_y + pad + pad)))
                if label == '。':
                    self.chars['°'] = {"strokes": strokes_, "x": 0, "y": 0, "width": width, "height": height}
                elif label == '.':
                    self.chars['·'] = {"strokes": strokes_, "x": 0, "y": 0, "width": width, "height": height}
                elif label == '2':
                    self.chars['²'] = {"strokes": strokes_, "x": 0, "y": 0, "width": width, "height": height}
                elif label == '3':
                    self.chars['³'] = {"strokes": strokes_, "x": 0, "y": 0, "width": width, "height": height}

                self.chars[label] = {"strokes": strokes_, "x": 0, "y": 0, "width": width, "height": height}

                self.sizex = width if width > self.sizex else self.sizex
                self.sizey = height if height > self.sizey else self.sizey

    def _draw_strokes(self, draw, pack, x, y, color, width):
        strokes = pack['strokes']
        offx = pack['x']
        offy = pack['y']
        w = pack['width']
        h = pack['height']
        ny = 0
        nx = 0
        ny += 0  # random.randint(-1, 1) * h // 8
        # 绘单个字

        for j, stroke in enumerate(strokes):
            if len(stroke) > 1:
                stroke_ = []
                for x_, y_ in stroke:
                    stroke_.append((x + offx + x_ + nx, y_ + y + offy + ny))
                if draw:
                    draw.line(stroke_, fill=color, width=width)
            elif len(stroke) == 1:
                x_, y_ = stroke[0]
                if draw:
                    draw.point((x_ + x + offx + nx, y_ + y + offy + ny), fill=color)
        return w

    def text(self, draw, text, x, y, color, spacing=20, width=10, random_offset=0.0, random_spacing=0.0):
        ox = 0
        text = text.translate(self.tbl)
        try:
            ml = parse_ocrml(text)
        except:
            ml = [Item(type="PlainText", text=[text])]
        min_y = y

        for item in ml:
            text = item.text

            if item.type == 'InsertText':
                # 需要叠加一行字
                text = ""
                item.start = ox

            elif item.type in ['PlainText', 'DeleteText']:
                text = item.text[0]
            elif item.type == 'SwapText':
                text = item.text[0] + item.text[1]
                item.sep = len(item.text[0])

            elif item.type == 'ReplaceText':
                text = item.text[0]

            item.l = ox
            item.t = y
            for i, char in enumerate(text):
                ox_ = ox
                if char in self.chars:
                    pack = self.chars[char]

                    if random_offset > 0:
                        random_offset_y = self.size[1] * random.uniform(-random_offset, random_offset)
                    else:
                        random_offset_y = 0
                    w = self._draw_strokes(draw, pack, x + ox, y + random_offset_y, color, width)

                    if random_spacing > 0:
                        random_spacing = spacing * random.uniform(-random_spacing, random_spacing)
                    else:
                        random_spacing = 0
                    ox += w + spacing + random_spacing

                elif char == ' ':
                    ox += self.size[0] // 2
                else:
                    raise ValueError('Lost char stroke', char)

                if item.type == 'DeleteText':
                    if i == 0:
                        item.start = ox_
                    if i == len(text) - 1:
                        item.end = ox
                elif item.type == 'SwapText':
                    if i == 0:
                        item.start = ox_
                    if i == len(text) - 1:
                        item.end = ox
                    if i == item.sep:
                        item.mid = ox_

                elif item.type == 'ReplaceText':
                    if i == 0:
                        item.start = ox_
                    if i == len(text) - 1:
                        item.end = ox
            item.r = ox
            item.b = y + self.size[1]
            # if draw:
            #    draw.rectangle((x, y, x + ox, y + self.size[1]), outline=(0, 0, 0))
            ioy = 0
            iox = 0

            if item.type == 'InsertText':
                # 计算文本块实际大小
                li, ti, ri, bi, _ = self.text(None, item.text[0], item.start, y, color, spacing, width)
                ioy = (bi - ti) * 6 // 10
                iox = (ri - li) // 2

            if item.type == 'ReplaceText':
                # 计算文本块实际大小
                li, ti, ri, bi, _ = self.text(None, item.text[1], item.start, y, color, spacing, width)
                ioy = (bi - ti) * 6 // 10
                iox = (ri - li) // 2

            if y - ioy < min_y:
                min_y = y - ioy

            if draw:
                if item.type == 'InsertText':
                    l, t, r, b, child = self.text(draw, item.text[0], item.start - iox, y - ioy, color, spacing, width)
                    self._draw_insert_item(draw, item, x, y, int(iox * 0.7), color=color, width=width)
                    item.children.append(child)
                elif item.type == 'ReplaceText':
                    l, t, r, b, child = self.text(draw, item.text[1], (item.start + item.end) // 2 - iox, y - ioy, color, spacing, width)
                    self._draw_delete_item(draw, item, x, y, color, width=width)
                    item.children.append(child)
                elif item.type == 'DeleteText':
                    self._draw_delete_item(draw, item, x, y, color, width=width)
                elif item.type == 'SwapText':
                    self._draw_swap_item(draw, item, x, y, color, width=width)

        return x, min_y, x + ox, y + self.size[1], ml

    def _draw_insert_item(self, draw, item, x, y, half_width, color, width=10):
        lines = [((item.start - half_width, y + self.size[1] * 3 // 24), (x + item.start, y + self.size[1] * 8 // 24)),
                 ((item.start + half_width, y + self.size[1] * 3 // 24), (x + item.start, y + self.size[1] * 8 // 24))]
        for line in lines:
            draw_spine_line(draw, line[0], line[1], fill=color, width=width)

    def _draw_delete_item(self, draw, item, x, y, color, width=10):
        # seed = np.random.randint(0, 100)
        func = random.choice([self._draw_delete_item_style_default,
                              self._draw_delete_item_style_1,
                              self._draw_delete_item_style_2,
                              self._draw_delete_item_style_3,
                              self._draw_delete_item_style_4
                              ])
        func(draw, item, x, y, color, width)

    def _draw_delete_item_style_default(self, draw, item, x, y, color, width=10):
        if item.end > item.start:
            for k in range(8, 18, 2):
                draw_spine_line(draw, (x + item.start, y + self.size[1] * k // 24), (x + item.end, y + self.size[1] * k // 24), fill=color,
                                width=width)

    def _draw_delete_item_style_1(self, draw, item, x, y, color, width=10):
        # 3型删除线2个>叠加
        if item.end > item.start:
            lines = []

            for k in range(3, 7, 2):
                lines.append(((x + item.start, y + self.size[1] * k // 10), (x + item.end, y + self.size[1] * (k + 1) // 10)))
                lines.append(((x + item.start, y + self.size[1] * (k + 2) // 10), (x + item.end, y + self.size[1] * (k + 1) // 10)))

            for line in lines:
                draw_spine_line(draw, line[0], line[1], fill=color, width=width)

    def _draw_delete_item_style_2(self, draw, item, x, y, color, width=10):
        """z型删除线"""
        if item.end > item.start:
            lines = []
            k = 0
            for k in range(3, 7, 2):
                lines.append(((x + item.start, y + self.size[1] * k // 10), (x + item.end, y + self.size[1] * k // 10)))
                lines.append(((x + item.start, y + self.size[1] * (k + 2) // 10), (x + item.end, y + self.size[1] * k // 10)))

            lines.append(((x + item.start, y + self.size[1] * 7 // 10), (x + item.end, y + self.size[1] * 7 // 10)))

            for line in lines:
                draw_spine_line(draw, line[0], line[1], fill=color, width=width)

    def _draw_delete_item_style_3(self, draw, item, x, y, color, width=10):
        """x型删除线"""
        if item.end > item.start:
            lines = []
            for k in range(3, 7, 2):
                lines.append(((x + item.start, y + self.size[1] * k // 10), (x + item.end, y + self.size[1] * (k + 2) // 10)))
                lines.append(((x + item.start, y + self.size[1] * (k + 2) // 10), (x + item.end, y + self.size[1] * k // 10)))

            for line in lines:
                draw_spine_line(draw, line[0], line[1], fill=color, width=width)

    def _draw_delete_item_style_4(self, draw, item, x, y, color, width=10):
        if len(item.text[0]) == 1:
            draw_spiral(draw, (item.start + x, y + self.size[1] * 3 // 10), (item.end + x, y + self.size[1] * 7 / 10), fill=color, width=width)
        return self._draw_delete_item_style_default(draw, item, x, y, color, width)

    def _draw_swap_item(self, draw, item, x, y, color, width=10):
        if item.end > item.start:
            # z
            lines = [((x + item.start, y + self.size[1] * 4 // 24), (x + item.mid, y + self.size[1] * 4 // 24)),
                     ((x + item.mid, y + self.size[1] * 4 // 24), (x + item.mid, y + self.size[1] * 20 // 24)),
                     ((x + item.mid, y + self.size[1] * 20 // 24), (x + item.end, y + self.size[1] * 20 // 24)),
                     ]
            for line in lines:
                draw_spine_line(draw, line[0], line[1], fill=color, width=width)

    def _draw_icon(self, img_ref, icon, x, y):
        icon_width, icon_height = icon.size
        x -= icon_width // 2
        y -= icon_height // 2
        background_region = img_ref.crop((x, y, x + icon_width, y + icon_height)).convert('RGBA')
        background_region.paste(icon, (0, 0), icon)
        img_ref.paste(background_region.convert('RGB'), (x, y))

    def render(self, text, size=80, spacing=20, width=10, margin_h=50, margin_v=50, color=(0, 0, 0), bgcolor=(255, 255, 255)):
        # 测量大小
        l, t, r, b, _ = self.text(None, text, margin_h, margin_v, color, spacing, width)

        # image = Image.new('RGB', (r + margin_h, b + margin_v - t), color=bgcolor)
        image = Image.new('RGBA', (r + margin_h, b + margin_v - t))
        draw = ImageDraw.Draw(image)

        l, t, r, b, items = self.text(draw, text, l, margin_v - t, color, spacing, width)

        image = image.crop((l - margin_h, t - 0, r + margin_h, b))

        if "<ins>" in text or "<rep>" in text:
            size = size * 2
        else:
            size = size * 1

        img_resized = resize_image(image, max_height=size)
        return img_resized, items, (l - margin_h, t - 0, image.size, img_resized.size)


def repr_items(items):
    texts = []
    for item in items:
        if item.type == "PlainText":
            texts.append(item.text[0])
        elif item.type == "InsertText":
            texts.append("<ins>" + item.text[0] + "</ins>")
        elif item.type == "DeleteText":
            texts.append("<del>" + item.text[0] + "</del>")
        elif item.type == "SwapText":
            texts.append("<swp>" + item.text[0] + "<sep/>" + item.text[1] + "</swp>")
        elif item.type == "ReplaceText":
            texts.append("<rep>" + item.text[0] + "<sep/>" + item.text[1] + "</rep>")
        else:
            pass

    return "".join(texts)


cached_text = "语文"


def get_random_substring(s, n):
    if len(s) <= n:
        return s
    max_start = len(s) - n
    start = random.randint(0, max_start)
    length = random.randint(1, min(n, len(s) - start))
    end = start + length
    return s[start:end]


def random_split(text, count=4):
    global cached_text
    if count <= 0 or len(text) == 0:
        return []

    # 确保不分得比字符数还多
    count = min(count, len(text))

    # 随机选择分割点，确保末尾有一个分割点
    split_points = sorted(random.sample(range(1, len(text)), count - 1))

    # 根据分割点切割字符串
    parts = []
    prev = 0
    for i, point in enumerate(split_points):
        if i == 0:
            parts.append(Item(type="PlainText", text=[text[prev:point]]))
        else:
            segtext = text[prev:point]
            candidates = [Item(type="PlainText", text=[segtext]), Item(type="PlainText", text=[segtext]),
                          Item(type="DeleteText", text=[segtext]), Item(type="DeleteText", text=[segtext])]
            lensg = len(segtext)
            if lensg < 4:
                candidates.append(Item(type="InsertText", text=[segtext]))
            else:
                candidates.append(Item(type="SwapText", text=[segtext[:lensg // 2], segtext[lensg // 2:]]))

                replen = random.randint(lensg - 3, lensg - 1)
                candidates.append(Item(type="ReplaceText", text=[segtext[:replen], get_random_substring(cached_text, replen)]))

            item = random.choice(candidates)
            parts.append(item)

        prev = point

    parts.append(Item(type="PlainText", text=[text[prev:]]))

    cached_text = text

    return parts


def items_to_json(items):
    js = []
    for item in items:
        js.append(item.json(exclude={"start", "mid", "end", "sep"}))
    return js


def main():
    basis = []
    advs = []

    for fontpath in sorted(glob.glob("pots/*.pot")):
        name = int(os.path.basename(fontpath)[:-4])
        if name < 500 or name >= 1000:
            basis.append(fontpath)
        else:
            advs.append(fontpath)
    pofs = []

    for i, base in enumerate(basis):
        print('loading font...', i, base, advs[i % len(advs)])
        pof = PotFont([base, advs[i % len(advs)]])
        pofs.append(pof)
        if i > 100:
            break

    text = [line.strip() for line in open("longsent.txt", encoding='utf-8')]

    # 康熙，是清朝第四位皇帝<del>爱新觉罗·玄烨的</del>年号 #删除，不跨行
    # 让读者更加<swp>地去<sep/>深入</swp>了 #交换，不跨行
    # 阅读中建立<ins>起</ins>自己的思想 #插入 换行
    # ，每个人<rep>忧<sep/>优</rep>点 #替换 换行
    # 每个人都有才<rep>能<sep/>华</rep> #替换 换行

    # text = ["康熙，是清朝<del>第四位</del>皇帝<swp>玄烨·<sep/>爱新觉罗</swp>的年号，康者<ins>安宁也</ins>，熙兴<rep>剩<sep/>盛</rep>也，关于<del>清朝</del>康熙<swp>帝<sep/>皇</swp>的内容"]
    # text = ["让读者更加<swp>地去<sep/>深入</swp>了这里不<ins>知道</ins>要<del>怎么改</del>了"]
    # text = ["让读者更加<swp>地去<sep/>深入</swp>了。这里不知道要<del>怎么改</del>了3cm²个"]

    # items = [Item(type="PlainText", text=["康熙，是清朝"]),
    #          Item(type="DeleteText", text=["第四位"]),
    #          Item(type="PlainText", text=["皇帝"]),
    #          Item(type="SwapText", text=["玄烨·", "爱新觉罗"]),
    #          Item(type="PlainText", text=["的年号，康者"]),
    #          Item(type="InsertText", text=["安宁也"]),
    #          Item(type="PlainText", text=["，熙兴"]),
    #          Item(type="ReplaceText", text=["剩", "盛"]),
    #          Item(type="PlainText", text=["也，关于"]),
    #          Item(type="DeleteText", text=["清朝"]),
    #          Item(type="PlainText", text=["康熙"]),
    #          Item(type="SwapText", text=["帝", "皇"]),
    #          Item(type="PlainText", text=["的内容"]),
    #          ]

    # text = [repr_items(random_split(text))]

    lbf = open(f"label.txt", "w", encoding='utf-8')
    lbfjs = jsonlines.open("label.json", "w")
    m = 0
    for i, t_ in enumerate(text):
        try:
            t = repr_items(random_split(t_))
            # t = t_
            print(t)
            spacing = random.randint(-10, 100)
            width = random.randint(15, 25)
            color = random.choice(COLOR_TABLE)
            size = 64
            image, items, matrix = pofs[i % len(pofs)].render(t, size=size, spacing=spacing, width=width, color=color, bgcolor=(255, 255, 255))
            image = compact(image, padding=random.randint(0, 10))
            if image.size[0] <= 1280:
                fpath = f"images/{m:08d}.png"
                image.save(fpath)
                lbf.write(f"{fpath} {t}\n")
                jsl = {"image": fpath, "label": t, "items": items_to_json(items), "matrix": matrix}
                lbfjs.write(jsl)
                m += 1
        except Exception as e:
            print(e)

def init_pots(pots_path="pots/*.pot"):
    basis = []
    advs = []
    for fontpath in glob.glob(pots_path):
        name = int(os.path.basename(fontpath)[:-4])
        if name < 500 or name >= 1000:
            basis.append(fontpath)
        else:
            advs.append(fontpath)
    pofs = []
    for i, base in enumerate(track(basis, description="Init pots")):
        pof = PotFont([base, advs[i % len(advs)]])
        pofs.append(pof)
        if i > 10:
            break
    return pofs

def demo(pofs, text, output_dir):
        m = 0
        for i, t_ in track(enumerate(text), description=f"Gen Data"):
            try:
                t = t_
                spacing = random.randint(-10, 100)
                width = random.randint(5, 12)
                color = random.choice(COLOR_TABLE)
                size = random.randint(64, 80)
                image, items, matrix = random.choice(pofs).render(t, size=size, spacing=spacing, width=width, color=color,
                                                                  bgcolor=(255, 255, 255))
                image = compact(image, padding=random.randint(0, 10))
                if image.size[0] <= 1280:
                    fpath = os.path.join(output_dir, f"{t}.png")
                    image.save(fpath)

                    m += 1
            except Exception as e:
                print(e)

def formula_render(pofs, text, width, color, size, spacing=2):
    image, _, _ = random.choice(pofs).render(text, size=size, spacing=spacing, width=width, color=color,
                                                      bgcolor=(255, 255, 255, 0))
    image = compact(image, padding=1)
    return image


# 使用示例
if __name__ == '__main__':
    pofs = init_pots()
    # text = []
    # output_dir = r"E:\dataset_line\dataset\idname_dataset\student_name_chen"
    # names = []
    # with open("english_first_names.txt", "r", encoding="utf-8") as f:
    #     for line in f.readlines():
    #         names.append(line.strip())
    # name_set = set()
    # import json

    # with open("real_names.txt", "w", encoding="utf-8") as f:
    #     for item in os.listdir(r"E:\dataset_line\dataset\idname_dataset\idname_real\images"):
    #         if item.endswith("json"):
    #             name_set.add(item.split("_")[0])
    #     with open(r"E:\dataset_line\dataset\idname_dataset\0801\images\file_mapping.jsonl", 'r', encoding='utf-8') as f1:
    #         for line in f1:
    #             data = json.loads(line)
    #             t_path = data["original_path"]
    #             name = t_path.split("/")[-2]
    #             name_set.add(name)
    #     with open(r"E:\dataset_line\dataset\idname_dataset\0731\images\file_mapping.jsonl", 'r', encoding='utf-8') as f1:
    #         for line in f1:
    #             data = json.loads(line)
    #             t_path = data["original_path"]
    #             name = t_path.split("/")[-2]
    #             name_set.add(name)
    #     for item in name_set:
    #         f.write(f"{item}\n")

                # text.append(item.split("_")[0])
    #         if random.choice([True, False]):
    #             ch_tex = f"姓名{item.split('_')[0]}"
    #         else:
    #             ch_tex = f"{item.split('_')[0]}"
    #         en_tex = random.choice(names)
    #         if random.choice([True, True, True, False]):
    #             en_tex = en_tex
    #         else:
    #             if random.choice([True, False]):
    #                 en_tex = en_tex.upper()
    #             else:
    #                 en_tex = en_tex.lower()
    #         name_list = [ch_tex, en_tex]
    #         random.shuffle(name_list)
    #         if random.choice([True, False]):
    #             tt = "".join(name_list)
    #         else:
    #             tt = " ".join(name_list)
    #         text.append(tt)

    # output_dir = r"E:\dataset_line\dataset\idname_dataset\student_id1"
    # for i in range(2000):
    #     len_id = random.choice([4, 5 , 7 , 8, 9, 10])
    #     remaining_digits = [random.randint(0, 9) for _ in range(len_id)]
    #
    #     # 组合成完整的学号字符串
    #     student_id = ''.join(map(str, remaining_digits))
    #     text.append(f"{student_id}")
    output_dir = "images"
    text = ["2xy"]

    os.makedirs(output_dir, exist_ok=True)
    demo(pofs, text, output_dir)
    # random_ml()
