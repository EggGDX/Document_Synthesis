from PIL import Image, ImageDraw, ImageFont
import albumentations as A
from tqdm import tqdm
import jsonlines
import json
import re
import os
from utils.hwdb import *
from utils.gen_bm import BaseBmGenerator
from utils.util import *

from base_generator import BaseGenerator


def scale_image_keep_ratio_pil(img, target_width, target_height):
    """
    使用PIL库按比例缩放图像，确保不超过目标尺寸
    """
    w, h = img.size
    ratio = min(target_width / w, target_height / h)

    # 确保不放大图像（可选）
    ratio = min(ratio, 1.3)

    # 计算新尺寸并确保为整数
    new_w = int(w * ratio)
    new_h = int(h * ratio)

    return img.resize((new_w, new_h), Image.Resampling.LANCZOS), ratio

def split_text_with_math(text):
    """
    将文本拆分为单个字符列表，连续的字母、数字或数学符号会被合并为一个元素
    
    参数:
        text: 输入的文本行（字符串）
    
    返回:
        list: 拆分后的列表，单个中文字符或连续的字母/数字/数学符号作为元素
    """
    # 正则表达式模式：匹配连续的字母、数字、数学符号（+ - * / = < > ( ) [ ] { } . , % 等）
    # 或单个非上述类型的字符（主要是中文字符）
    pattern = r'[a-zA-Z0-9\+\-\*\/\=\<\>\(\)\[\]\{\}\.%]+|.'
    # 注意：可根据需要扩展数学符号集合（如添加 √ ∫ ∑ 等）
    
    # 查找所有匹配项
    result = re.findall(pattern, text)
    
    # 过滤空字符串（避免因特殊字符导致的空匹配）
    return [item for item in result if item.strip()]

def generate_page(rows=20, cols=20, cell_height=90, line_spacing=5,
                    line_thickness=1, margin=10, line_color=(0, 0, 0)):
    # 每个格子的宽度与高度保持一致（正方形格子）
    cell_width = cell_height

    # 计算图片宽度
    width = cols * cell_width + 2 * margin

    # 计算图片高度：首行上线 + 所有格子高度 + 所有行距 + 末行下线 + 2×边距
    height = margin + line_thickness + rows * cell_height + (rows - 1) * line_spacing + line_thickness + margin

    # 创建空白图片
    image = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    current_y = margin + line_thickness
    coords = []
    mode = 0

    if random.uniform(0, 1) < 0.5:
        mode = 0
        for i in range(rows):
            draw.line([(margin, current_y), (width - margin, current_y)],
                        fill=line_color, width=line_thickness)
            draw.line([(margin, current_y+cell_height), (width - margin, current_y+cell_height)],
                        fill=line_color, width=line_thickness)
            for j in range(cols + 1):
                x = margin + j * cell_width
                draw.line([(x, current_y), (x, current_y+cell_height)],
                            fill=line_color, width=line_thickness)
                if j < cols:
                    coords.append((x, current_y, x+cell_width, current_y+cell_height))
            current_y = current_y + cell_height + line_spacing
    else:
        mode = 1
        for i in range(rows):
            if random.uniform(0, 1) < 0.5:
                draw.line([(margin, current_y), (width - margin, current_y)],
                            fill=line_color, width=line_thickness)
            draw.line([(margin, current_y+cell_height), (width - margin, current_y+cell_height)],
                        fill=line_color, width=line_thickness)
            for j in range(cols + 1):
                x = margin + j * cell_width
                if j < cols:
                    coords.append((x, current_y, x+cell_width, current_y+cell_height))
            current_y = current_y + cell_height + line_spacing
    return image, coords, mode

def rend_text(pofs, image, texts, coords, text_size):
    """
    在坐标列表中随机跳过部分位置粘贴文本图片
    
    参数:
        texts: 待粘贴的文本列表
        coords: 坐标列表，每个元素为(x_min, y_min, x_max, y_max)格式的矩形框
    """
    text_record = []
    # 计算最多可跳过的数量（坐标比文本多的部分）
    max_skip = len(coords) - len(texts)
    if max_skip < 0:
        # 若文本数量多于坐标，截断文本（或根据需求处理）
        texts = texts[:len(coords)]
        max_skip = 0
    
    skip_count = 0  # 已跳过的数量
    text_idx = 0    # 当前处理的文本索引
    
    # 遍历所有坐标
    for coord in coords:
        # 如果文本已用完，剩余坐标全部跳过
        if text_idx >= len(texts):
            break
        
        x_min, y_min, x_max, y_max = coord  # 解析坐标
        
        # 随机决定是否跳过当前坐标（不超过最大可跳过数量）
        if random.uniform(0, 1) < 0.5 and skip_count < max_skip:
            skip_count += 1
            continue  # 跳过当前坐标
        
        # 渲染文本为图片
        text = texts[text_idx]
        
        text_image = formula_render(
            pofs, 
            text, 
            10,  # 字体大小（假设参数）
            (0, 0, 0),  # 字体颜色
            text_size   # 其他参数（假设）
        )
        if text in [",", "。", ";", ";", "，", ".", "、"]:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y = paste_image_centered(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (x_min, y_max-15, x_max, y_max)  # 坐标矩形框
            )
            paste_x = min(image.width, paste_x)
            text_record.append((text, paste_x, paste_y))
        elif text in ["”", "“", "\""]:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y = paste_image_centered(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (x_min, y_min, x_max, y_min+text_image.height)  # 坐标矩形框
            )
            paste_x = min(image.width, paste_x)
            text_record.append((text, paste_x, paste_y))
        else:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y = paste_image_centered(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (x_min, y_min, x_max, y_max)  # 坐标矩形框
            )
            paste_x = min(image.width, paste_x)
            text_record.append((text, paste_x, paste_y))
        
        text_idx += 1  # 处理下一个文本
    return text_record

def paste_image_centered_(target_image, overlay_image, position_rect, offset=8):
    """
    将叠加图像居中粘贴到目标位置

    参数:
    target_image: 目标图像(PIL Image对象)
    overlay_image: 叠加图像(PIL Image对象，带透明通道)
    position_rect: 目标位置矩形(x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = position_rect
    rect_width = x2 - x1
    rect_height = y2 - y1

    # 按矩形高度缩放叠加图像
    scaled_overlay, ratio = scale_image_keep_ratio_pil(overlay_image, int(rect_width), int(rect_height))
    # scaled_overlay = overlay_image

    # 计算居中位置
    overlay_width, overlay_height = scaled_overlay.size
    paste_x = int(x1 + (rect_width - overlay_width) / 2)
    paste_y = int(y1 + (rect_height - overlay_height) / 2)

    paste_x += random.randint(-offset, offset)
    paste_y += random.randint(-offset, offset)

    # 计算粘贴后图像的中心坐标
    center_x = paste_x + overlay_width // 2  # 左上角x + 宽度的一半
    center_y = paste_y + overlay_height // 2  # 左上角y + 高度的一半

    # 粘贴图像（处理透明通道）
    target_image.paste(scaled_overlay, (paste_x, paste_y), scaled_overlay)
    return center_x, center_y, paste_x + overlay_width, paste_y + overlay_height

def rend_text_v2(pofs, image, texts, coords, text_size):
    """
    在坐标列表中随机跳过部分位置粘贴文本图片
    
    参数:
        texts: 待粘贴的文本列表
        coords: 坐标列表，每个元素为(x_min, y_min, x_max, y_max)格式的矩形框
    """
    text_record = []
    # 计算最多可跳过的数量（坐标比文本多的部分）
    max_skip = len(coords) - len(texts)
    if max_skip < 0:
        # 若文本数量多于坐标，截断文本（或根据需求处理）
        texts = texts[:len(coords)]
        max_skip = 0
    
    skip_count = 0  # 已跳过的数量
    text_idx = 0    # 当前处理的文本索引
    paste_coords = []

    pre_x, _, _, _ = coords[0]    
    # 遍历所有坐标
    for coord in coords:
        # 如果文本已用完，剩余坐标全部跳过
        if text_idx >= len(texts):
            break
        
        x_min, y_min, x_max, y_max = coord  # 解析坐标
        
        # 随机决定是否跳过当前坐标（不超过最大可跳过数量）
        if random.uniform(0, 1) < 0.5 and skip_count < max_skip:
            pre_x = x_max
            skip_count += 1
            continue  # 跳过当前坐标
        
        # 渲染文本为图片
        text = texts[text_idx]
        
        text_image = formula_render(
            pofs, 
            text, 
            10,  # 字体大小（假设参数）
            (0, 0, 0),  # 字体颜色
            text_size   # 其他参数（假设）
        )

        if text in [",", "。", ";", ";", "，", ".", "、"]:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y, paste_x2, paste_y2 = paste_image_centered_(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (pre_x, y_max-15, pre_x+text_image.width, y_max),
                0
            )
            pre_x = min(image.width, paste_x2 + 5)
        elif text in ["”", "“", "\""]:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y, paste_x2, paste_y2 = paste_image_centered_(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (pre_x, y_min, pre_x+text_image.width, y_min+text_image.height),
                0
            )
            pre_x = min(image.width, paste_x2 + 5)
        else:
            # 居中粘贴到当前坐标的矩形框内
            paste_x, paste_y, paste_x2, paste_y2 = paste_image_centered_(
                image,  # 目标图像（假设是类的属性）
                text_image, 
                (pre_x, y_min, pre_x+text_image.width, y_max)  # 坐标矩形框
            )
            pre_x = min(image.width, paste_x2)
        
        paste_x = min(image.width, paste_x)
        text_record.append((text, paste_x, paste_y))
        
        text_idx += 1  # 处理下一个文本
    return text_record

def draw_rect_center(img, center_x, center_y, color=(255, 0, 0), radius=3, thickness=-1):
    """
    绘制矩形框的中心点（用圆点标记）
    
    参数:
        img: 目标图像
        new_rect: 矩形框坐标 (x_min, y_min, x_max, y_max)
        color: 圆点颜色，默认红色 (255,0,0)
        radius: 圆点半径，默认3像素
        thickness: 填充方式，-1表示实心
    """
    cv2.circle(img, (center_x, center_y), radius, color, thickness)


class CoordOCRBmGenerator(BaseBmGenerator):
    def custom_inv_image(self, bmdir, img, text_record):
        bmlist = os.listdir(bmdir)
        bmname = random.choice(bmlist)

        new_img, dx, dy = self._inv(img, f'{bmdir}/{bmname}')

        post_coords = []
        for coord in text_record:
            text, center_x, center_y  = coord
            center_x, center_y = min(center_x, dx.shape[1]-1), min(center_y, dx.shape[0]-1)
            post_coord = (text, int(center_x+ dx[center_y, center_x]), 
                        int(center_y + dy[center_y, center_x]))
            post_coords.append(post_coord)
        
        return new_img, post_coords

class CoordOCRGenerator(BaseGenerator):
    def __init__(self, bm_dir, bm_model_path="./asset/checkpoints/test_V1.5/model.onnx"):
        '''
        bm_dir: 扭曲bm文件夹路径
        bm_model_path： 扭曲预测模型
        '''
        super().__init__(bm_dir, bm_model_path)
        print(len(os.listdir(self.bm_dir)))
        self.bm_generator = CoordOCRBmGenerator(bm_model_path)
        self.transform = A.Compose([
            A.ColorJitter(p=1)
        ])

    def custom_apply_transform(self, image, text_record, visual_coord=False):
        img = pil2cv(image)
        labels = []
        
        img, new_text_record = self.bm_generator.custom_inv_image(self.bm_dir, img, text_record)
        
        for new_rect in new_text_record:
            text, center_x, center_y = new_rect
            if visual_coord:
                draw_rect_center(img, center_x, center_y, color=(0, 0, 255), radius=3)
            labels.append(f"{text}‹{center_x},{center_y}›")

        img = self.transform(image=img)["image"]

        pil_image = cv2pil(img)

        label = "".join(labels)
        return pil_image, label


if __name__ == '__main__':
    pofs = init_pots("./asset/pots/*.pot")
    generate = CoordOCRGenerator("./asset/bm_amend_v2", "./asset/checkpoints/test_V1.5/model.onnx")
    # 生成扭曲bm文件
    generate.gen_bm("./asset/template_v2")

    data_jsonl = "./asset/data.jsonl"
    with jsonlines.open(data_jsonl, "r") as reader:
        total_lines = sum(1 for _ in reader)  # 计算总行数

    version =  "coord_ocr_v3"
    out_dir = f"./dataset/{version}"
    out_images = f"{out_dir}/image"
    train_label = f"{out_dir}/train.jsonl"
    val_label = f"{out_dir}/val.jsonl"
    os.makedirs(out_images, exist_ok=True)

    data_nums = 5500
    split_idx = 5000

    


    data_nums = min(data_nums, total_lines)
    with jsonlines.open(val_label, "w") as wv:
        with jsonlines.open(train_label, "w") as wt:
            with jsonlines.open(data_jsonl, "r") as f:
                for idx, info in enumerate(tqdm(f, total=data_nums, desc="processing...")):
                    text_format_infos = [
                        {
                        "cell_height": 40,
                        "max_text_len": 32,
                        "text_size":random.randint(48, 80)
                        },
                        {
                        "cell_height": 80,
                        "max_text_len": 16,
                        "text_size":random.randint(80, 120)
                        },
                        {
                        "cell_height": 128,
                        "max_text_len": 10,
                        "text_size":random.randint(130, 160)
                        }
                        
                    ]
                    image_name = info["file_name"]
                    texts = info["tex"]
                    texts = split_text_with_math(texts)
                    text_format_info = random.choice(text_format_infos)
                    if len(texts) > text_format_info["max_text_len"]:
                        texts = texts[0:text_format_info["max_text_len"]]
                    len_text = len(texts) + random.randint(0, text_format_info["max_text_len"] - len(texts))
                    original_image, original_coords, mode = generate_page(rows=1, cols=len_text, cell_height=text_format_info["cell_height"])
                    try:
                        if mode == 0:
                            text_record = rend_text(pofs, original_image, texts, original_coords, text_format_info["text_size"])
                        else:
                            text_record = rend_text_v2(pofs, original_image, texts, original_coords, text_format_info["text_size"])
                    except ValueError as e:
                        print(e)
                        continue
                    original_image, label = generate.custom_apply_transform(original_image, text_record, visual_coord=False)
                    original_image.save(os.path.join(out_images, f"{version}_{idx}.jpg"))
                    label_info = {"image": f"{version}_{idx}.jpg", "label": label}
                    
                    if idx < split_idx:
                        wt.write(label_info)
                    if split_idx <= idx <= data_nums:
                        wv.write(label_info)
                    if idx >= data_nums:
                        break



