from PIL import Image, ImageDraw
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
    pattern = r'[a-zA-Z0-9\+\-\*\/\=\<\>\(\)\[\]\{\}\.,%]+|.'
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
    return image, coords

def rend_text(pofs, image, texts, coords):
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
            48   # 其他参数（假设）
        )
        
        # 居中粘贴到当前坐标的矩形框内
        paste_x, paste_y = paste_image_centered(
            image,  # 目标图像（假设是类的属性）
            text_image, 
            (x_min, y_min, x_max, y_max)  # 坐标矩形框
        )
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
    generate = CoordOCRGenerator("./asset/bm_amend", "./asset/checkpoints/test_V1.5/model.onnx")
    # 生成扭曲bm文件
    # generate.gen_bm("./asset/template")

    data_jsonl = "./asset/data.jsonl"
    with jsonlines.open(data_jsonl, "r") as reader:
        total_lines = sum(1 for _ in reader)  # 计算总行数

    version =  "coord_ocr_v2"
    out_dir = f"./dataset/{version}"
    out_images = f"{out_dir}/image"
    train_label = f"{out_dir}/train.jsonl"
    val_label = f"{out_dir}/val.jsonl"
    os.makedirs(out_images, exist_ok=True)
    data_nums = 100
    split_idx = 90


    data_nums = min(data_nums, total_lines)
    with jsonlines.open(val_label, "w") as wv:
        with jsonlines.open(train_label, "w") as wt:
            with jsonlines.open(data_jsonl, "r") as f:
                for idx, info in enumerate(tqdm(f, total=data_nums, desc="processing...")):
                    image_name = info["file_name"]
                    texts = info["tex"]
                    texts = split_text_with_math(texts)
                    if len(texts) > 32:
                        texts = texts[0:32]
                    len_text = len(texts) + random.randint(0, 32 - len(texts))
                    original_image, original_coords = generate_page(rows=1, cols=len_text, cell_height=40)
                    try:
                        text_record = rend_text(pofs, original_image, texts, original_coords)
                    except ValueError as e:
                        print(e)
                        continue
                    original_image, label = generate.custom_apply_transform(original_image, text_record, visual_coord=True)
                    original_image.save(os.path.join(out_images, f"{version}_{idx}.jpg"))
                    label_info = {"image": f"{version}_{idx}.jpg", "label": label}
                    
                    if idx < split_idx:
                        wt.write(label_info)
                    if split_idx <= idx <= data_nums:
                        wv.write(label_info)
                    if idx >= data_nums:
                        break



