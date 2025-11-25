from PIL import Image, ImageDraw
import jsonlines
import re
import os


def draw_points_on_image(image, coord_string):
    """
    在PIL图片上根据坐标字符串绘制圆点

    Args:
        image: PIL Image对象
        coord_string: 包含坐标的字符串

    Returns:
        PIL Image对象 with points drawn
    """
    # 创建绘图对象
    draw = ImageDraw.Draw(image)

    # 使用正则表达式提取所有坐标
    # 匹配格式：‹x,y› 或 ‹x,y›文字
    pattern = r'‹(\d+),(\d+)›'
    matches = re.findall(pattern, coord_string)

    # 绘制每个点
    for x_str, y_str in matches:
        x = int(x_str)
        y = int(y_str)

        # 绘制圆点（红色，半径3像素）
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill='red', outline='red')

        # 可选：在点旁边添加小十字标记更明显
        #draw.line([x - 5, y, x + 5, y], fill='blue', width=1)
        #draw.line([x, y - 5, x, y + 5], fill='blue', width=1)

    return image


if __name__ == '__main__':
    base_dir = "./dataset/coord_ocr_v2"
    out_dir = f"{base_dir}/visual"
    input_dir = f"{base_dir}/image"
    input_jsonl = f"{base_dir}/train.jsonl"
    os.makedirs(out_dir, exist_ok=True)
    with jsonlines.open(input_jsonl, "r") as f:
        for info in f:
            image_path = os.path.join(input_dir, info["image"])
            image = Image.open(image_path)
            label = info["label"]
            image = draw_points_on_image(image, label)
            image.save(os.path.join(out_dir, os.path.basename(image_path)))