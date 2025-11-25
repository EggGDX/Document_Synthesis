from PIL import Image
import numpy as np
import cv2
import random

def cv2pil(cv_image):
    img = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img)

def pil2cv(pil_image):
    img = np.array(pil_image)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def scale_image_keep_ratio_pil(img, target_width, target_height):
    """
    使用PIL库按比例缩放图像，确保不超过目标尺寸
    """
    w, h = img.size
    ratio = min(target_width / w, target_height / h)

    # 确保不放大图像（可选）
    ratio = min(ratio, 1.0)

    # 计算新尺寸并确保为整数
    new_w = int(w * ratio)
    new_h = int(h * ratio)

    return img.resize((new_w, new_h), Image.Resampling.LANCZOS), ratio

def paste_image_centered(target_image, overlay_image, position_rect, offset=8):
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
    return center_x, center_y

def draw_coord(img, center_x, center_y, color=(255, 0, 0), radius=3, thickness=-1):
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