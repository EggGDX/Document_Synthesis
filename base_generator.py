from PIL import Image, ImageDraw, ImageFont
import albumentations as A
from utils.gen_bm import BaseBmGenerator
from utils.util import *

class BaseGenerator:
    def __init__(self, bm_dir, bm_model_path="./asset/checkpoints/test_V1.5/model.onnx"):
        '''
        bm_dir: 扭曲bm文件夹路径
        bm_model_path： 扭曲预测模型
        '''
        self.bm_dir = bm_dir
        self.bm_generator = BaseBmGenerator(bm_model_path)
        self.transform = A.Compose([
            A.GaussianBlur(blur_limit=(3, 7), p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.ColorJitter(p=1),
            A.ImageCompression(quality_lower=30, quality_upper=95, p=0.5)  # 50% 概率进行JPEG压缩
        ])

    def gen_bm(self, warp_img_dir):
        '''
        warp_img_dir: 扭曲真实图片文件夹路径
        '''
        self.bm_generator.predict_bm(warp_img_dir, self.bm_dir)
    
    def apply_transform(self, image):
        '''
        image: PIL.Image
        '''
        img = pil2cv(image)
        # 扭曲增强
        img = self.bm_generator.inv_image(self.bm_dir, img)
        # albumentations增强
        img = self.transform(image=img)["image"]

        pil_image = cv2pil(img)

        return pil_image

    def apply_transform_with_coords(self, image, coords, visual_coord=False):
        '''
        image: PIL.Image
        coords: List[(int, int)]
        visual_coord: bool
        '''
        result_coords = []

        img = pil2cv(image)
        # 扭曲增强
        img, post_coords = self.bm_generator.inv_image_with_coords(self.bm_dir, img, coords)
        # albumentations增强
        img = self.transform(image=img)["image"]

        for coord in post_coords:
            center_x, center_y = coord
            if visual_coord:
                draw_coord(img, center_x, center_y, color=(0, 0, 255), radius=3)
            result_coords.append((center_x, center_y))

        img = self.transform(image=img)["image"]
        pil_image = cv2pil(img)
        
        return pil_image, result_coords

    def apply_transform_bm(self, image, bm_path):
        '''
        image: PIL.Image
        '''
        img = pil2cv(image)
        # 扭曲增强
        img = self.bm_generator.inv_image_bm(bm_path, img)
        # albumentations增强
        img = self.transform(image=img)["image"]

        pil_image = cv2pil(img)

        return pil_image

    def apply_transform_with_coords_bm(self, image, coords, bm_path, visual_coord=False):
        '''
        image: PIL.Image
        coords: List[(int, int)]
        visual_coord: bool
        '''
        result_coords = []

        img = pil2cv(image)
        # 扭曲增强
        img, post_coords = self.bm_generator.inv_image_with_coords_bm(bm_path, img, coords)
        # albumentations增强
        img = self.transform(image=img)["image"]

        for coord in post_coords:
            center_x, center_y = coord
            if visual_coord:
                draw_coord(img, center_x, center_y, color=(0, 0, 255), radius=3)
            result_coords.append((center_x, center_y))

        img = self.transform(image=img)["image"]
        pil_image = cv2pil(img)
        
        return pil_image, result_coords
    
    def custom_apply_transform(self, image):
        '''
        image: PIL.Image
        '''
        img = pil2cv(image)
        img = self.bm_generator.custom_inv_image(self.bm_dir, img)
        img = self.transform(image=img)["image"]
        pil_image = cv2pil(img)

        return pil_image



if __name__ == '__main__':
    generator = BaseGenerator("./asset/bm_amend", "./asset/checkpoints/test_V1.5/model.onnx")
    image = Image.open("./dataset/coord_ocr_v1/image/coord_ocr_v1_0.jpg")

    '''
    生成扭曲bm文件
    '''
    generator.gen_bm("./asset/template")

    '''
    随机抽取bm_dir中的扭曲bm模板进行增强
    '''
    # augment_image = generator.apply_transform(image)
    # augment_image.save("temp.jpg")

    # augment_image, result_coords = generator.apply_transform_with_coords(image, [(10, 10)], visual_coord=True)
    # augment_image.save("temp.jpg")


    '''
    指定扭曲bm模板进行增强
    '''
    # augment_image = generator.apply_transform_bm(image, "./asset/bm_amend/企业微信截图_20251022094117.npy")
    # augment_image.save("temp.jpg")

    # augment_image, result_coords = generator.apply_transform_with_coords_bm(image, [(10, 10)], "./asset/bm_amend/企业微信截图_20251022094117.npy", visual_coord=True)
    # augment_image.save("temp.jpg")