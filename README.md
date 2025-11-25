# 真实扭曲效果的文档图像合成


## 项目简介
📢基于图像校正模型模拟真实文档图像的扭曲位移场，几何增强文档图像，旨在提供更好的真实合成文档数据，并实现矩形框、关键点、ocr文本等label生成。
<p align="center">
    <img src="./datasets/temp/1.png" alt="示例图片" width="600"/>
</p>
<p align="center">
    <img src="./datasets/temp/2.png" alt="示例图片" width="600"/>
</p>
<p align="center">
    <img src="./datasets/temp/3.png" alt="示例图片" width="600"/>
</p>


## 目录结构

```text
document_generate/
    ├─ asset                         
        ├─ checkpoints               # 文档矫正模型
        ├─ pots                      # hwdb在线合成文件，用于灵活渲染手写文本
        ├─ template                  # 希望模拟的真实扭曲文档图像
        ├─ bm_amend                  # 通过checkpoints + template 生成的扭曲bm文件
    ├─ dataset                       # 合成的数据集
    ├─ utils       
        ├─ gen_bm.py                 # 基于checkpoints + template 生成扭曲bm文件，扭曲图片等操作
        ├─ hwdb.py                   # hwdb渲染代码
        ├─ predict_grid_onnx.py      # 基于checkpoints生成扭曲场
        ├─ util.py                   # 通用的工具代码
    ├─ base_generator.py             # 基本的合成类 BaseGenerator
    ├─ coordocr_generator.py         # 继承BaseGenerator 实现自定义的操作
    └─ README.md        
```

## 合成流程
### ✨BaseGenerator
   ```python
    generator = BaseGenerator("./asset/bm_amend", "./asset/checkpoints/test_V1.5/model.onnx")
    image = Image.open("/datassd/hz/new_ocr/dataset/coord_ocr_v1/image/coord_ocr_v1_0.jpg")

    # 生成扭曲bm文件
    generate.gen_bm("./asset/template")

    # 随机抽取bm_dir中的扭曲bm模板进行增强
    augment_image = generator.apply_transform(image)
    augment_image.save("temp.jpg")

    augment_image, result_coords = generator.apply_transform_with_coords(image, [(10, 10)], visual_coord=True)
    augment_image.save("temp.jpg")

    # 指定扭曲bm模板进行增强
    augment_image = generator.apply_transform_bm(image, "./asset/bm_amend/企业微信截图_20251022094117.npy")
    augment_image.save("temp.jpg")

    augment_image, result_coords = generator.apply_transform_with_coords_bm(image, [(10, 10)], "./asset/bm_amend/企业微信截图_20251022094117.npy", visual_coord=True)
    augment_image.save("temp.jpg")
   ```
### ✨CustomGenerator
- 继承BaseBmGenerator，并自定义custom_inv_image方法

   ```python
  from utils.gen_bm import BaseBmGenerator
  import os
  import random
  import numpy as np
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
   ```
- 继承BaseGenerator，并自定义custom_apply_transform方法

   ```python
  from utils.gen_bm import BaseBmGenerator
  from base_generator import BaseGenerator
  import albumentations as A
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
   ```
