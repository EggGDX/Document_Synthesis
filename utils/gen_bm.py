import numpy as np
import cv2
from scipy.interpolate import griddata
import os
import random
from .predict_grid_onnx import flow_infer_save_bm_onnx, model_load
from tqdm import tqdm

def img_bm(img, bm):
    """
    img通过bm进行重映射
    """
    h, w = img.shape[:2]
    bm = bm.transpose(2, 1, 0)
    bm = cv2.resize(bm, (w, h))
    mapx = bm[:, :, 0] / 448 * w
    mapy = bm[:, :, 1] / 448 * h
    warpimg = remap(img, mapx, mapy)
    return warpimg, mapx, mapy

def get_displacement_vectors(mapx, mapy):
    """
    计算新图中每个像素的位移矢量（相对于原图的偏移）
    :param mapx: cv2.remap使用的x方向映射表（shape与新图一致，[y_dst, x_dst] -> x_src）
    :param mapy: cv2.remap使用的y方向映射表（shape与新图一致，[y_dst, x_dst] -> y_src）
    :return: dx（水平位移）和 dy（垂直位移）的数组（shape与新图一致）
    """
    # 获取新图的尺寸（高度H_dst，宽度W_dst）
    H_dst, W_dst = mapx.shape[:2]  # mapx和mapy的shape与新图一致
    
    # 生成新图的坐标网格（x_dst从0到W_dst-1，y_dst从0到H_dst-1）
    x_dst = np.arange(W_dst, dtype=np.float32)  # 水平坐标：[0, 1, ..., W_dst-1]
    y_dst = np.arange(H_dst, dtype=np.float32)  # 垂直坐标：[0, 1, ..., H_dst-1]
    x_dst_grid, y_dst_grid = np.meshgrid(x_dst, y_dst)  # 生成网格坐标，shape均为(H_dst, W_dst)
    
    # 计算位移矢量：新图坐标 - 原图坐标（mapx/mapy）
    dx = x_dst_grid - mapx  # 水平位移（x方向偏移）
    dy = y_dst_grid - mapy  # 垂直位移（y方向偏移）
    
    return dx, dy

def remap(src, mapx, mapy):
    mapx = np.array(mapx, dtype=np.float32)
    mapy = np.array(mapy, dtype=np.float32)
    # return cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

def mir_bm(bm):
    """
    近似内部最大矩形
    裁剪原生bm，不会取到外点
    """
    bm = bm.transpose(2,1,0)
    mask = ((bm[:, :, 0] >= 0) & (bm[:, :, 1] >= 0) & (bm[:, :, 0] <= 447) & (bm[:, :, 1] <= 447)).astype(np.uint8)
    mask = mask*255
    # show(mask, False)

    t = 0
    # 处理上边
    side = mask[0]
    # print('t')
    while 0 in side[len(side) // 2 - 4:len(side) // 2 + 4] or np.sum(side==0) > len(side) // 3:
        t+=1
        side = mask[t]
    mask = mask[t:, :]
    bm = bm[t:, :]

    b = len(mask)-1
    side = mask[b]
    # print('b')
    while 0 in side[len(side) // 2 - 4:len(side) // 2 + 4] or np.sum(side==0) > len(side) // 3:
        b-=1
        side = mask[b]
    mask = mask[:b+1, :]
    bm = bm[:b+1, :]

    l = 0
    side = mask[:, 0]
    # print('l')
    while 0 in side[len(side) // 2 - 4:len(side) // 2 + 4] or np.sum(side==0) > len(side) // 3:
        l+=1
        side = mask[:, l]
    mask = mask[:, l:]
    bm = bm[:, l:]

    r = len(mask[0])-1
    side = mask[:, r]
    # print('r')
    while 0 in side[len(side) // 2 - 4:len(side) // 2 + 4] or np.sum(side==0) > len(side) // 3:
        r-=1
        side = mask[:, r]
    mask = mask[:, :r+1]
    bm = bm[:, :r+1]

    FLAG = True
    while FLAG:
        FLAG = False
        if 0 in mask[0]:
            mask = mask[1:]
            bm = bm[1:]
            t += 1
            FLAG = True
        if 0 in mask[-1]:
            mask = mask[:-1]
            bm = bm[:-1]
            b -= 1
            FLAG = True
        if 0 in mask[:, 0]:
            mask = mask[:, 1:]
            bm = bm[:, 1:]
            l += 1
            FLAG = True
        if 0 in mask[:, -1]:
            mask = mask[:, :-1]
            bm = bm[:, :-1]
            r -= 1
            FLAG = True
    bm[:, :, 0] = bm[:, :, 0] - bm[:, 0, 0].max()
    bm[:, :, 1] = bm[:, :, 1] - bm[0, :, 1].max()

    bm[:, :, 0] = bm[:, :, 0] / bm[:, -1, 0].min() * (448 + 6) - 3  # 缩放,四边多3个像素 避免结果出现nan
    bm[:, :, 1] = bm[:, :, 1] / bm[-1, :, 1].min() * (448 + 6) - 3

    bm = cv2.resize(bm, (448, 448))

    # show(mask, False)
    bm = bm.transpose(2, 1, 0)
    return bm

def bm_inverse(bm, precise=False):
    """
    原生bm: (2, 448, 448) ndarray np.float32
    """

    if precise:
        X = np.arange(0, 448)
        Y = np.arange(0, 448)
        U = bm[0, :, :].transpose(1, 0)
        V = bm[1, :, :].transpose(1, 0)
    else:
        X = np.arange(0, 448, 448 // 15)
        Y = np.arange(0, 448, 448 // 15)
        U = bm[0][Y][:, X].transpose(1, 0)
        V = bm[1][Y][:, X].transpose(1, 0)

    U = U.flatten().astype(np.float32).tolist()
    V = V.flatten().astype(np.float32).tolist()
    xv, yv = np.meshgrid(X, Y)
    X = xv.flatten().astype(np.float32).tolist()
    Y = yv.flatten().astype(np.float32).tolist()
    points = np.stack([U, V], axis=1)
    value = np.stack([X, Y], axis=1)
    comp_w = complex(f'{448}j')
    comp_h = complex(f'{448}j')
    grid_y, grid_x = np.mgrid[0:(448 - 1):comp_h, 0:(448 - 1):comp_w]
    grid_z = griddata(points, value, (grid_x, grid_y), method='linear')
    inverse_bm = grid_z.transpose(2,1,0).astype(np.float32)
    return inverse_bm

class BaseBmGenerator:
    def __init__(self, model_path):
        self.model = model_load(model_path)

    def _inv(self, img, bm_path):
        bm = np.load(bm_path) # 矫正bm
        inv_bm = bm_inverse(bm, precise=False) # 扭曲bm
        inv_bm = mir_bm(inv_bm)

        new_img, mapx, mapy = img_bm(img, inv_bm)
        dx, dy = get_displacement_vectors(mapx, mapy)

        return new_img, dx, dy

    def inv_image(self, bmdir, img):
        bmlist = os.listdir(bmdir)
        bmname = random.choice(bmlist)

        new_img, dx, dy = self._inv(img, f'{bmdir}/{bmname}')
        
        return new_img

    def inv_image_bm(self, bm_path, img):
        new_img, dx, dy = self._inv(img, bm_path)
        return new_img

    def inv_image_with_coords_bm(self, bm_path, img, coords):
        new_img, dx, dy = self._inv(img, bm_path)

        post_coords = []
        for coord in coords:
            center_x, center_y  = coord
            post_coord = (int(center_x+ dx[center_y, center_x]), 
                        int(center_y + dy[center_y, center_x]))
            post_coords.append(post_coord)
        
        return new_img, post_coords

    def inv_image_with_coords(self, bmdir, img, coords):
        bmlist = os.listdir(bmdir)
        bmname = random.choice(bmlist)

        new_img, dx, dy = self._inv(img, f'{bmdir}/{bmname}')

        post_coords = []
        for coord in coords:
            center_x, center_y  = coord
            post_coord = (int(center_x+ dx[center_y, center_x]), 
                        int(center_y + dy[center_y, center_x]))
            post_coords.append(post_coord)
        
        return new_img, post_coords

    def custom_inv_image(self, bmdir, img):
        bmlist = os.listdir(bmdir)
        bmname = random.choice(bmlist)

        new_img, dx, dy = self._inv(img, f'{bmdir}/{bmname}')
        
        return new_img

    def check_bm(self, img_folder, output_folder):
        os.makedirs(output_folder, exist_ok=True)
        for img_name in tqdm(os.listdir(img_folder), desc="正在检查数据集"):
            img_path = os.path.join(img_folder, img_name)
            suffix = os.path.splitext(img_name)[1]
            bm_name = img_name.split("_")[1].replace(suffix, "npy")
            bm_path = os.path.join(img_folder.replace("images", "bm"), bm_name)
            bm = np.load(bm_path).transpose(2,1,0)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (448,448))
            out_im = cv2.remap(img,bm[:,:,0],bm[:,:,1],cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(output_folder, img_name), out_im)

    def predict_bm(self, imgdir, output_bm_dir):
        os.makedirs(output_bm_dir, exist_ok=True)
        for img_name in tqdm(os.listdir(imgdir), desc="正在预测矫正bm"):
            img_path = os.path.join(imgdir, img_name)
            out_bm = flow_infer_save_bm_onnx(self.model, img_path)
            np.save(os.path.join(output_bm_dir, img_name.split(".")[0] + ".npy"), out_bm)


# data_folder = "/datassd/hz/new_ocr/asset"
# warp_img_dir = f"{data_folder}/template" # 扭曲图片
# scan_img_dir = f"{data_folder}/print_image" # 扫描图片
# bm_dir = f"{data_folder}/bm_amend" # 模型预测的矫正bm
# output_dir = f"{data_folder}/datar" # 数据集的生成文件夹
# output_check_dir = f"{data_folder}/check" # 检查数据集是否正确

# model = model_load("./checkpoints/test_V1.5/model.onnx")
# print("="*50)
# predict_bm(model, warp_img_dir, bm_dir) # 预测矫正bm
# print("="*50)
# inv_bd_dir(bmdir=bm_dir, imgdir=scan_img_dir, outputdir=output_dir, save_bm=False) 