import argparse
import os
import cv2
import time
from tqdm import tqdm
import numpy as np
import onnxruntime as ort

IMAGE_SIZE = 640

def model_load(model_path):
    ort_session = ort.InferenceSession(model_path)
    return ort_session

def preprocess(img: np.ndarray):
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return np.expand_dims(img, axis=0)  # Add batch dimension

def flow_infer(ort_session, im1_path):
    img_org = cv2.imread(im1_path)
    h, w, _ = img_org.shape
    x_scale = float(w) / IMAGE_SIZE
    y_scale = float(h) / IMAGE_SIZE
    
    img = cv2.resize(img_org, (IMAGE_SIZE, IMAGE_SIZE))
    img = preprocess(img)

    ort_inputs = {ort_session.get_inputs()[0].name: img}
    bm = ort_session.run(None, ort_inputs)[0]

    bm = cv2.resize(bm[0].transpose(1, 2, 0), (w, h))
    bm = bm.astype(np.float32)

    map_x = (bm[:, :, 0] * x_scale).astype(np.float32)
    map_y = (bm[:, :, 1] * y_scale).astype(np.float32)

    out_im = cv2.remap(img_org, map_x, map_y, interpolation=cv2.INTER_LINEAR)

    return out_im

def flow_infer_save_bm_onnx(ort_session, im1_path):
    img_org = cv2.imread(im1_path)
    img = cv2.resize(img_org, (640, 640))
    img = preprocess(img)

    ort_inputs = {ort_session.get_inputs()[0].name: img}
    bm = ort_session.run(None, ort_inputs)[0]

    bm = bm[0].transpose(1, 2, 0)
    bm = bm.astype(np.float32)
    bm = bm / 640 * 448
    bm = cv2.resize(bm, (448, 448))

    return bm.transpose(2, 1, 0)

def infer_folders(model, image_folder, out_folder):
    os.makedirs(out_folder, exist_ok=True)
    for image_name in tqdm(os.listdir(image_folder)):
        image_path = os.path.join(image_folder, image_name)
        out_im = flow_infer(model, image_path)
        cv2.imwrite(os.path.join(out_folder, image_name),out_im)


if __name__ == '__main__':

    model = model_load("./checkpoints/test_V1.5/model.onnx")
    # im_path = "/datassd/hz/Docdewarp_unet/viusal_tmp_test_V1.0/val_input_2.png"
    # start = time.time()
    # out_im = flow_infer(model,im_path)
    # cv2.imwrite("temp1.jpg",out_im)
    # end = time.time()
    # print(f"推理时间为：{end - start}")

    infer_folders(model, "./test_dir/input", "./test_dir/output")
