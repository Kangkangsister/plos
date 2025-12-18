import mmcv

from mmdet3d.apis import init_model, inference_multi_modality_detector, show_result_meshlab
from mmdet3d.apis.inference import init_model,inference_detector
import os
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                                 wrap_fp16_model)
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
import importlib
import numpy as np
import mayavi.mlab
import pandas as pd
from nuscenes.utils.geometry_utils import view_points,BoxVisibility,transform_matrix
from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import NuScenesEval
from pyquaternion import Quaternion
from mmdet3d.core import LiDARInstance3DBoxes
import json
import time
from flask import Flask,request,jsonify
import base64
import threading
import pickle
import copy
import shutil
import json
import os
import requests
import time
import math
import random
import numpy as np
import open3d as o3d
from pyswarm import pso

config = '../configs/pointpillars/hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d.py'
ckpt = '../checkpoints/hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d_20210826_104936-fca299c1.pth'
model = init_model(config, ckpt, device='cuda:0')

def file2base64(ph):
    with open(ph,'rb')as f:
        data = f.read()
        data = base64.b64encode(data)
    data = str(data,encoding='utf-8')
    return data

def bs642file(data,name):
    ds = base64.b64decode(data)
    print(name)
    with open('inputs/'+name,'wb')as f:
        f.write(ds)

def save_point_cloud_to_bin(points,output_path):
    points_np = np.array(points,dtype=np.float32)
    with open(output_path,'wb')as f:
        f.write(points_np.tobytes())

def simplify_point_cloud(input_path, output_path, voxel_size):
    points =np.fromfile(input_path,dtype=np.float32).reshape(-1,4)
    simplified_point = points[:voxel_size]
    save_point_cloud_to_bin(simplified_point,output_path)
    print('compress:'+str(len(simplified_point)))

#置信度-AP映射函数
def pp_ap(pp_score):
    ap = -1.10199621*pp_score*pp_score+2.324392*pp_score-0.227268780
    return ap
def cmt_ap(cmt_score):
    ap = 0.193313879021*cmt_score*cmt_score-0.04022874570550451*cmt_score+0.8987534098019
    return ap

filename_map = []
with open('pcd_filename_map.csv','r')as f:
    for line in f:
        line=line.strip().split(',')
        filename_map.append(line[0])

bandwidth = []
bandwidth_int = []
data=open('bandwidth.txt','rb')
bandwidth_all = data.readlines()
for a in bandwidth_all:
    b = a.decode()
    c = b.strip()
    d = float(c)
    bandwidth_int.append(d)
for i in range(1231):
    bandwidth.append(bandwidth_int[i]+0.1) 

times = 0
Cc = 0.5
Cdelay = 0.5
Map = 0
A=0.8
C = 0.05
T_ap = []
time_all = []
results = []
final_imformation={}
final_imformation['pcd_name']=[]
final_imformation['pcd_position']=[]
final_imformation['pcd_compress_name']=[]
final_imformation['pcd_compress_position']=[]
final_imformation['pcd_target_name']=[]
final_imformation['pcd_target_position']=[]
final_imformation['delay']=0
ppap=0
res=[]

compress_list = [5000,10000,15000,20000,25000,30000,35000,40000]
inference_delay = [0.349706414,0.3577702405,0.367680104354,0.38392456772,0.396501267469,0.406074037792,0.4140760168,0.42886701025]

for i in range(len(filename_map)):
    pcd = '../sample/pcd/'+filename_map[i]
    pcd_filename = filename_map[i]
    nums =len(np.fromfile(pcd,dtype=np.float32).reshape(-1,4))
    B = bandwidth[i]
    def fitness(x):# 计算目标函数值
        #ap = 1.2856801764615e-12*x*x + 3.588111818789979e-07*x + 0.882332029975939
        edge_inference_delay = -3.64539469032588e-13*x*x + 2.3102413173088657e-06*x + 0.3363269216317215
        trans_delay = (x*16.384*8)/(B*1024*1024)
        f = edge_inference_delay + trans_delay 
        return f     
    def func(x):
        f = fitness(x)
        if f > 0.5:
            return 1e30
        else:
            return -f
    lb = [1000]
    ub = [nums]
    xf,ff = pso(func,lb,ub,swarmsize=500,omega=0.5,phip=0.5,phig=0.5)
    pso_res = math.floor(xf)
    if times==0:
        result, data = inference_detector(model,pcd)
        scores=result[0]['pts_bbox']['scores_3d'].tolist()
        labels=result[0]['pts_bbox']['labels_3d'].tolist()
        car_scores_list=[]
        for label in range(len(labels)):
            if labels[label] == 0 and scores[label] > 0.3:
                car_scores_list.append(scores[label]) 
        if len(car_scores_list) != 0:
            pp_car_score = sum(car_scores_list)/len(car_scores_list)
        if len(car_scores_list) == 0:
            pp_car_score = 0         
        pp_car_ap = pp_ap(pp_car_score)
        if pp_car_ap <= 0:
            pp_car_ap = 0
            T_ap.append(pp_car_ap)
        if pp_car_ap >= 0:
            T_ap.append(pp_car_ap)
        final_imformation['pcd_name'].append(filename_map[i])
        final_imformation['pcd_position'].append(i)
        ppap=pp_car_ap
        time_all.append(0.22)
        times += 1
        print('device')
        continue
    if ppap >= A :
        result, data = inference_detector(model,pcd)
        scores=result[0]['pts_bbox']['scores_3d'].tolist()
        labels=result[0]['pts_bbox']['labels_3d'].tolist()
        car_scores_list=[]
        for label in range(len(labels)):
            if labels[label] == 0 and scores[label] > 0.3:
                car_scores_list.append(scores[label]) 
        if len(car_scores_list) != 0:
            pp_car_score = sum(car_scores_list)/len(car_scores_list)
        if len(car_scores_list) == 0:
            pp_car_score = 0         
        pp_car_ap = pp_ap(pp_car_score)
        if pp_car_ap <= 0:
            pp_car_ap = 0
            T_ap.append(pp_car_ap)
        if pp_car_ap >= 0:
            T_ap.append(pp_car_ap)
        final_imformation['pcd_name'].append(filename_map[i])
        final_imformation['pcd_position'].append(i)
        ppap=pp_car_ap
        time_all.append(0.22)
        times += 1
        print('device')
        continue
    if ppap < A:
        if pso_res < 5000:
            result, data = inference_detector(model,pcd)
            scores=result[0]['pts_bbox']['scores_3d'].tolist()
            labels=result[0]['pts_bbox']['labels_3d'].tolist()
            car_scores_list=[]
            for label in range(len(labels)):
                if labels[label] == 0 and scores[label] > 0.3:
                    car_scores_list.append(scores[label]) 
            if len(car_scores_list) != 0:
                pp_car_score = sum(car_scores_list)/len(car_scores_list)
            if len(car_scores_list) == 0:
                pp_car_score = 0         
            pp_car_ap = pp_ap(pp_car_score)
            if pp_car_ap <= 0:
                pp_car_ap = 0
                T_ap.append(pp_car_ap)
            if pp_car_ap >= 0:
                T_ap.append(pp_car_ap)
            final_imformation['pcd_name'].append(filename_map[i])
            final_imformation['pcd_position'].append(i)
            ppap=pp_car_ap
            time_all.append(0.22)
            times += 1
            print('device')
            continue
        if 5000 <= pso_res < nums :
            out_path1='./pso/'+pcd_filename
            out_path2='../pcd.bin'
            str_pso_res=str(pso_res)
            if len(str_pso_res)==4:
                int_pso_res = int(str_pso_res[:3])
                voxel_size = int_pso_res*10
            if len(str_pso_res)==5:
                int_pso_res = int(str_pso_res[:4])
                voxel_size = int_pso_res*10
            simplify_point_cloud(pcd,out_path1,voxel_size)
            simplify_point_cloud(pcd,out_path2,voxel_size)
            os.system('zip -r ./sample.zip ../pcd.bin') 
            files = 'sample.zip'
            inp_server = {'name':pcd_filename,'files':file2base64(files),'id':'222c'}
            edge = requests.post(url='http://192.168.1.102:5559/detect',data=inp_server,verify=False)
            edge_result = edge.json()
            final_imformation['pcd_compress_name'].append(filename_map[i])
            final_imformation['pcd_compress_position'].append(i)  
            result, data = inference_detector(model,pcd)
            scores=result[0]['pts_bbox']['scores_3d'].tolist()
            labels=result[0]['pts_bbox']['labels_3d'].tolist()
            car_scores_list=[]
            for label in range(len(labels)):
                if labels[label] == 0 and scores[label] > 0.3:
                    car_scores_list.append(scores[label]) 
            if len(car_scores_list) != 0:
                pp_car_score = sum(car_scores_list)/len(car_scores_list)
            if len(car_scores_list) == 0:
                pp_car_score = 0         
            pp_car_ap = pp_ap(pp_car_score)
            if pp_car_ap <= 0:
                pp_car_ap = 0
                T_ap.append(pp_car_ap)
            if pp_car_ap >= 0:
                T_ap.append(pp_car_ap)
            final_imformation['pcd_name'].append(filename_map[i])
            final_imformation['pcd_position'].append(i)
            ppap=pp_car_ap
            time_all.append(0.499+0.553)
            times += 1
            os.system('rm -rf sample.zip')
            os.system('rm -rf ../pcd.bin') 
            continue
        if pso_res == nums:
            shutil.copy(pcd,'./pso')
            shutil.copy(pcd,'../pcd.bin')
            os.system('zip -r ./sample.zip ../pcd.bin')
            files = 'sample.zip'
            inp_server = {'name':pcd_filename,'files':file2base64(files),'id':'111c'}
            edge = requests.post(url='http://192.168.1.102:5559/detect',data=inp_server,verify=False)
            edge_result = edge.json()
            edge_ap = cmt_ap(edge_result['cmt_score'])
            T_ap.append(edge_ap)
            final_imformation['pcd_compress_name'].append(filename_map[i])
            final_imformation['pcd_compress_position'].append(i)  
            result, data = inference_detector(model,pcd)
            scores=result[0]['pts_bbox']['scores_3d'].tolist()
            labels=result[0]['pts_bbox']['labels_3d'].tolist()
            car_scores_list=[]
            for label in range(len(labels)):
                if labels[label] == 0 and scores[label] > 0.3:
                    car_scores_list.append(scores[label]) 
            if len(car_scores_list) != 0:
                pp_car_score = sum(car_scores_list)/len(car_scores_list)
            if len(car_scores_list) == 0:
                pp_car_score = 0         
            pp_car_ap = pp_ap(pp_car_score)
            if pp_car_ap <= 0:
                pp_car_ap = 0
                T_ap.append(pp_car_ap)
            if pp_car_ap >= 0:
                T_ap.append(pp_car_ap)
            final_imformation['pcd_name'].append(filename_map[i])
            final_imformation['pcd_position'].append(i)
            ppap=pp_car_ap
            time_all.append(0.499+0.553)
            times += 1
            os.system('rm -rf sample.zip')
            os.system('rm -rf ../pcd.bin') 
            print('all')
            continue

final_imformation['delay']=sum(time_all)/len(time_all)
file_name='./final_imformation/pso.json'
with open(file_name, 'w') as f:
    json.dump(final_imformation, f)




