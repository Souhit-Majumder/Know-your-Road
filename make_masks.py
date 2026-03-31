import os
import cv2
import numpy as np
import shutil
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap

# 1. SETUP PATHS
data_root = 'C:/Users/deep/Documents/DataSet/MIT_BLR/mmsegmentation/data/nuscenes'
nusc = NuScenes(version='v1.0-mini', dataroot=data_root, verbose=True)

os.makedirs('hackathon_data/img_dir/train', exist_ok=True)
os.makedirs('hackathon_data/ann_dir/train', exist_ok=True)

# 2. PROCESS SCENES
for scene in nusc.scene:
    log = nusc.get('log', scene['log_token'])
    nusc_map = NuScenesMap(dataroot=data_root, map_name=log['location'])
    
    sample_token = scene['first_sample_token']
    
    while sample_token != '':
        sample = nusc.get('sample', sample_token)
        cam_token = sample['data']['CAM_FRONT']
        cam_data = nusc.get('sample_data', cam_token)
        ego_pose = nusc.get('ego_pose', cam_data['ego_pose_token'])
        
        # --- FIX: Convert Quaternion to Yaw Angle (Heading) ---
        q = Quaternion(ego_pose['rotation'])
        # Get the yaw (rotation around z-axis) in degrees
        yaw_deg = q.yaw_pitch_roll[0] * 180 / np.pi
        
        # x, y, width, height
        patch_box = (ego_pose['translation'][0], ego_pose['translation'][1], 100, 100)
        canvas_size = (cam_data['height'], cam_data['width'])
        
        # Get mask using the corrected heading angle
        mask = nusc_map.get_map_mask(patch_box, yaw_deg, 
                                     layer_names=['drivable_area'], 
                                     canvas_size=canvas_size)
        
        binary_mask = (mask[0] > 0).astype(np.uint8)
        
        file_name = os.path.basename(cam_data['filename'])
        mask_name = file_name.replace('.jpg', '.png')
        
        shutil.copy(os.path.join(data_root, cam_data['filename']), 
                    f"hackathon_data/img_dir/train/{file_name}")
        cv2.imwrite(f"hackathon_data/ann_dir/train/{mask_name}", binary_mask)
        
        print(f"Success: {file_name}")
        sample_token = sample['next']

print("Extraction Complete! Start Training Now.")