import cv2
import numpy as np
import yaml
import os

# List of 4 cameras
cameras = ["front", "rear", "left", "right"]

# Directories for input raw images and output processed images
input_dir = "dataset_extrinsic"
output_dir = "dataset_undistorted"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def load_yaml(yaml_path):
    """ Load Intrinsic matrix and distortion coefficients from YAML file """
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return np.array(data['camera_matrix']), np.array(data['dist_coeff'])

for cam in cameras:
    img_path = os.path.join(input_dir, f"{cam}_ext.jpg")
    yaml_path = f"qcar_{cam}_calib.yaml"

    if not os.path.exists(img_path) or not os.path.exists(yaml_path):
        print(f" Missing files for {cam.upper()} camera, skipping...")
        continue

    # Read the raw image
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # Load Intrinsic matrices
    K, D = load_yaml(yaml_path)

    # Calculate the new Camera Matrix
    # balance = 0.8 helps maximize the field of view without excessive cropping
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, (w, h), np.eye(3), balance=0.8
    )

    # Initialize the undistortion and rectification maps
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2
    )

    # Perform the remapping to flatten the image
    undistorted_img = cv2.remap(
        img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )

    # Save the result
    out_path = os.path.join(output_dir, f"{cam}_flat.jpg")
    cv2.imwrite(out_path, undistorted_img)
    
    print(f" Undistorted {cam.upper()} -> Saved at: {out_path}")

print("DONE! Please check the 'dataset_undistorted' folder to review the results.")