import cv2
import time
import os
import numpy as np
from pal.products.qcar import QCar, QCarCameras

def main():
    # 1. Create directory to save the dataset
    save_dir = "dataset_extrinsic"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    print("Starting 4 CSI Cameras...")
    
    # 2. Initialize QCar Cameras
    # Updated frameRate=80.0 to force hardware resolution to 820x410
    # for absolute synchronization with the previously captured Intrinsic data!
    cameras = QCarCameras(
        enableFront=True, 
        enableBack=True, 
        enableLeft=True, 
        enableRight=True, 
        frameRate=80.0 
    )
    
    print(" Cameras are active!")
    print(" INSTRUCTIONS: ")
    print("   - Press SPACE to CAPTURE AND SAVE 4 images.")
    print("   - Press 'q' to EXIT.")

    resolution_printed = False

    try:
        capture_count = 0
        while True:
            # Read latest data from buffer
            cameras.readAll()
            
            # 3. Extract raw image data
            # Based on QCar 2 Documentation - Table 5: Camera Indexing IDs
            img_right = cameras.csi[0].imageData # ID 0
            img_rear  = cameras.csi[1].imageData # ID 1
            img_front = cameras.csi[2].imageData # ID 2
            img_left  = cameras.csi[3].imageData # ID 3

            # Skip frame if not yet fully loaded
            if img_front is None or img_rear is None or img_left is None or img_right is None: 
                continue

            # Print actual running resolution at the first frame to confirm
            if not resolution_printed:
                print(f" Active Extrinsic Resolution: {img_front.shape[1]}x{img_front.shape[0]}")
                resolution_printed = True

            # 4. Resize for GUI display (does not modify original images)
            # Scaling down to 2:1 ratio (e.g., 640x320) to fit the screen
            w_disp, h_disp = 640, 320
            disp_front = cv2.resize(img_front, (w_disp, h_disp))
            disp_right = cv2.resize(img_right, (w_disp, h_disp))
            disp_rear  = cv2.resize(img_rear, (w_disp, h_disp))
            disp_left  = cv2.resize(img_left, (w_disp, h_disp))

            # Overlay labels on display frames
            cv2.putText(disp_front, "FRONT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(disp_right, "RIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(disp_rear,  "REAR",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(disp_left,  "LEFT",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Combine into 2x2 grid
            row1 = np.hstack((disp_front, disp_right))
            row2 = np.hstack((disp_left, disp_rear))
            combined = np.vstack((row1, row2))

            cv2.imshow("QCar Extrinsic Calibration Setup", combined)

            # 5. Handle keyboard events
            key = cv2.waitKey(1) & 0xFF
            
            # Press SPACE to capture
            if key == ord(' '):
                # Save files using raw images (img_...) without resizing
                cv2.imwrite(os.path.join(save_dir, "front_ext.jpg"), img_front)
                cv2.imwrite(os.path.join(save_dir, "rear_ext.jpg"), img_rear)
                cv2.imwrite(os.path.join(save_dir, "left_ext.jpg"), img_left)
                cv2.imwrite(os.path.join(save_dir, "right_ext.jpg"), img_right)
                
                print(f" IMAGE SET SAVED SUCCESSFULLY to '{save_dir}/'!")
                print(f"Original resolution saved: {img_front.shape[1]}x{img_front.shape[0]}")
                
            # Press 'q' to quit
            elif key == ord('q'):
                break

    finally:
        cameras.terminate()
        cv2.destroyAllWindows()
        print("🛑 Cameras disconnected safely.")

if __name__ == "__main__":
    main()