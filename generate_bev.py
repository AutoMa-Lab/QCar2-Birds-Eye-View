import cv2
import numpy as np
import os

# ==========================================
# 1. PHYSICAL TRACK CONFIGURATION & BEV CANVAS
# ==========================================
SQUARE_SIZE = 35      # mm
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 1600
CX = CANVAS_WIDTH // 2  
CY = CANVAS_HEIGHT // 2
PIXELS_PER_MM = 1.0     

CAR_LENGTH = 425
CAR_WIDTH = 192  

# Global variables for mouse state
clicked_points = []
img = None 

# ==========================================
# 2. MATHEMATICAL & GRAPHICAL PROCESSING
# ==========================================
def mouse_callback(event, x, y, flags, param):
    """ Mouse event handler with Integrated Auto-Snap (Sub-pixel) """
    global clicked_points, img
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            # Get raw click coordinates
            raw_pt = np.array([[[np.float32(x), np.float32(y)]]])
            
            # Convert image to grayscale for derivative calculation
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # "Magnet" configuration for corner detection
            winSize = (11, 11)  # Search region: 11x11 pixels
            zeroZone = (-1, -1)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
            
            # Force the click point to snap to the exact black/white intersection
            cv2.cornerSubPix(gray, raw_pt, winSize, zeroZone, criteria)
            
            # Get refined high-precision coordinates
            refined_x, refined_y = raw_pt[0][0]
            
            clicked_points.append((int(refined_x), int(refined_y)))
            print(f"   [Auto-Snap] Clicked ({x}, {y}) -> Refined to ({refined_x:.2f}, {refined_y:.2f})")

def get_4_target_points(camera_pos):
    """ Extract 4 target corner coordinates on Canvas (1 pixel = 1 mm) """
    pts = np.zeros((4, 2), np.float32)
    corners = [(0, 0), (7, 0), (7, 4), (0, 4)]
    
    for i, (col, row) in enumerate(corners):
        if camera_pos == 'front':
            X = -122.5 + col * SQUARE_SIZE
            Y = 625 - row * SQUARE_SIZE
        elif camera_pos == 'rear':
            X = 122.5 - col * SQUARE_SIZE
            Y = -625 + row * SQUARE_SIZE
        elif camera_pos == 'left':
            Y = -122.5 + col * SQUARE_SIZE
            X = -425 + row * SQUARE_SIZE
        elif camera_pos == 'right':
            Y = 122.5 - col * SQUARE_SIZE
            X = 425 - row * SQUARE_SIZE

        u = CX + X * PIXELS_PER_MM
        v = CY - Y * PIXELS_PER_MM 
        pts[i] = [u, v]
    return pts

def get_quadrant_mask(cam_name, width, height, cx, cy):
    """ CREATE X-SHAPED MASK TO SEGMENT VIEW AREA """
    mask = np.zeros((height, width), dtype=np.uint8)
    if cam_name == 'front':
        pts = np.array([[0, 0], [width, 0], [cx, cy]], np.int32)
    elif cam_name == 'rear':
        pts = np.array([[0, height], [width, height], [cx, cy]], np.int32)
    elif cam_name == 'left':
        pts = np.array([[0, 0], [0, height], [cx, cy]], np.int32)
    elif cam_name == 'right':
        pts = np.array([[width, 0], [width, height], [cx, cy]], np.int32)
    
    cv2.fillPoly(mask, [pts], 255)
    return mask

# ==========================================
# 3. MAIN PROCESS LOOP
# ==========================================
def main():
    global img, clicked_points
    input_dir = "dataset_undistorted"
    cameras = ["front", "rear", "left", "right"]
    bev_canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)

    for cam in cameras:
        img_path = os.path.join(input_dir, f"{cam}_flat.jpg")
        if not os.path.exists(img_path):
            print(f"⚠️ Skipping {cam.upper()} as image was not found.")
            continue

        # Load image into global variable for mouse handler
        img = cv2.imread(img_path)
        clicked_points = []
        
        window_name = f"Click 4 points - {cam.upper()}"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        print(f"\n--- PROCESSING CAMERA: {cam.upper()} ---")
        print("👉 Click near the 4 outermost chessboard intersections (Clockwise).")
        print("👉 Press 'r' to reset clicks. Press 'SPACE' or 'ENTER' to confirm when 4 points are selected.")

        while True:
            display = img.copy()
            # Draw points refined by the system
            for i, pt in enumerate(clicked_points):
                cv2.circle(display, pt, 5, (0, 0, 255), -1)
                cv2.putText(display, str(i+1), (pt[0]+10, pt[1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('r'):
                clicked_points = [] # Clear points if clicked incorrectly
            elif (key == 13 or key == ord(' ')) and len(clicked_points) == 4:
                break # Confirm when exactly 4 points are selected

        cv2.destroyWindow(window_name)

        # Calculate Homography
        src_pts = np.array(clicked_points, dtype=np.float32)
        dst_pts = get_4_target_points(cam)
        H, _ = cv2.findHomography(src_pts, dst_pts)

        # SAVE MATRIX TO DISK (For real-time usage)
        npy_filename = f"H_matrix_{cam}.npy"
        np.save(npy_filename, H)
        print(f"✅ Saved file: {npy_filename}")

        # Warp static image and paste onto Canvas for visual verification
        warped_img = cv2.warpPerspective(img, H, (CANVAS_WIDTH, CANVAS_HEIGHT))
        quadrant_mask = get_quadrant_mask(cam, CANVAS_WIDTH, CANVAS_HEIGHT, CX, CY)
        warped_img = cv2.bitwise_and(warped_img, warped_img, mask=quadrant_mask)

        mask = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
        ret, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        
        bev_canvas_bg = cv2.bitwise_and(bev_canvas, bev_canvas, mask=mask_inv)
        bev_canvas = cv2.add(bev_canvas_bg, warped_img)

    # Draw QCar 2 to cover the blind spot in the center
    top_left_car = (int(CX - CAR_WIDTH//2), int(CY - CAR_LENGTH//2))
    bottom_right_car = (int(CX + CAR_WIDTH//2), int(CY + CAR_LENGTH//2))
    cv2.rectangle(bev_canvas, top_left_car, bottom_right_car, (0, 0, 255), -1)
    cv2.putText(bev_canvas, "QCar 2", (CX - 40, CY + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imwrite("bev_final_result.jpg", bev_canvas)
    print("\n🎉 DONE! Successfully obtained 4 high-precision matrices.")

    disp_bev = cv2.resize(bev_canvas, (600, 800))
    cv2.imshow("Review - Final Static BEV", disp_bev)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()