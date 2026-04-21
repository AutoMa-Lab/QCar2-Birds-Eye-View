import cv2
import time
import numpy as np
from pal.products.qcar import QCar, QCarCameras

def main():
    print("🎥 Đang khởi động 4 Camera...")
    
    # 1. Khởi tạo QCar Cameras (Bật hết cả 4)
    # Frame rate 30 là đủ mượt, độ phân giải gốc thường là 640x480 hoặc 1280x720 tùy setting
    cameras = QCarCameras(
        enableFront=True, 
        enableBack=True, 
        enableLeft=True, 
        enableRight=True, 
        frameRate=30.0
    )
    cameras.readAll()
    print("✅ Camera đã bật. Nhấn 'q' để thoát.")

    try:
        while True:
            # Đọc dữ liệu mới nhất
            cameras.readAll()
            
            # Lấy dữ liệu ảnh từ 4 cổng CSI
            # Lưu ý: Bạn cần check xem csi[0] là trước hay sau trên xe thực tế
            img_back  = cameras.csi[0].imageData
            img_right = cameras.csi[1].imageData
            img_front = cameras.csi[2].imageData
            img_left  = cameras.csi[3].imageData

            # Kiểm tra nếu ảnh chưa load kịp
            if img_front is None: continue

            # Resize nhỏ lại để hiển thị vừa màn hình laptop (320x240 mỗi cam)
            w, h = 320, 240
            frame_front = cv2.resize(img_front, (w, h))
            frame_right = cv2.resize(img_right, (w, h))
            frame_back  = cv2.resize(img_back, (w, h))
            frame_left  = cv2.resize(img_left, (w, h))

            # --- GHI CHÚ TÊN CAMERA LÊN HÌNH ---
            cv2.putText(frame_front, "FRONT (CSI 0)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_right, "RIGHT (CSI 1)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_back,  "BACK (CSI 2)",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_left,  "LEFT (CSI 3)",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Ghép 4 ảnh thành 1 khung hình lớn (2 hàng, 2 cột)
            # [ Front | Right ]
            # [ Left  | Back  ]
            row1 = np.hstack((frame_front, frame_right))
            row2 = np.hstack((frame_left, frame_back))
            combined = np.vstack((row1, row2))

            cv2.imshow("QCar 4 Cameras View", combined)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cameras.terminate()
        cv2.destroyAllWindows()
        print("🛑 Đã tắt camera.")

if __name__ == "__main__":
    main()
