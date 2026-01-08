import cv2
import mediapipe as mp
import numpy as np

# ===== เตรียมโมดูล mediapipe =====
POSE = mp.solutions.pose.Pose(static_image_mode=True)
DRAW = mp.solutions.drawing_utils

# ===== ฟังก์ชันประมวลผลภาพ =====
def extract_pose_points(filepath, visualize=False, window="Pose Window"):
    img = cv2.imread(filepath)
    if img is None:
        print(f"[ERROR] เปิดภาพไม่สำเร็จ: {filepath}")
        return None
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    output = POSE.process(rgb)
    if not output.pose_landmarks:
        return None

    if visualize:
        DRAW.draw_landmarks(img, output.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
        cv2.imshow(window, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return [(p.x, p.y) for p in output.pose_landmarks.landmark]

# ===== ฟังก์ชันคำนวณความยาวกระดูก =====
def bone_vector_lengths(landmarks):
    pairs = [
        (11, 13), (13, 15),    # แขนซ้าย
        (12, 14), (14, 16),    # แขนขวา
        (23, 25), (25, 27),    # ขาซ้าย
        (24, 26), (26, 28),    # ขาขวา
        (11, 12),              # ไหล่
        (23, 24),              # สะโพก
    ]
    return [np.linalg.norm(np.array(landmarks[a]) - np.array(landmarks[b])) for a, b in pairs]

# ===== ฟังก์ชันสร้างฐานข้อมูลฟีเจอร์ =====
def build_feature_set():
    dataset = {
        "actor1": ["person1.jpg"],
        "actor2": ["person2.jpg"]
    }
    bank = {}
    for label, imgfiles in dataset.items():
        features_list = []
        for imgfile in imgfiles:
            points = extract_pose_points(imgfile, visualize=False)
            if points:
                features_list.append(bone_vector_lengths(points))
            else:
                print(f"[WARN] ไม่สามารถดึง pose จาก: {imgfile}")
        if features_list:
            bank[label] = np.mean(features_list, axis=0).tolist() 
            print(f"[INFO] สกัดฟีเจอร์สำเร็จ: {label} ({len(features_list)} รูป)")
        else:
            print(f"[ERROR] ไม่มีข้อมูลเพียงพอสำหรับ {label}")
    np.save("features.npy", bank)
    print("[INFO] บันทึกฐานข้อมูลฟีเจอร์แล้ว (features.npy)")

# ===== ฟังก์ชันจำแนกบุคคล =====
def predict_identity(testfiles):
    feature_db = np.load("features.npy", allow_pickle=True).item()
    for testfile in testfiles:
        test_points = extract_pose_points(testfile, visualize=True)
        if not test_points:
            print(f"[ERROR] ไม่พบ pose ในภาพ: {testfile}")
            continue
        test_vec = bone_vector_lengths(test_points)
        scores = {name: np.linalg.norm(np.array(test_vec) - np.array(vec)) for name, vec in feature_db.items()}
        predicted = min(scores, key=scores.get)

        print("\n=== ผลการทำนาย ===")
        print(f"ภาพ: {testfile}")
        for name, val in scores.items():
            print(f"{name}: ระยะ = {val:.4f}")
        print(f">>> คาดว่าเป็น: {predicted}\n")

# ===== เริ่มทำงาน =====
if __name__ == "__main__":
    build_feature_set()
    test_images = ["test1.jpg", "test2.jpg", "test3.jpg"]
    predict_identity(test_images)

