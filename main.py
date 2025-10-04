import cv2 as cv
import os
import numpy as np  # 添加缺失的NumPy导入
import time  # 确保time模块已导入


def main():
    # 模型路径配置（人脸+眼睛）
    data_dir = os.path.join(os.path.dirname(cv.__file__), "data")
    model_paths = {
        "face": os.path.join(data_dir, "haarcascade_frontalface_default.xml"),
        "eye": os.path.join(data_dir, "haarcascade_eye.xml"),
        "profileface": os.path.join(data_dir, "haarcascade_profileface.xml")
    }

    # 加载模型
    cascades = {}
    for name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"警告：未找到{name}模型 -> {path}")
            continue
        cascade = cv.CascadeClassifier(path)
        if cascade.empty():
            print(f"{name}模型加载失败")
        else:
            cascades[name] = cascade

    if "face" not in cascades:
        print("错误：必需的人脸模型加载失败")
        return

    # 打开摄像头
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

    # 设置摄像头参数优化
    cap.set(cv.CAP_PROP_FPS, 30)
    cap.set(cv.CAP_PROP_AUTOFOCUS, 1)
    cap.set(cv.CAP_PROP_BRIGHTNESS, 128)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("人脸与眼睛识别启动，按 'q' 退出, 按 'p' 暂停")

    # 性能监控变量
    frame_count = 0
    start_time = time.time()
    fps = 0
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("无法获取图像，退出")
                break

            # 性能计算
            frame_count += 1
            if time.time() - start_time >= 1.0:
                fps = frame_count
                frame_count = 0
                start_time = time.time()

            # 镜像翻转+转灰度
            frame = cv.flip(frame, 1)
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            # 图像预处理 - 增强对比度
            clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            # 轻度高斯模糊减少噪声
            gray = cv.GaussianBlur(gray, (3, 3), 0)

            # 1. 多模型人脸检测
            faces = []

            # 正面人脸检测
            frontal_faces = cascades["face"].detectMultiScale(
                gray,
                scaleFactor=1.05,  # 降低缩放比例，提高检测精度
                minNeighbors=6,  # 增加邻居数量，减少误检
                minSize=(60, 60),  # 调整最小尺寸
                flags=cv.CASCADE_SCALE_IMAGE
            )
            faces.extend(frontal_faces)

            # 侧面人脸检测（如果模型可用）
            if "profileface" in cascades:
                profile_faces = cascades["profileface"].detectMultiScale(
                    gray,
                    scaleFactor=1.05,
                    minNeighbors=5,
                    minSize=(60, 60),
                    flags=cv.CASCADE_SCALE_IMAGE
                )
                faces.extend(profile_faces)

            # 人脸区域过滤和合并
            filtered_faces = []
            for (x, y, w, h) in faces:
                # 过滤不合理的人脸尺寸（基于图像大小）
                if w < 60 or h < 60 or w > 300 or h > 300:
                    continue

                # 检查是否与已有人脸重叠
                overlapping = False
                for (fx, fy, fw, fh) in filtered_faces:
                    # 计算重叠面积
                    dx = min(x + w, fx + fw) - max(x, fx)
                    dy = min(y + h, fy + fh) - max(y, fy)
                    if dx > 0 and dy > 0:
                        overlapping = True
                        break

                if not overlapping:
                    filtered_faces.append((x, y, w, h))

            # 处理检测到的人脸
            for (x, y, w, h) in filtered_faces:
                # 提取人脸区域
                face_roi_gray = gray[y:y + h, x:x + w]
                face_roi_color = frame[y:y + h, x:x + w]

                # 跳过空区域
                if face_roi_gray.size == 0:
                    continue

                # 2. 绘制优化的人脸轮廓
                # 使用自适应阈值替代Canny，更稳定
                _, binary = cv.threshold(face_roi_gray, 0, 255,
                                         cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

                # 形态学操作去除噪声
                kernel = np.ones((3, 3), np.uint8)  # 现在可以正确使用np
                binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)

                # 查找轮廓
                contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL,
                                              cv.CHAIN_APPROX_SIMPLE)

                # 绘制主要轮廓
                for cnt in contours:
                    area = cv.contourArea(cnt)
                    if area > max(100, w * h * 0.05):  # 动态面积阈值
                        # 轮廓简化
                        epsilon = 0.01 * cv.arcLength(cnt, True)
                        approx = cv.approxPolyDP(cnt, epsilon, True)
                        cv.drawContours(face_roi_color, [approx], -1, (255, 0, 0), 2)

                # 添加人脸标签和置信度指示
                cv.putText(frame, "Face", (x, y - 10),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                # 绘制人脸边界框（半透明填充）
                overlay = frame.copy()
                cv.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), -1)
                cv.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
                cv.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                # 3. 检测眼睛（只在人脸的上半部分检测）
                eye_roi_gray = face_roi_gray[:int(h * 0.6)]  # 扩大眼睛检测区域
                eyes = cascades["eye"].detectMultiScale(
                    eye_roi_gray,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(25, 25)  # 调整最小眼睛尺寸
                )

                for (ex, ey, ew, eh) in eyes:
                    # 绘制眼睛矩形（绿色）
                    cv.rectangle(face_roi_color, (ex, ey), (ex + ew, ey + eh),
                                 (0, 255, 0), 2)
                    cv.putText(face_roi_color, "Eye", (ex, ey - 5),
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 显示性能信息
            cv.putText(frame, f"FPS: {fps}", (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv.putText(frame, f"Faces: {len(filtered_faces)}", (10, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # 添加状态提示
            status = "Running" if not paused else "Paused"
            cv.putText(frame, f"Status: {status}", (10, frame.shape[0] - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 显示画面
        cv.imshow("Face & Eye Recognition", frame)

        # 键盘控制
        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("暂停" if paused else "继续")
        elif key == ord('c') and not paused:
            # 保存当前帧
            cv.imwrite(f"face_capture_{int(time.time())}.jpg", frame)
            print("图像已保存")

    # 释放资源
    cap.release()
    cv.destroyAllWindows()
    print("程序已退出")


if __name__ == "__main__":
    main()