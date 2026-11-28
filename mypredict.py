from ultralytics import YOLO
import os

# 原图路径
image_path = r"C:\Users\ryj\Desktop\c2264a99940cc44037f249618a182636.jpg"

# 模型权重路径
model_path = r'D:\deeplearing\ultralytics-8.4.163\chinese_character.pt'

# 检查文件
print("原图存在：", os.path.exists(image_path))
print("模型存在：", os.path.exists(model_path))

# 加载模型
model = YOLO(model_path)

# 执行检测
results = model.predict(
    source=image_path,
    conf=0.01,
    imgsz=640,
    save=True,
    verbose=False
)

# 输出结果
r = results[0]

print("\n========== 检测结果 ==========")
print("图片尺寸（高, 宽）：", r.orig_shape)
print("检测框数量：", len(r.boxes))

if len(r.boxes) > 0:
    print("类别 ID：", r.boxes.cls.int().tolist())
    print("置信度：", r.boxes.conf.tolist())
    print("边界框坐标：")
    print(r.boxes.xyxy.tolist())

print("\n检测完成，查看终端输出的保存路径。")