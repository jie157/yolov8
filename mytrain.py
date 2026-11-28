# -*- coding: utf-8 -*-
import os
from ultralytics import YOLO


if __name__ == '__main__':

    # 1. 加载 YOLO11n 预训练权重
    model = YOLO(
        r"D:\deeplearing\ultralytics-8.4.163\yolo11n.pt"
    )

    # 2. 训练模型
    model.train(
        # 新数据集配置文件
        data=r"D:\deeplearing\ultralytics-8.4.163\datasets\chinese_character\data.yaml",

        # 图片尺寸
        imgsz=640,

        # 显存设置
        batch=2,
        device='0',
        amp=True,

        # 训练轮数
        epochs=150,
        patience=30,

        # 数据增强
        mosaic=0.2,
        close_mosaic=10,

        # 内存设置
        cache=False,
        workers=0,

        # 优化器
        optimizer='AdamW',
        lr0=0.002,

        # 训练任务设置
        pretrained=True,
        single_cls=False,

        # 保存设置
        project=r"D:\deeplearing\ultralytics-8.4.163\runs\detect",
        name='ancient_char_v3',
        exist_ok=True,
    )
