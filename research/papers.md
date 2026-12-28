# 对比论文与评价口径

## 第一篇直接基准

Schleiss 等，2026，ECCV，[Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments](https://doi.org/10.1007/978-3-032-37261-1_7) · [作者项目页](https://hlzmnhnry.github.io/publications/ltc)

优先选 SE2-LoFTR 作为同帧对照。记录地图裁剪范围、旋转搜索、先验、DSM、PnP 和查询失败。按全部查询计算三维平移与旋转联合召回率 R@5 m/5°。将单帧和历史辅助分行。原文人工地表、森林、水域的 66.1%、33.3%、20.0% 仅作地类参考，不能从本项目短窗口计算领先幅度。最终融合水平 RMSE 单列。

## 第二篇候选

Kinnari、Verdoja、Kyrki，2022，IEEE RA-L，[Season-Invariant GNSS-Denied Visual Localization for UAVs](https://doi.org/10.1109/LRA.2022.3191038) · [公开稿](https://arxiv.org/abs/2110.01967)

夏季地图对应秋季飞行，使用真值位置与 DEM 正射校正。三组飞行约 2 km 后的平均误差为 26.5、29.1、30.6 m。只有数据、初始化、正射条件和评价距离一致时才做定量排名。短时 RMSE 不可替代该指标。

Thomas 等，[SOS-Match: Segmentation for Open-Set Robust Correspondence Search and Robot Localization in Unstructured Environments](https://arxiv.org/abs/2401.04791) · [项目与数据](https://acl.mit.edu/SOS-Match/)

关注自然场景分割、对象对应及局部地图配准。先验证 Batvik 航线重叠和坐标系，再决定用配准误差或绝对定位误差。

## 工程背景

[UAV Navigation VNS01 厂商说明](https://www.uavnavigation.com/company/news-and-events/uav-navigation-grupo-oesia-enhances-its-vns01-visual-navigation-system)只作第三篇应用背景。厂商有利条件下约 30 m 的表述没有统一 RMSE 协议，不参与学术排名。
