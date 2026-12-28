# 视觉地理定位研究资料

当前 Sensors 稿件仍在 ../paper_draft。本目录独立维护后续选题、可选实验与公开资源，不改变现有仿真配置。

- [数据集与获取说明](datasets.md)
- [对比论文与评价口径](papers.md)
- [分篇投稿计划](publication_plan.md)
- [下载脚本](download.py)

在仓库根目录运行以下命令。默认只预览来源，增加 --fetch 才下载。推荐将大文件放在独立数据盘。

```powershell
python research/download.py
python research/download.py batvik-loader --fetch
python research/download.py batvik-dem batvik-ortho --dest D:/GeoData --fetch
python research/download.py batvik --dest D:/GeoData --fetch
python research/download.py ltc --manifest "$HOME/AppData/Local/Temp/opencode/trailfix-ltc/suburb_summer_11s/inputs.json" --dest D:/GeoData --fetch
python research/download.py geoid --fetch
```

默认目录为 research/downloads，已排除出 Git。脚本不解压、不覆盖不同内容的已有文件。每次下载生成 SHA-256 记录。除高程网格外，哈希用于本地复核，不代表作者认证。下载中断后重新执行命令会重新下载该包。Dropbox 整包下载若受限，请使用数据集页面分批获取。
