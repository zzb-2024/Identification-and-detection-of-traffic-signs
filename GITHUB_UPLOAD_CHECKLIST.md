# GitHub 上传清单

本项目还不是 Git 仓库。上传前可以在项目根目录执行 `git init`，再按本文清单添加文件。

## 必须上传

这些文件组成可复现的源码、前后端演示和项目说明：

```text
.gitignore
.gitattributes
README.md
requirements.txt
GITHUB_UPLOAD_CHECKLIST.md
backend/README.md
backend/requirements.txt
backend/app/**/*.py
backend/app/data/gallery/*.jpg
frontend-react/.env.example
frontend-react/README.md
frontend-react/index.html
frontend-react/package.json
frontend-react/package-lock.json
frontend-react/vite.config.js
frontend-react/src/**
models/*.yaml
scripts/*.py
dataset/data.yaml
dataset/README_数据集放置说明.txt
docs/**/*.md
docs/figures/**
docs/screenshots/**
runs-clean/README.md
runs-clean/*/results.csv
runs-clean/*/results.png
pretrained/README.md
```

如果只想提交必要源码，可使用：

```bash
git add .gitignore .gitattributes README.md requirements.txt GITHUB_UPLOAD_CHECKLIST.md
git add backend/README.md backend/requirements.txt backend/app frontend-react/.env.example frontend-react/README.md frontend-react/index.html frontend-react/package.json frontend-react/package-lock.json frontend-react/vite.config.js frontend-react/src
git add models scripts dataset/data.yaml "dataset/README_数据集放置说明.txt" docs/*.md docs/figures docs/screenshots pretrained/README.md runs-clean/README.md
git add runs-clean/*/results.csv runs-clean/*/results.png
```

## 不要普通提交

以下内容体积大、可再生成，或只属于本机环境，默认应由 `.gitignore` 排除：

```text
dataset/images/
dataset/labels/
dataset/labels_bbox_backup/
*.pt
*.pth
pretrained/*.pt
best_models/
runs-clean/*/weights/
runs-clean/*/train_batch*.jpg
runs-clean/*/val_batch*.jpg
runs-clean/*/*_curve.png
runs-clean/*/confusion_matrix*.png
runs-clean/*/labels.jpg
_archive/
frontend-react/node_modules/
frontend-react/dist/
.vendor/
__pycache__/
.idea/
.claude/
backend/app/data/uploads/
backend/app/data/outputs/
backend/app/data/ultralytics/
项目根目录下的论文初稿、实习报告、简历说明等个人文档
```

## 大文件怎么处理

训练和在线推理需要权重文件，但不建议直接普通提交到 GitHub：

```text
runs-clean/<实验ID>/weights/best.pt
pretrained/yolov8n.pt
pretrained/yolov8n-seg.pt
pretrained/yolo11n.pt
pretrained/yolo11n-seg.pt
```

推荐做法：

1. 放到 GitHub Releases、网盘或对象存储，并在 README 中写明下载地址。
2. 如果一定要纳入仓库，使用 Git LFS 管理 `*.pt`、`*.pth`。
3. 保持本地路径与代码一致：在线推理权重放在 `runs-clean/<实验ID>/weights/best.pt`。

## 已发现的上传前风险

- `dataset/data.yaml` 已改成相对路径，避免暴露本机盘符并方便他人复现。
- 多个训练脚本里仍有 `D:\Anaconda\envs\tsr` 这类本机 Conda 路径；公开仓库可保留为本机运行记录，但更推荐后续改成读取 `CONDA_PREFIX` 或完全依赖用户自己的 Python 环境。
- 多个训练脚本把 `PROJECT_ROOT` 设为 `scripts` 目录本身，迁移后可能需要改成项目根目录；如果要让别人直接训练，建议后续统一修正脚本路径。
- 后端训练记录页依赖 `runs-clean/*/results.csv` 和 `results.png`，这些轻量文件建议上传；权重和完整训练图片不上传。
- 在线测试页依赖权重文件。没有权重时接口会正常启动，但模型会显示不可用。
