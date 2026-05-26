# Backend API（FastAPI）

## 安装
```bash
cd backend
pip install -r requirements.txt
```

## 启动
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## 关键接口
- `GET /api/health`
- `GET /api/models`
- `GET /api/runs/summary`
- `GET /api/gallery`
- `POST /api/infer/image`

## 静态资源
- 上传图：`/media/uploads/...`
- 推理输出：`/media/outputs/...`
- 展示样例：`/media/gallery/...`
