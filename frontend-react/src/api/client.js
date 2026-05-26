// 默认空串：dev 走 vite proxy（vite.config.js 把 /api、/media 转发到后端）；
// 生产部署如果后端在不同 origin，可在 .env 里设 VITE_API_BASE_URL=https://your-backend
const rawBase = import.meta.env.VITE_API_BASE_URL ?? "";
export const API_BASE_URL = rawBase.replace(/\/$/, "");

function withBase(path) {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE_URL}${path}`;
}

async function requestJson(path, options = {}) {
  const response = await fetch(withBase(path), options);
  if (!response.ok) {
    let errorText = `请求失败: ${response.status}`;
    try {
      const payload = await response.json();
      if (payload?.detail) {
        errorText = payload.detail;
      }
    } catch {
      // ignore JSON parse errors
    }
    throw new Error(errorText);
  }
  return response.json();
}

export function toAssetUrl(path) {
  return withBase(path);
}

export function getModels() {
  return requestJson("/api/models");
}

export function getRunsSummary() {
  return requestJson("/api/runs/summary");
}

export function getRunCurve(runId) {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}/curve`);
}

export function getRunAssets(runId) {
  return requestJson(`/api/runs/${encodeURIComponent(runId)}/assets`);
}

export function getGallery() {
  return requestJson("/api/gallery");
}

export async function inferImage({ imageFile, modelId, conf, iou, imgsz }) {
  const formData = new FormData();
  formData.append("image", imageFile);
  formData.append("model_id", modelId);
  formData.append("conf", String(conf));
  formData.append("iou", String(iou));
  formData.append("imgsz", String(imgsz));
  return requestJson("/api/infer/image", {
    method: "POST",
    body: formData
  });
}
