import { Layout } from "antd";
import { Navigate, Route, Routes } from "react-router-dom";
import SiteHeader from "./components/SiteHeader";
import HomePage from "./pages/HomePage";
import AlgorithmPage from "./pages/AlgorithmPage";
import GalleryPage from "./pages/GalleryPage";
import TestPage from "./pages/TestPage";
import RunsPage from "./pages/RunsPage";

export default function App() {
  return (
    <Layout className="app-shell" style={{ background: "transparent", minHeight: "100vh" }}>
      <SiteHeader />
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/algorithm" element={<AlgorithmPage />} />
        <Route path="/gallery" element={<GalleryPage />} />
        <Route path="/runs" element={<RunsPage />} />
        <Route path="/test" element={<TestPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <Layout.Footer
        style={{
          textAlign: "center",
          background: "transparent",
          color: "var(--text-muted)",
          padding: "1.4rem 1rem 2rem",
          fontSize: "0.84rem"
        }}
      >
        © 2026 张智林 · 基于 Ultralytics YOLOv8 构建 · 论文配套站点
      </Layout.Footer>
    </Layout>
  );
}
