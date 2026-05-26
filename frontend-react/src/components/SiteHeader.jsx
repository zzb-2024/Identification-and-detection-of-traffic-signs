import { Layout, Space, Button } from "antd";
import { GithubOutlined, ExperimentOutlined } from "@ant-design/icons";
import { NavLink } from "react-router-dom";

const navItems = [
  { path: "/", label: "首页", end: true },
  { path: "/algorithm", label: "算法详解" },
  { path: "/gallery", label: "效果展示" },
  { path: "/runs", label: "训练记录" },
  { path: "/test", label: "在线测试" }
];

export default function SiteHeader() {
  return (
    <Layout.Header
      style={{
        position: "sticky",
        top: 0,
        zIndex: 50,
        height: 68,
        padding: "0 1.4rem",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        background: "rgba(255, 255, 255, 0.92)",
        borderBottom: "1px solid rgba(0,0,0,0.08)",
        backdropFilter: "blur(14px)"
      }}
    >
      <NavLink to="/" style={{ display: "flex", alignItems: "center", gap: 10, textDecoration: "none" }}>
        <div
          style={{
            width: 34,
            height: 34,
            borderRadius: 10,
            background: "linear-gradient(135deg, #1677ff, #ff7a45)",
            display: "grid",
            placeItems: "center",
            color: "#FFFFFF",
            fontWeight: 800
          }}
        >
          <ExperimentOutlined />
        </div>
        <div style={{ lineHeight: 1.1 }}>
          <div className="brand-glow" style={{ fontSize: "1rem", letterSpacing: "0.04em" }}>
            Night Vision AI
          </div>
          <div style={{ color: "var(--text-secondary)", fontSize: "0.72rem" }}>
            夜间交通标志识别 · 论文配套站点
          </div>
        </div>
      </NavLink>

      <Space size="middle" wrap>
        <nav style={{ display: "flex", gap: 4 }}>
          {navItems.map((item) => (
            <NavLink key={item.path} to={item.path} end={item.end}>
              {({ isActive }) => (
                <span
                  style={{
                    padding: "0.4rem 0.85rem",
                    borderRadius: 999,
                    fontSize: "0.9rem",
                    color: isActive ? "#FFFFFF" : "var(--text-secondary)",
                    background: isActive
                      ? "linear-gradient(135deg, #1677ff, #4096ff)"
                      : "transparent",
                    fontWeight: isActive ? 600 : 500,
                    transition: "all 0.2s"
                  }}
                >
                  {item.label}
                </span>
              )}
            </NavLink>
          ))}
        </nav>
        <Button
          type="default"
          icon={<GithubOutlined />}
          href="https://github.com/"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </Button>
      </Space>
    </Layout.Header>
  );
}
