import { Button, Space, Tag, Typography } from "antd";
import {
  FilePdfOutlined,
  GithubOutlined,
  PlayCircleOutlined,
  CodeOutlined
} from "@ant-design/icons";
import { Link } from "react-router-dom";

const { Title, Paragraph } = Typography;

export default function HeroSection() {
  return (
    <section
      style={{
        position: "relative",
        padding: "3.2rem 2rem 3rem",
        marginBottom: "2.4rem",
        borderRadius: 24,
        overflow: "hidden",
        background:
          "linear-gradient(135deg, rgba(22,119,255,0.10) 0%, rgba(255,122,69,0.06) 50%, rgba(245,247,250,0.6) 100%)",
        border: "1px solid rgba(0,0,0,0.10)",
        boxShadow: "0 30px 80px rgba(22,119,255,0.06)"
      }}
    >
      <div
        style={{
          position: "absolute",
          inset: 0,
          background:
            "radial-gradient(circle at 80% 20%, rgba(22,119,255,0.18), transparent 40%), radial-gradient(circle at 10% 90%, rgba(255,122,69,0.12), transparent 38%)",
          pointerEvents: "none"
        }}
      />
      <div style={{ position: "relative" }}>
        <Space size="small" wrap style={{ marginBottom: 12 }}>
          <Tag color="cyan">Graduation Project · 2026</Tag>
          <Tag color="orange">YOLOv8-seg · Instance Segmentation</Tag>
          <Tag color="blue">Low-light · Traffic Sign</Tag>
        </Space>

        <Title level={1} style={{ margin: 0, color: "var(--text-base)", fontSize: "2.1rem", letterSpacing: "0.01em" }}>
          基于<span className="brand-glow"> 端到端低光增强 </span>与<span className="brand-glow"> 注意力优化 </span>的
          <br />
          夜间交通标志检测与实例分割
        </Title>
        <Paragraph style={{ marginTop: 8, color: "var(--text-secondary)", fontSize: "1rem", letterSpacing: "0.02em" }}>
          End-to-End Night-time Traffic Sign Detection &amp; Segmentation with EMA Attention and Wise-IoU Loss
        </Paragraph>

        <div style={{ marginTop: 12, color: "var(--text-secondary)" }}>
          <strong style={{ color: "var(--text-base)" }}>张智林</strong>
          <span style={{ margin: "0 0.5rem", opacity: 0.6 }}>·</span>
          <span>本科毕业设计</span>
          <span style={{ margin: "0 0.5rem", opacity: 0.6 }}>·</span>
          <span>2026</span>
        </div>

        <Paragraph style={{ marginTop: 18, color: "var(--text-secondary)", maxWidth: 820, lineHeight: 1.75 }}>
          针对夜间低照度场景下交通标志检测困难、小目标边界模糊的问题，本工作在 YOLOv8-seg 基础上引入
          <strong style={{ color: "var(--text-base)" }}> EMA 跨空间注意力</strong>、<strong style={{ color: "var(--text-base)" }}>Wise-IoU v3 动态聚焦损失</strong>
          以及 <strong style={{ color: "var(--text-base)" }}>Dice + Focal 混合分割损失</strong>，并通过完整消融实验验证三条改进线的独立贡献。
          数据集包含 34,212 张夜间图像、3 类交通标志，最终模型综合得分较基线提升 <strong style={{ color: "var(--primary)" }}>+0.26</strong>，分割 mAP50-95 达到 <strong style={{ color: "var(--primary)" }}>40.13%</strong>。
        </Paragraph>

        <Space size="middle" wrap style={{ marginTop: 22 }}>
          <Button type="primary" size="large" icon={<FilePdfOutlined />} disabled>
            论文 PDF
          </Button>
          <Button size="large" icon={<CodeOutlined />} href="https://github.com/" target="_blank" rel="noreferrer">
            源代码
          </Button>
          <Link to="/test">
            <Button size="large" icon={<PlayCircleOutlined />} type="default">
              在线 Demo
            </Button>
          </Link>
          <Button size="large" icon={<GithubOutlined />} href="https://github.com/" target="_blank" rel="noreferrer">
            GitHub
          </Button>
        </Space>
      </div>
    </section>
  );
}
