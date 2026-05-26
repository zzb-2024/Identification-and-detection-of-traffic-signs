import { Card, Col, Row, Tag, Typography } from "antd";
import {
  ThunderboltOutlined,
  AimOutlined,
  DotChartOutlined,
  BulbOutlined
} from "@ant-design/icons";

const { Paragraph } = Typography;

const items = [
  {
    icon: <ThunderboltOutlined />,
    color: "#1677ff",
    tag: "综合最优",
    title: "EMA 跨空间注意力",
    desc: "仅在 P4/P5 深层 C2f 插入 EMA 模块，强化跨通道与空间的特征聚合。",
    metric: "Box mAP50-95 73.90% · Mask mAP50-95 35.83%",
    paper: "SOD-YOLOv8 (2024)"
  },
  {
    icon: <AimOutlined />,
    color: "#ff7a45",
    tag: "分割最强",
    title: "Wise-IoU v3 损失",
    desc: "动态非单调聚焦的 IoU 回归损失，自动调整困难样本权重。",
    metric: "Mask mAP50 85.10% · Mask mAP50-95 40.13%",
    paper: "Wise-IoU (2023)"
  },
  {
    icon: <DotChartOutlined />,
    color: "#4096ff",
    tag: "检测最强",
    title: "Dice + Focal 混合损失",
    desc: "解决正负样本不均衡，强化小目标分割边界一致性。",
    metric: "Box mAP50-95 73.98%",
    paper: "PMC11941149 (2025)"
  },
  {
    icon: <BulbOutlined />,
    color: "#9ddaf6",
    tag: "探索性",
    title: "端到端低光增强",
    desc: "可学习的低光预增强模块，与检测头联合训练；本任务上未见显著增益，已记录为消融对照。",
    metric: "用于消融对照",
    paper: "YOLO-LLTS (2025)"
  }
];

export default function ContributionCards() {
  return (
    <Row gutter={[16, 16]}>
      {items.map((it) => (
        <Col xs={24} sm={12} lg={6} key={it.title}>
          <Card
            hoverable
            variant="borderless"
            style={{
              height: "100%",
              background:
                "linear-gradient(160deg, #FFFFFF 0%, #F5F7FA 100%)",
              border: "1px solid rgba(0,0,0,0.10)"
            }}
            styles={{ body: { padding: "1.2rem 1.1rem" } }}
          >
            <div
              style={{
                width: 44,
                height: 44,
                borderRadius: 12,
                background: `${it.color}22`,
                color: it.color,
                display: "grid",
                placeItems: "center",
                fontSize: 22,
                marginBottom: 12
              }}
            >
              {it.icon}
            </div>
            <Tag color={it.color === "#ff7a45" ? "orange" : it.color === "#9ddaf6" ? "blue" : "cyan"} style={{ marginBottom: 8 }}>
              {it.tag}
            </Tag>
            <h3 style={{ margin: "0 0 0.4rem", color: "var(--text-base)", fontSize: "1.05rem" }}>{it.title}</h3>
            <Paragraph style={{ margin: 0, color: "var(--text-secondary)", fontSize: "0.88rem", lineHeight: 1.6 }}>
              {it.desc}
            </Paragraph>
            <div
              style={{
                marginTop: 12,
                paddingTop: 12,
                borderTop: "1px dashed rgba(0,0,0,0.10)",
                color: it.color,
                fontSize: "0.82rem",
                fontWeight: 600
              }}
            >
              {it.metric}
            </div>
            <div style={{ marginTop: 6, color: "var(--text-muted)", fontSize: "0.76rem" }}>
              参考：{it.paper}
            </div>
          </Card>
        </Col>
      ))}
    </Row>
  );
}
