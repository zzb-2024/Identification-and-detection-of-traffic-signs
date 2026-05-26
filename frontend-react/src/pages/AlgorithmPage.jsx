import { useEffect, useState } from "react";
import { Alert, Card, Col, Row, Skeleton, Tag, Timeline, Typography } from "antd";
import PageContainer, { PageSection } from "../components/PageContainer";
import PipelineDiagram from "../components/PipelineDiagram";
import MetricsTable from "../components/MetricsTable";
import TrainingCurveChart from "../components/TrainingCurveChart";
import { getRunsSummary } from "../api/client";

const { Paragraph } = Typography;

const improvements = [
  {
    code: "EMA",
    color: "cyan",
    title: "C2f-EMA 跨空间注意力",
    paper: "SOD-YOLOv8 (Sci. Rep. 2024)",
    where: "P4、P5 深层 C2f → C2f_EMA",
    why: "EMA 在 SOD-YOLOv8 横向对比实验中得分最高（44.2% > CA 43.9% > SE 42.9% > CBAM 42.3%），且仅引入 ~1.7% 参数增量。",
    impact: "Box mAP50-95 ↑ 至 73.90%，Mask mAP50-95 ↑ 至 35.83%（综合最优）。"
  },
  {
    code: "Wise-IoU",
    color: "orange",
    title: "Wise-IoU v3 动态聚焦回归损失",
    paper: "Wise-IoU (2023)",
    where: "Detect Head 回归分支：CIoU → Wise-IoU v3",
    why: "传统 IoU 系列对所有样本权重相同，对小目标欠拟合；Wise-IoU v3 通过 outlier-degree 动态聚焦，提升困难样本梯度。",
    impact: "Mask mAP50 突破 85.10%，Mask mAP50-95 达 40.13%（分割最强）。"
  },
  {
    code: "Dice+Focal",
    color: "geekblue",
    title: "Dice + Focal 混合分割损失",
    paper: "Unified Focal Loss (Yeung et al., 2022)",
    where: "Segment Head：BCE + Dice 混合损失",
    why: "解决正负样本不均衡（背景像素远多于目标像素），在保留原版 BCE 的基础上叠加权重为 2.0 的 Dice 辅助损失，直接优化掩码区域重叠度。",
    impact: "Box mAP50-95 提升至 73.98%（检测最强）。"
  }
];

const lessons = [
  { color: "red", text: "❌ CBAM 注意力：横向对比中排名最差，未采用。" },
  { color: "red", text: "❌ 删除 P2 高分辨率层：小目标性能显著下降，未采用。" },
  { color: "red", text: "❌ 单一 Dice 损失：训练不稳定，已替换为 Dice + Focal 混合。" },
  { color: "red", text: "❌ 全位置插入注意力：导致过拟合，仅在 P4/P5 深层选择性插入。" },
  { color: "green", text: "✅ 保留 P2：多论文一致验证对小目标关键。" },
  { color: "green", text: "✅ 端到端单阶段训练：避免分阶段权重不继承的问题。" }
];

export default function AlgorithmPage() {
  const [runs, setRuns] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    getRunsSummary()
      .then((res) => mounted && setRuns([...res.runs].sort((a, b) => b.score_best - a.score_best)))
      .catch((err) => mounted && setError(err.message || "读取指标失败"))
      .finally(() => mounted && setLoading(false));
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <PageContainer>
      <PageSection
        eyebrow="Algorithm · Detail"
        title="算法详解"
        desc="本页展开三条改进线的论文出处、插入位置与消融数据，并给出我们在调研过程中淘汰的失败方案，作为反向参考。"
      >
        <PipelineDiagram />
      </PageSection>

      <PageSection eyebrow="Three Improvements" title="三条改进线">
        <Row gutter={[16, 16]}>
          {improvements.map((it) => (
            <Col xs={24} lg={8} key={it.code}>
              <Card
                title={
                  <span>
                    <Tag color={it.color}>{it.code}</Tag>
                    <strong style={{ color: "var(--text-base)" }}>{it.title}</strong>
                  </span>
                }
                variant="borderless"
                style={{ height: "100%" }}
                styles={{ body: { padding: "1.1rem 1.2rem" } }}
              >
                <Paragraph style={{ marginBottom: 8, color: "var(--text-secondary)" }}>
                  <strong style={{ color: "var(--text-base)" }}>论文：</strong> {it.paper}
                </Paragraph>
                <Paragraph style={{ marginBottom: 8, color: "var(--text-secondary)" }}>
                  <strong style={{ color: "var(--text-base)" }}>插入位置：</strong> {it.where}
                </Paragraph>
                <Paragraph style={{ marginBottom: 8, color: "var(--text-secondary)" }}>
                  <strong style={{ color: "var(--text-base)" }}>动机：</strong> {it.why}
                </Paragraph>
                <Paragraph style={{ marginBottom: 0, color: "var(--primary)", fontWeight: 600 }}>
                  增益：{it.impact}
                </Paragraph>
              </Card>
            </Col>
          ))}
        </Row>
      </PageSection>

      <PageSection
        eyebrow="Ablation"
        title="消融实验对比"
        desc="五组运行的 best 指标横向对比，同时附 epoch 级训练收敛曲线。"
      >
        {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 14 }} />}
        {loading ? (
          <Skeleton active paragraph={{ rows: 6 }} />
        ) : (
          <>
            <div className="glass-card" style={{ padding: 12, marginBottom: 24 }}>
              <MetricsTable runs={runs} />
            </div>
            <TrainingCurveChart runs={runs} />
          </>
        )}
      </PageSection>

      <PageSection
        eyebrow="What Did Not Work"
        title="淘汰方案与教训"
        desc="基于论文调研与早期实验，我们确认以下方案在本任务上不带来收益（甚至掉点），作为反面参考。"
      >
        <div className="glass-card">
          <Timeline
            items={lessons.map((l) => ({
              color: l.color === "red" ? "#ff4d4f" : "#52c41a",
              children: <span style={{ color: "var(--text-secondary)" }}>{l.text}</span>
            }))}
          />
        </div>
      </PageSection>
    </PageContainer>
  );
}
