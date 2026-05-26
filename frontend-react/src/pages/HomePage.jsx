import { useEffect, useState } from "react";
import { Alert, Skeleton } from "antd";
import PageContainer, { PageSection } from "../components/PageContainer";
import HeroSection from "../components/HeroSection";
import ContributionCards from "../components/ContributionCards";
import PipelineDiagram from "../components/PipelineDiagram";
import MetricsTable from "../components/MetricsTable";
import ModelRadarChart from "../components/ModelRadarChart";
import TrainingCurveChart from "../components/TrainingCurveChart";
import BibtexBlock from "../components/BibtexBlock";
import { getRunsSummary } from "../api/client";

export default function HomePage() {
  const [runs, setRuns] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    getRunsSummary()
      .then((res) => {
        if (!mounted) return;
        const sorted = [...res.runs].sort((a, b) => b.score_best - a.score_best);
        setRuns(sorted);
      })
      .catch((err) => mounted && setError(err.message || "读取指标失败"))
      .finally(() => mounted && setLoading(false));
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <PageContainer>
      <HeroSection />

      <PageSection
        eyebrow="Key Contributions"
        title="关键贡献"
        desc="基于 2024-2025 年最新论文调研，本项目在 YOLOv8-seg 基础上选择已验证有效的三条独立改进线，并通过完整消融实验量化各自的增益。"
      >
        <ContributionCards />
      </PageSection>

      <PageSection
        eyebrow="Method · Pipeline"
        title="方法概览"
        desc="端到端「夜间图像 → 主干特征 → EMA 注意力 → 检测/分割头」的完整推理路径。鼠标悬停节点可查看细节。"
      >
        <PipelineDiagram />
      </PageSection>

      <PageSection
        eyebrow="Quantitative Results"
        title="定量实验结果"
        desc="覆盖五组训练运行的最佳指标对比。各列最优值以霓虹青高亮，综合得分 = Box mAP50-95 + Mask mAP50-95。"
      >
        {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 14 }} />}
        {loading ? (
          <Skeleton active paragraph={{ rows: 6 }} />
        ) : (
          <div className="glass-card" style={{ padding: 12 }}>
            <MetricsTable runs={runs} />
          </div>
        )}
      </PageSection>

      <PageSection
        eyebrow="Multi-metric View"
        title="多指标雷达对比"
        desc="将四个核心指标投影到同一雷达图，一眼看出每个模型的强项与短板。"
      >
        {loading ? <Skeleton.Image active style={{ width: "100%", height: 320 }} /> : <ModelRadarChart runs={runs} />}
      </PageSection>

      <PageSection
        eyebrow="Convergence Curves"
        title="训练收敛曲线"
        desc="以 epoch 为横轴展示各模型在不同指标上的收敛行为。可切换关注的指标维度。"
      >
        {loading ? <Skeleton.Image active style={{ width: "100%", height: 320 }} /> : <TrainingCurveChart runs={runs} />}
      </PageSection>

      <PageSection eyebrow="Citation" title="BibTeX" desc="如本工作对你的研究/论文有所帮助，欢迎按以下格式引用。">
        <BibtexBlock />
      </PageSection>
    </PageContainer>
  );
}
