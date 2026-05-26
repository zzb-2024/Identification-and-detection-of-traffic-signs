import { useEffect, useMemo, useState } from "react";
import { Empty, Radio, Space, Spin, Alert } from "antd";
import ReactECharts from "echarts-for-react";
import { getRunCurve } from "../api/client";
import { palette } from "../theme";

const RUN_COLORS = ["#1677ff", "#ff7a45", "#4096ff", "#9ddaf6", "#f5b24f"];

const METRIC_OPTIONS = [
  { value: "box_map50", label: "Box mAP50" },
  { value: "box_map50_95", label: "Box mAP50-95" },
  { value: "mask_map50", label: "Mask mAP50" },
  { value: "mask_map50_95", label: "Mask mAP50-95" }
];

export default function TrainingCurveChart({ runs }) {
  const [metric, setMetric] = useState("mask_map50_95");
  const [curves, setCurves] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!runs || runs.length === 0) return;
    let cancelled = false;
    setLoading(true);
    Promise.all(
      runs.map((r) =>
        getRunCurve(r.run_id)
          .then((data) => [r.run_id, data])
          .catch(() => [r.run_id, null])
      )
    )
      .then((entries) => {
        if (cancelled) return;
        const map = {};
        entries.forEach(([id, data]) => {
          if (data) map[id] = data;
        });
        setCurves(map);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "加载训练曲线失败");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runs]);

  const option = useMemo(() => {
    const series = [];
    const allEpochs = new Set();
    Object.values(curves).forEach((c) => c.points.forEach((p) => allEpochs.add(p.epoch)));
    const epochs = Array.from(allEpochs).sort((a, b) => a - b);

    Object.values(curves).forEach((c, i) => {
      const map = new Map(c.points.map((p) => [p.epoch, p[metric]]));
      series.push({
        name: c.display_name,
        type: "line",
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2.2 },
        itemStyle: { color: RUN_COLORS[i % RUN_COLORS.length] },
        emphasis: { focus: "series" },
        data: epochs.map((e) => map.get(e) ?? null)
      });
    });

    return {
      backgroundColor: "transparent",
      grid: { left: 56, right: 28, top: 60, bottom: 48 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#FFFFFF",
        borderColor: "rgba(120,180,220,0.3)",
        textStyle: { color: palette.textBase },
        valueFormatter: (v) => (v == null ? "-" : `${Number(v).toFixed(2)}%`)
      },
      legend: {
        top: 8,
        textStyle: { color: palette.textSecondary },
        icon: "roundRect"
      },
      xAxis: {
        type: "category",
        name: "Epoch",
        nameTextStyle: { color: palette.textMuted },
        data: epochs,
        axisLine: { lineStyle: { color: "rgba(0,0,0,0.15)" } },
        axisLabel: { color: palette.textMuted },
        splitLine: { show: false }
      },
      yAxis: {
        type: "value",
        name: METRIC_OPTIONS.find((m) => m.value === metric)?.label,
        nameTextStyle: { color: palette.textMuted },
        axisLabel: { color: palette.textMuted, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "rgba(0,0,0,0.06)" } }
      },
      series
    };
  }, [curves, metric]);

  if (!runs || runs.length === 0) {
    return <Empty description="暂无训练数据" />;
  }

  return (
    <div className="glass-card">
      <Space style={{ marginBottom: 12 }} wrap>
        <span style={{ color: "var(--text-secondary)", fontSize: "0.86rem" }}>指标：</span>
        <Radio.Group
          value={metric}
          onChange={(e) => setMetric(e.target.value)}
          options={METRIC_OPTIONS}
          optionType="button"
          buttonStyle="solid"
          size="small"
        />
      </Space>
      {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 12 }} />}
      <Spin spinning={loading}>
        <ReactECharts
          option={option}
          style={{ height: 380, width: "100%" }}
          notMerge
          opts={{ renderer: "canvas" }}
        />
      </Spin>
    </div>
  );
}
