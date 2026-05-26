import { useMemo } from "react";
import ReactECharts from "echarts-for-react";
import { palette } from "../theme";

const RUN_COLORS = ["#1677ff", "#ff7a45", "#4096ff", "#9ddaf6", "#f5b24f"];

const INDICATOR_KEYS = [
  { key: "box_map50", name: "Box mAP50" },
  { key: "box_map50_95", name: "Box mAP50-95" },
  { key: "mask_map50", name: "Mask mAP50" },
  { key: "mask_map50_95", name: "Mask mAP50-95" }
];

export default function ModelRadarChart({ runs }) {
  const option = useMemo(() => {
    const arr = runs || [];
    const indicators = INDICATOR_KEYS.map(({ key, name }) => {
      const max = Math.max(50, ...arr.map((r) => Number(r.best_metrics?.[key] ?? 0))) * 1.05;
      return { name, max: Math.ceil(max) };
    });

    const series = [
      {
        type: "radar",
        emphasis: { focus: "series" },
        symbolSize: 6,
        lineStyle: { width: 2 },
        areaStyle: { opacity: 0.12 },
        data: arr.map((r, i) => ({
          name: r.display_name,
          value: INDICATOR_KEYS.map(({ key }) => Number(r.best_metrics?.[key] ?? 0)),
          itemStyle: { color: RUN_COLORS[i % RUN_COLORS.length] }
        }))
      }
    ];

    return {
      backgroundColor: "transparent",
      tooltip: {
        backgroundColor: "#FFFFFF",
        borderColor: "rgba(120,180,220,0.3)",
        textStyle: { color: palette.textBase }
      },
      legend: {
        top: 4,
        textStyle: { color: palette.textSecondary },
        icon: "roundRect"
      },
      radar: {
        indicator: indicators,
        center: ["50%", "55%"],
        radius: "65%",
        splitNumber: 4,
        axisName: {
          color: palette.textSecondary,
          fontSize: 12
        },
        splitLine: { lineStyle: { color: "rgba(0,0,0,0.10)" } },
        splitArea: {
          areaStyle: { color: ["rgba(22,119,255,0.04)", "rgba(22,119,255,0.02)"] }
        },
        axisLine: { lineStyle: { color: "rgba(0,0,0,0.12)" } }
      },
      series
    };
  }, [runs]);

  return (
    <div className="glass-card">
      <ReactECharts option={option} style={{ height: 380, width: "100%" }} opts={{ renderer: "canvas" }} />
    </div>
  );
}
