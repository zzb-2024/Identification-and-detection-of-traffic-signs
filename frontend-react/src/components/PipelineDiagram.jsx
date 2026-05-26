import { Tooltip } from "antd";

const NODE_W = 150;
const NODE_H = 64;
const GAP = 38;

const nodes = [
  { id: "input", title: "夜间图像", sub: "Input H×W×3", color: "#3a6378", desc: "16K+ 张夜间交通标志数据集，3 类目标。" },
  { id: "enhance", title: "低光增强", sub: "Optional", color: "#1f7da8", desc: "可选的端到端低光增强模块（探索性）。" },
  { id: "backbone", title: "YOLOv8 Backbone", sub: "C2f / SPPF", color: "#00a892", desc: "主干特征提取，输出 P3/P4/P5 多尺度特征。" },
  { id: "ema", title: "C2f-EMA", sub: "P4 / P5 注意力", color: "#1677ff", desc: "在深层（P4/P5）插入 EMA 跨空间注意力，仅 +1.7% 参数。" },
  { id: "head", title: "Detect / Seg Head", sub: "Wise-IoU + Dice·Focal", color: "#ff7a45", desc: "检测头使用 Wise-IoU v3 动态聚焦回归损失；分割头使用 Dice + Focal 混合损失。" },
  { id: "output", title: "BBox + Mask", sub: "Output", color: "#bf5c07", desc: "输出每个目标的边界框、类别、置信度与像素级 mask。" }
];

export default function PipelineDiagram() {
  const totalW = nodes.length * NODE_W + (nodes.length - 1) * GAP;
  const totalH = NODE_H + 36;

  return (
    <div className="glass-card" style={{ overflowX: "auto", padding: "1.6rem 1.4rem" }}>
      <svg
        viewBox={`0 0 ${totalW} ${totalH}`}
        preserveAspectRatio="xMidYMid meet"
        style={{ width: "100%", minWidth: 720, height: "auto", display: "block" }}
      >
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(22,119,255,0.7)" />
          </marker>
          {nodes.map((n) => (
            <linearGradient id={`grad-${n.id}`} key={n.id} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor={n.color} stopOpacity="0.95" />
              <stop offset="100%" stopColor={n.color} stopOpacity="0.55" />
            </linearGradient>
          ))}
        </defs>

        {nodes.map((n, i) => {
          if (i === nodes.length - 1) return null;
          const x1 = (i + 1) * NODE_W + i * GAP;
          const x2 = x1 + GAP;
          const y = NODE_H / 2 + 18;
          return (
            <line
              key={`line-${i}`}
              x1={x1}
              y1={y}
              x2={x2 - 4}
              y2={y}
              stroke="rgba(22,119,255,0.55)"
              strokeWidth="2"
              markerEnd="url(#arrow)"
            />
          );
        })}

        {nodes.map((n, i) => {
          const x = i * (NODE_W + GAP);
          const y = 18;
          return (
            <Tooltip key={n.id} title={n.desc} placement="bottom">
              <g style={{ cursor: "help" }}>
                <rect
                  x={x}
                  y={y}
                  width={NODE_W}
                  height={NODE_H}
                  rx={14}
                  ry={14}
                  fill={`url(#grad-${n.id})`}
                  stroke={n.color}
                  strokeOpacity="0.6"
                  strokeWidth="1.2"
                />
                <text
                  x={x + NODE_W / 2}
                  y={y + 26}
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontWeight="700"
                  fontSize="14"
                  fontFamily="Inter, PingFang SC, sans-serif"
                >
                  {n.title}
                </text>
                <text
                  x={x + NODE_W / 2}
                  y={y + 46}
                  textAnchor="middle"
                  fill="rgba(10,22,40,0.78)"
                  fontSize="11"
                  fontFamily="Inter, PingFang SC, sans-serif"
                >
                  {n.sub}
                </text>
              </g>
            </Tooltip>
          );
        })}
      </svg>
      <p style={{ margin: "0.8rem 0 0", color: "var(--text-secondary)", fontSize: "0.86rem", textAlign: "center" }}>
        Hover 节点可查看模块说明 · 改进点以霓虹青/暖橙突出
      </p>
    </div>
  );
}
