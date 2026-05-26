import { Table, Tag, Tooltip } from "antd";
import { TrophyOutlined } from "@ant-design/icons";

function formatPct(v) {
  return `${Number(v).toFixed(2)}%`;
}

function findBestIndices(rows, key) {
  let best = -Infinity;
  let idx = -1;
  rows.forEach((r, i) => {
    const v = Number(r.best_metrics?.[key] ?? 0);
    if (v > best) {
      best = v;
      idx = i;
    }
  });
  return idx;
}

export default function MetricsTable({ runs }) {
  const data = (runs || []).map((r) => ({ key: r.run_id, ...r }));

  const bestIdx = {
    box_map50: findBestIndices(data, "box_map50"),
    box_map50_95: findBestIndices(data, "box_map50_95"),
    mask_map50: findBestIndices(data, "mask_map50"),
    mask_map50_95: findBestIndices(data, "mask_map50_95"),
    score_best: (() => {
      let best = -Infinity;
      let idx = -1;
      data.forEach((r, i) => {
        if (r.score_best > best) {
          best = r.score_best;
          idx = i;
        }
      });
      return idx;
    })()
  };

  const renderMetric = (key) => (val, _row, index) =>
    bestIdx[key] === index ? (
      <Tooltip title="该列最优">
        <span className="metric-cell-best">
          <TrophyOutlined style={{ marginRight: 4 }} />
          {formatPct(val)}
        </span>
      </Tooltip>
    ) : (
      <span>{formatPct(val)}</span>
    );

  const columns = [
    {
      title: "模型",
      dataIndex: "display_name",
      key: "display_name",
      render: (v) => <strong style={{ color: "var(--text-base)" }}>{v}</strong>,
      fixed: "left",
      width: 200
    },
    {
      title: "状态",
      dataIndex: "status",
      key: "status",
      width: 90,
      render: (s) =>
        s === "finished" ? (
          <Tag color="cyan">完整 120 ep</Tag>
        ) : (
          <Tag color="orange">未跑满</Tag>
        )
    },
    {
      title: "Box mAP50",
      key: "box_map50",
      width: 130,
      render: (_, r, i) => renderMetric("box_map50")(r.best_metrics.box_map50, r, i),
      sorter: (a, b) => a.best_metrics.box_map50 - b.best_metrics.box_map50
    },
    {
      title: "Box mAP50-95",
      key: "box_map50_95",
      width: 150,
      render: (_, r, i) => renderMetric("box_map50_95")(r.best_metrics.box_map50_95, r, i),
      sorter: (a, b) => a.best_metrics.box_map50_95 - b.best_metrics.box_map50_95
    },
    {
      title: "Mask mAP50",
      key: "mask_map50",
      width: 130,
      render: (_, r, i) => renderMetric("mask_map50")(r.best_metrics.mask_map50, r, i),
      sorter: (a, b) => a.best_metrics.mask_map50 - b.best_metrics.mask_map50
    },
    {
      title: "Mask mAP50-95",
      key: "mask_map50_95",
      width: 150,
      render: (_, r, i) => renderMetric("mask_map50_95")(r.best_metrics.mask_map50_95, r, i),
      sorter: (a, b) => a.best_metrics.mask_map50_95 - b.best_metrics.mask_map50_95
    },
    {
      title: "综合得分",
      dataIndex: "score_best",
      key: "score_best",
      width: 120,
      render: (val, _r, i) =>
        bestIdx.score_best === i ? (
          <Tooltip title="综合最优 (Box+Mask mAP50-95)">
            <span className="metric-cell-best">
              <TrophyOutlined style={{ marginRight: 4 }} />
              {Number(val).toFixed(2)}
            </span>
          </Tooltip>
        ) : (
          Number(val).toFixed(2)
        ),
      sorter: (a, b) => a.score_best - b.score_best,
      defaultSortOrder: "descend"
    }
  ];

  return (
    <Table
      columns={columns}
      dataSource={data}
      pagination={false}
      size="middle"
      scroll={{ x: 980 }}
      style={{ background: "transparent" }}
    />
  );
}
