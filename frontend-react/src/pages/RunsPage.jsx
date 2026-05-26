import { useEffect, useState } from "react";
import { Alert, Button, Card, Col, Row, Select, Skeleton, Table, Tabs } from "antd";
import { DownloadOutlined } from "@ant-design/icons";
import PageContainer, { PageSection } from "../components/PageContainer";
import { getRunsSummary, getRunAssets, toAssetUrl } from "../api/client";

function CsvTable({ csvUrl }) {
  const [rows, setRows] = useState(null);
  const [cols, setCols] = useState([]);

  useEffect(() => {
    if (!csvUrl) return;
    fetch(toAssetUrl(csvUrl))
      .then((r) => r.text())
      .then((text) => {
        const lines = text.trim().split("\n");
        const headers = lines[0].split(",").map((h) => h.trim());
        setCols(
          headers.map((h) => ({
            title: <span style={{ fontSize: "0.72rem", whiteSpace: "nowrap" }}>{h}</span>,
            dataIndex: h,
            key: h,
            width: 90,
            render: (v) => (
              <span style={{ fontSize: "0.75rem", fontFamily: "monospace" }}>
                {isNaN(v) ? v : Number(v).toFixed(4)}
              </span>
            ),
          }))
        );
        setRows(
          lines.slice(1).map((line, i) => {
            const vals = line.split(",");
            const row = { key: i };
            headers.forEach((h, j) => { row[h] = vals[j]?.trim() ?? ""; });
            return row;
          })
        );
      });
  }, [csvUrl]);

  if (!rows) return <Skeleton active />;
  return (
    <Table
      columns={cols}
      dataSource={rows}
      size="small"
      pagination={{ pageSize: 20, size: "small" }}
      scroll={{ x: "max-content", y: 400 }}
      style={{ fontSize: "0.75rem" }}
    />
  );
}

export default function RunsPage() {
  const [runs, setRuns] = useState([]);
  const [runId, setRunId] = useState("");
  const [assets, setAssets] = useState(null);
  const [loading, setLoading] = useState(true);
  const [assetsLoading, setAssetsLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getRunsSummary()
      .then((res) => {
        const sorted = [...res.runs].sort((a, b) => b.score_best - a.score_best);
        setRuns(sorted);
        if (sorted.length > 0) setRunId(sorted[0].run_id);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!runId) return;
    setAssetsLoading(true);
    setAssets(null);
    getRunAssets(runId)
      .then(setAssets)
      .catch(() => setAssets(null))
      .finally(() => setAssetsLoading(false));
  }, [runId]);

  const selected = runs.find((r) => r.run_id === runId);

  const tabs = assets
    ? [
        assets.results_png_url && {
          key: "png",
          label: "训练曲线图",
          children: (
            <img src={toAssetUrl(assets.results_png_url)} alt="results" style={{ width: "100%", borderRadius: 8 }} />
          ),
        },
        assets.results_csv_url && {
          key: "csv",
          label: "训练数据 CSV",
          children: (
            <>
              <div style={{ marginBottom: 10, textAlign: "right" }}>
                <Button
                  icon={<DownloadOutlined />}
                  href={toAssetUrl(assets.results_csv_url)}
                  download={`${runId}_results.csv`}
                  size="small"
                >
                  下载 CSV
                </Button>
              </div>
              <CsvTable csvUrl={assets.results_csv_url} />
            </>
          ),
        },
      ].filter(Boolean)
    : [];

  return (
    <PageContainer>
      <PageSection eyebrow="Training Records" title="训练记录" desc="查看每个实验的训练曲线图和完整 CSV 数据。">
        {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 14 }} />}
        {loading ? (
          <Skeleton active />
        ) : (
          <>
            <Select
              value={runId}
              onChange={setRunId}
              size="large"
              style={{ width: "100%", marginBottom: 20 }}
              options={runs.map((r) => ({ value: r.run_id, label: r.display_name }))}
            />
            {selected && (
              <Row gutter={[16, 16]} style={{ marginBottom: 20 }}>
                {[
                  ["Box mAP50", `${selected.best_metrics.box_map50}%`],
                  ["Box mAP50-95", `${selected.best_metrics.box_map50_95}%`],
                  ["Mask mAP50", `${selected.best_metrics.mask_map50}%`],
                  ["Mask mAP50-95", `${selected.best_metrics.mask_map50_95}%`],
                ].map(([label, val]) => (
                  <Col xs={12} sm={6} key={label}>
                    <Card variant="borderless" size="small">
                      <div style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{label}</div>
                      <div style={{ color: "var(--primary)", fontSize: "1.2rem", fontWeight: 700 }}>{val}</div>
                    </Card>
                  </Col>
                ))}
              </Row>
            )}
            <Card variant="borderless">
              {assetsLoading ? (
                <Skeleton active />
              ) : tabs.length > 0 ? (
                <Tabs items={tabs} size="large" />
              ) : (
                <div style={{ color: "var(--text-muted)", padding: "1rem" }}>暂无训练资产</div>
              )}
            </Card>
          </>
        )}
      </PageSection>
    </PageContainer>
  );
}
