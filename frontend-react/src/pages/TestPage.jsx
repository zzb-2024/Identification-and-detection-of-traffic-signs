import { useEffect, useMemo, useState } from "react";
import {
  Alert,
  App as AntApp,
  Button,
  Card,
  Col,
  Empty,
  Form,
  Progress,
  Row,
  Select,
  Skeleton,
  Slider,
  Statistic,
  Table,
  Tabs,
  Tag,
  Upload
} from "antd";
import { InboxOutlined, ThunderboltOutlined } from "@ant-design/icons";
import PageContainer, { PageSection } from "../components/PageContainer";
import { getModels, inferImage, toAssetUrl } from "../api/client";

const TAG_COLORS = ["cyan", "orange", "blue", "magenta", "green", "purple"];

export default function TestPage() {
  const { message } = AntApp.useApp();
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("");
  const [conf, setConf] = useState(0.25);
  const [iou, setIou] = useState(0.7);
  const [imgsz, setImgsz] = useState(640);
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [modelsLoading, setModelsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    setModelsLoading(true);
    getModels()
      .then((res) => {
        if (!mounted) return;
        // eslint-disable-next-line no-console
        console.log("[TestPage] /api/models =>", res);
        setModels(res.models || []);
        setModelId(res.default_model_id || "");
      })
      .catch((err) => {
        // eslint-disable-next-line no-console
        console.error("[TestPage] getModels failed:", err);
        if (mounted) setError(err.message || "读取模型列表失败");
      })
      .finally(() => {
        if (mounted) setModelsLoading(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : ""), [file]);

  async function handleSubmit() {
    setError("");
    setResult(null);
    if (!file) {
      message.warning("请先上传一张图片");
      return;
    }
    if (!modelId) {
      message.error("当前没有可用模型，请检查后端权重路径");
      return;
    }
    setLoading(true);
    try {
      const res = await inferImage({ imageFile: file, modelId, conf, iou, imgsz });
      setResult(res);
      message.success(`推理完成 · 检测 ${res.detection_count} 个目标 · ${res.inference_ms} ms`);
    } catch (err) {
      setError(err.message || "推理失败");
      message.error(err.message || "推理失败");
    } finally {
      setLoading(false);
    }
  }

  const detectionColumns = [
    {
      title: "类别",
      dataIndex: "class_name",
      key: "class_name",
      width: 80,
      render: (v, r) => (
        <Tag color={TAG_COLORS[r.class_id % TAG_COLORS.length]} style={{ margin: 0 }}>
          {v}
        </Tag>
      )
    },
    {
      title: "置信度",
      dataIndex: "confidence",
      key: "confidence",
      width: 130,
      render: (v) => (
        <Progress
          percent={Number((v * 100).toFixed(1))}
          size="small"
          strokeColor={{ "0%": "#1677ff", "100%": "#4096ff" }}
          format={(p) => <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>{p}%</span>}
        />
      ),
      sorter: (a, b) => a.confidence - b.confidence,
      defaultSortOrder: "descend"
    },
    {
      title: "坐标 (x1,y1 → x2,y2)",
      key: "bbox",
      render: (_, r) => (
        <span
          style={{
            fontFamily: '"JetBrains Mono", "Fira Code", Consolas, monospace',
            fontSize: "0.78rem",
            color: "var(--text-secondary)",
            whiteSpace: "nowrap"
          }}
        >
          ({Math.round(r.x1)}, {Math.round(r.y1)}) → ({Math.round(r.x2)}, {Math.round(r.y2)})
        </span>
      )
    }
  ];

  const resultTabs = result
    ? [
        {
          key: "overlay",
          label: "检测 + 分割叠加",
          children: <img src={toAssetUrl(result.overlay_image_url)} alt="叠加" style={imgStyle} />
        },
        {
          key: "original",
          label: "原图",
          children: <img src={toAssetUrl(result.original_image_url)} alt="原图" style={imgStyle} />
        },
        {
          key: "mask",
          label: "分割 Mask",
          children: <img src={toAssetUrl(result.mask_image_url)} alt="mask" style={imgStyle} />
        }
      ]
    : [];

  return (
    <PageContainer>
      <PageSection
        eyebrow="Online Inference"
        title="在线测试"
        desc="上传图片，选择模型与参数，实时获得检测框与实例分割叠加图。可用于答辩演示与边界场景调试。"
      >
        <Row gutter={[20, 20]}>
          <Col xs={24} lg={9}>
            <Card title="参数设置" variant="borderless">
              <Form layout="vertical">
                <Form.Item
                  label={
                    <span>
                      模型版本{" "}
                      <span style={{ color: "var(--text-muted)", fontWeight: 400, fontSize: "0.78rem" }}>
                        （已加载 {models.length} 个 · 可用 {models.filter((m) => m.available).length} 个）
                      </span>
                    </span>
                  }
                >
                  {modelsLoading ? (
                    <Skeleton.Input active block />
                  ) : models.length === 0 ? (
                    <Alert
                      type="error"
                      showIcon
                      title="未拿到模型列表"
                      description={
                        <span>
                          请检查后端是否启动（<code>http://127.0.0.1:8000/api/models</code>）；F12 控制台可看具体错误。
                        </span>
                      }
                    />
                  ) : (
                    <Select
                      value={modelId || undefined}
                      onChange={setModelId}
                      placeholder="选择模型"
                      size="large"
                      style={{ width: "100%" }}
                      options={models
                        .filter((m) => m.available)
                        .map((m) => ({
                          value: m.model_id,
                          label: m.display_name
                        }))}
                    />
                  )}
                  {modelId && models.find((m) => m.model_id === modelId)?.description && (
                    <div
                      style={{
                        marginTop: 8,
                        padding: "8px 10px",
                        borderRadius: 8,
                        background: "rgba(22,119,255,0.06)",
                        border: "1px solid rgba(22,119,255,0.18)",
                        color: "var(--text-secondary)",
                        fontSize: "0.8rem",
                        lineHeight: 1.55
                      }}
                    >
                      {models.find((m) => m.model_id === modelId).description}
                    </div>
                  )}
                </Form.Item>
                <Form.Item label={`置信度阈值 conf：${conf.toFixed(2)}`}>
                  <Slider min={0.05} max={0.95} step={0.01} value={conf} onChange={setConf} />
                </Form.Item>
                <Form.Item label={`IoU 阈值：${iou.toFixed(2)}`}>
                  <Slider min={0.1} max={0.95} step={0.01} value={iou} onChange={setIou} />
                </Form.Item>
                <Form.Item label={`输入尺寸 imgsz：${imgsz}`}>
                  <Slider min={320} max={1280} step={32} value={imgsz} onChange={setImgsz} />
                </Form.Item>
                <Button
                  type="primary"
                  size="large"
                  block
                  loading={loading}
                  icon={<ThunderboltOutlined />}
                  onClick={handleSubmit}
                  disabled={!file || !modelId}
                >
                  {loading ? "推理中…" : "开始推理"}
                </Button>
              </Form>
            </Card>
          </Col>

          <Col xs={24} lg={15}>
            <Card title="上传图片" variant="borderless">
              <Upload.Dragger
                multiple={false}
                showUploadList={false}
                accept=".jpg,.jpeg,.png,.bmp"
                beforeUpload={(f) => {
                  setFile(f);
                  setResult(null);
                  return false;
                }}
                style={{ background: "rgba(22,119,255,0.04)", borderColor: "rgba(22,119,255,0.4)" }}
              >
                <p className="ant-upload-drag-icon">
                  <InboxOutlined style={{ color: "#1677ff" }} />
                </p>
                <p className="ant-upload-text" style={{ color: "var(--text-base)" }}>
                  {file ? file.name : "点击或拖拽图片到此处"}
                </p>
                <p className="ant-upload-hint" style={{ color: "var(--text-secondary)" }}>
                  支持 .jpg / .jpeg / .png / .bmp，单张 ≤10 MB
                </p>
              </Upload.Dragger>
              {previewUrl && (
                <div style={{ marginTop: 14 }}>
                  <img
                    src={previewUrl}
                    alt="预览"
                    style={{
                      maxWidth: "100%",
                      maxHeight: 320,
                      borderRadius: 12,
                      border: "1px solid rgba(0,0,0,0.10)"
                    }}
                  />
                </div>
              )}
            </Card>
          </Col>
        </Row>
      </PageSection>

      <PageSection eyebrow="Result" title="推理结果">
        {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 14 }} />}
        {loading && <Skeleton active paragraph={{ rows: 8 }} />}
        {!loading && !result && !error && (
          <div className="glass-card" style={{ padding: "2rem" }}>
            <Empty description="上传图片并点击推理后，结果会显示在这里" />
          </div>
        )}
        {result && !loading && (
          <Row gutter={[16, 16]}>
            <Col xs={24} sm={12} md={6}>
              <Card variant="borderless">
                <Statistic title="模型" value={result.model_name} valueStyle={{ fontSize: "1.05rem", color: "var(--text-base)" }} />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card variant="borderless">
                <Statistic title="推理耗时" value={result.inference_ms} suffix="ms" valueStyle={{ color: "#1677ff" }} />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card variant="borderless">
                <Statistic title="检测目标" value={result.detection_count} valueStyle={{ color: "#ff7a45" }} />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card variant="borderless">
                <Statistic title="Mask 数" value={result.mask_count} valueStyle={{ color: "#4096ff" }} />
              </Card>
            </Col>

            <Col xs={24} lg={14}>
              <Card title="可视化" variant="borderless">
                <Tabs items={resultTabs} size="large" />
              </Card>
            </Col>
            <Col xs={24} lg={10}>
              <Card title="检测列表" variant="borderless">
                <Table
                  size="small"
                  columns={detectionColumns}
                  dataSource={result.detections.map((d, i) => ({ key: i, ...d }))}
                  pagination={false}
                  scroll={{ y: 380 }}
                />
              </Card>
            </Col>
          </Row>
        )}
      </PageSection>
    </PageContainer>
  );
}

const imgStyle = {
  width: "100%",
  borderRadius: 12,
  border: "1px solid rgba(120,180,220,0.2)"
};
