import { useEffect, useState } from "react";
import { Alert, Card, Col, Empty, Image, Row, Skeleton, Tabs, Typography } from "antd";
import PageContainer, { PageSection } from "../components/PageContainer";
import CompareSlider from "../components/CompareSlider";
import { getGallery, toAssetUrl } from "../api/client";

const { Paragraph } = Typography;

export default function GalleryPage() {
  const [items, setItems] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    getGallery()
      .then((res) => mounted && setItems(res.items || []))
      .catch((err) => mounted && setError(err.message || "读取样例失败"))
      .finally(() => mounted && setLoading(false));
    return () => {
      mounted = false;
    };
  }, []);

  const tabs = [
    {
      key: "compare",
      label: "① 原图 vs 检测+分割",
      children: loading ? (
        <Skeleton.Image active style={{ width: "100%", height: 360 }} />
      ) : items.length === 0 ? (
        <Empty description="暂无展示样例，请先在后端 data/gallery 放置样例图片。" />
      ) : (
        <Row gutter={[20, 20]}>
          {items.map((item) => (
            <Col xs={24} md={12} key={item.item_id}>
              <Card
                title={item.title}
                variant="borderless"
                styles={{ body: { padding: "1rem" } }}
                extra={<span style={{ color: "var(--text-muted)", fontSize: "0.78rem" }}>拖动滑块对比</span>}
              >
                <CompareSlider
                  leftImage={toAssetUrl(item.original_url)}
                  rightImage={toAssetUrl(item.overlay_url)}
                  leftLabel="原图"
                  rightLabel="检测 + 分割"
                />
                <Paragraph style={{ marginTop: 12, marginBottom: 0, color: "var(--text-secondary)", fontSize: "0.88rem" }}>
                  {item.note}
                </Paragraph>
              </Card>
            </Col>
          ))}
        </Row>
      )
    },
    {
      key: "side",
      label: "② 多场景画廊",
      children: loading ? (
        <Skeleton active />
      ) : items.length === 0 ? (
        <Empty description="暂无样例" />
      ) : (
        <Image.PreviewGroup>
          <Row gutter={[16, 16]}>
            {items.map((item) => (
              <Col xs={24} sm={12} lg={8} key={item.item_id}>
                <Card
                  hoverable
                  variant="borderless"
                  styles={{ body: { padding: "0.8rem" } }}
                  cover={
                    <Image
                      src={toAssetUrl(item.overlay_url)}
                      alt={item.title}
                      style={{ borderRadius: 12, objectFit: "cover" }}
                    />
                  }
                >
                  <Card.Meta
                    title={<span style={{ color: "var(--text-base)" }}>{item.title}</span>}
                    description={<span style={{ color: "var(--text-secondary)" }}>{item.note}</span>}
                  />
                </Card>
              </Col>
            ))}
          </Row>
        </Image.PreviewGroup>
      )
    }
  ];

  return (
    <PageContainer>
      <PageSection
        eyebrow="Visualizations"
        title="效果展示"
        desc="拖动滑块直观对比原图与模型预测；点击下方多场景图可全屏查看。"
      >
        {error && <Alert type="error" title={error} showIcon style={{ marginBottom: 14 }} />}
        <div className="glass-card" style={{ padding: "1rem 1.2rem 1.4rem" }}>
          <Tabs items={tabs} size="large" />
        </div>
      </PageSection>
    </PageContainer>
  );
}
