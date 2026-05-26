import { Layout } from "antd";

export default function PageContainer({ children }) {
  return (
    <Layout.Content className="page-container fade-in" style={{ background: "transparent" }}>
      {children}
    </Layout.Content>
  );
}

export function PageSection({ eyebrow, title, desc, extra, children }) {
  return (
    <section className="page-section">
      {(eyebrow || title || desc) && (
        <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", flexWrap: "wrap", gap: 16 }}>
          <div>
            {eyebrow && <span className="section-eyebrow">{eyebrow}</span>}
            {title && <h2 className="section-title">{title}</h2>}
            {desc && <p className="section-desc">{desc}</p>}
          </div>
          {extra && <div>{extra}</div>}
        </div>
      )}
      {children}
    </section>
  );
}
