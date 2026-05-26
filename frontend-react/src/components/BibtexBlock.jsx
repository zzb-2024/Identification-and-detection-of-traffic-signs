import { useState } from "react";
import { Button, App as AntApp } from "antd";
import { CopyOutlined, CheckOutlined } from "@ant-design/icons";

const DEFAULT_BIBTEX = `@thesis{zhang2026nightsign,
  title   = {Night-time Traffic Sign Detection and Instance Segmentation
             via End-to-End Low-light Enhancement and Attention-Optimized YOLOv8},
  author  = {Zhang, Zhilin},
  school  = {Anhui University of Science and Technology},
  year    = {2026},
  type    = {Bachelor's Thesis},
  note    = {夜间交通标志检测与实例分割 · 毕业设计}
}`;

export default function BibtexBlock({ bibtex = DEFAULT_BIBTEX }) {
  const { message } = AntApp.useApp();
  const [copied, setCopied] = useState(false);

  function handleCopy() {
    navigator.clipboard.writeText(bibtex).then(
      () => {
        setCopied(true);
        message.success("BibTeX 已复制");
        setTimeout(() => setCopied(false), 1500);
      },
      () => message.error("复制失败，请手动选择")
    );
  }

  return (
    <div
      className="glass-card"
      style={{
        position: "relative",
        padding: "1.4rem 1.5rem 1.2rem",
        background: "linear-gradient(160deg, #FFFFFF, #F5F7FA)"
      }}
    >
      <Button
        size="small"
        icon={copied ? <CheckOutlined /> : <CopyOutlined />}
        onClick={handleCopy}
        style={{ position: "absolute", top: 14, right: 14 }}
      >
        {copied ? "已复制" : "复制"}
      </Button>
      <pre
        style={{
          margin: 0,
          padding: 0,
          fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
          fontSize: "0.85rem",
          lineHeight: 1.7,
          color: "var(--text-base)",
          whiteSpace: "pre-wrap",
          wordBreak: "break-word"
        }}
      >
        {bibtex}
      </pre>
    </div>
  );
}
