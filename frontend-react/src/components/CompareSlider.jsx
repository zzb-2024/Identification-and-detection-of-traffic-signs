import ReactCompareImage from "react-compare-image";
import { Tag } from "antd";

export default function CompareSlider({ leftImage, rightImage, leftLabel = "Before", rightLabel = "After", aspectRatio = "wider" }) {
  return (
    <div
      style={{
        position: "relative",
        borderRadius: 16,
        overflow: "hidden",
        border: "1px solid rgba(120,180,220,0.2)",
        background: "#000"
      }}
    >
      <ReactCompareImage
        leftImage={leftImage}
        rightImage={rightImage}
        sliderLineColor="#1677ff"
        sliderLineWidth={2}
        handleSize={42}
        sliderPositionPercentage={0.5}
        aspectRatio={aspectRatio}
      />
      <Tag
        color="default"
        style={{
          position: "absolute",
          top: 12,
          left: 12,
          background: "rgba(10,22,40,0.78)",
          border: "1px solid rgba(120,180,220,0.3)",
          color: "#e6eef7",
          fontSize: "0.78rem",
          backdropFilter: "blur(6px)"
        }}
      >
        {leftLabel}
      </Tag>
      <Tag
        color="default"
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          background: "rgba(22,119,255,0.18)",
          border: "1px solid rgba(22,119,255,0.55)",
          color: "#4096ff",
          fontSize: "0.78rem",
          backdropFilter: "blur(6px)"
        }}
      >
        {rightLabel}
      </Tag>
    </div>
  );
}
