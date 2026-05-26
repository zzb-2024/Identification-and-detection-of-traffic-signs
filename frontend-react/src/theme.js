import { theme as antdTheme } from "antd";

export const palette = {
  bgBase: "#FFFFFF",
  bgContainer: "#FFFFFF",
  bgElevated: "#F5F7FA",
  border: "rgba(0,0,0,0.10)",
  borderStrong: "rgba(0,0,0,0.18)",
  primary: "#1677FF",
  primaryDeep: "#0958D9",
  warning: "#FA8C16",
  textBase: "#1F2937",
  textSecondary: "#4B5563",
  textMuted: "#9CA3AF",
  success: "#52C41A",
  danger: "#FF4D4F"
};

export const antdThemeConfig = {
  algorithm: antdTheme.defaultAlgorithm,
  token: {
    colorPrimary: palette.primary,
    colorInfo: palette.primary,
    colorSuccess: palette.success,
    colorWarning: palette.warning,
    colorError: palette.danger,
    colorBgBase: palette.bgBase,
    colorBgContainer: palette.bgContainer,
    colorBgElevated: palette.bgElevated,
    colorBorder: palette.border,
    colorBorderSecondary: palette.border,
    colorTextBase: palette.textBase,
    colorTextSecondary: palette.textSecondary,
    borderRadius: 12,
    borderRadiusLG: 16,
    fontFamily:
      '"Inter", "PingFang SC", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif',
    fontSize: 14
  },
  components: {
    Layout: {
      headerBg: "transparent",
      bodyBg: "transparent",
      footerBg: "transparent"
    },
    Card: {
      colorBgContainer: palette.bgContainer,
      colorBorderSecondary: palette.border
    },
    Button: {
      controlHeight: 38,
      fontWeight: 500
    },
    Table: {
      headerBg: "#F5F7FA",
      headerColor: palette.textBase,
      colorBgContainer: "#FFFFFF"
    },
    Tabs: {
      itemActiveColor: palette.primary,
      itemHoverColor: palette.primary,
      inkBarColor: palette.primary
    }
  }
};
