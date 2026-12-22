import { useEffect, useState } from "react";
export async function api(path, options = {}) {
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Cannot load data. Check the local API and try again.",
    );
  }
  return response.status === 204 ? null : response.json();
}
export function useApi(path, interval = 0) {
  const [state, set] = useState({});
  const [version, retry] = useState(0);
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let timer;
    async function refresh() {
      try {
        const data = await api(path, { signal: controller.signal });
        if (!controller.signal.aborted) set({ data, path });
      } catch (e) {
        if (!controller.signal.aborted) set({ error: e.message, path });
      }
      if (interval && !controller.signal.aborted)
        timer = setTimeout(refresh, interval);
    }
    refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [path, interval, version]);
  return {
    ...(state.path === path ? state : {}),
    retry: () => retry((v) => v + 1),
  };
}
export function go(page, id = "") {
  location.hash = "/" + page + (id ? "/" + id : "");
}
export const human = (s) =>
  s ? s.replaceAll("_", " ").replace(/^./, (x) => x.toUpperCase()) : "—";
export const pct = (x) => (100 * x).toFixed(1) + "%";
export const date = (s) =>
  new Date(s).toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
export const duration = (s) => s.toFixed(2) + " s";
export const label = {
  likely_genuine: "Likely genuine",
  likely_synthetic: "Likely synthetic",
  inconclusive: "Inconclusive",
  insufficient_quality: "Insufficient quality",
};
