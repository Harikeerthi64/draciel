import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  AudioLines,
  LayoutDashboard,
  ScanSearch,
  ChartNoAxesColumn,
  History as Clock,
  Workflow,
  FileText,
  PanelLeft,
  ChevronRight,
  CircleHelp,
  X,
  HardDrive,
  ShieldCheck,
  Mic,
  FolderOpen,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { useApi, go } from "./services/api";
import { Load, Empty } from "./components/UI";
import { Dashboard, History } from "./pages/History";
import Analyze from "./pages/Analyze";
import Case from "./pages/Case";
const nav = {
  dashboard: ["Dashboard", LayoutDashboard],
  analyze: ["Analyze audio", AudioLines],
  history: ["History", Clock],
  results: ["Detection results", ChartNoAxesColumn],
  evidence: ["Evidence explorer", ScanSearch],
  agents: ["Agent investigation", Workflow],
  report: ["Forensic report", FileText],
};
function App() {
  const [url, set] = useState(location.hash),
    [open, toggle] = useState(false),
    [help, ask] = useState(false),
    [active, select] = useState(localStorage.active || "");
  const health = useApi("health", 10000),
    latest = useApi("history?status=completed&limit=1", 10000);
  const [, route, param] = url.split("/"),
    page = Object.hasOwn(nav, route) ? route : "dashboard",
    title = nav[page][0];
  const detail = ["results", "evidence", "agents", "report"].includes(page);
  const id = (detail && param) || active || latest.data?.items[0]?.case_id;
  function choose(k) {
    localStorage.active = k;
    select(k);
  }
  useEffect(() => {
    function change() {
      set(location.hash);
      window.scrollTo(0, 0);
      if (innerWidth <= 900) toggle(false);
    }
    function key(e) {
      if (e.key === "Escape") {
        ask(false);
        if (innerWidth <= 900) toggle(false);
      }
    }
    window.addEventListener("hashchange", change);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("hashchange", change);
      window.removeEventListener("keydown", key);
    };
  }, []);
  useEffect(() => {
    document.title = title + " · DRACIEL";
    if (detail && param) choose(param);
  }, [url]);
  const online = health.data?.worker && health.data.database === "ok";
  return (
    <div className={open ? "layout toggled" : "layout"}>
      {open && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => toggle(false)}
        />
      )}
      <aside>
        <a href="#/dashboard" className="brand">
          <span>
            <AudioLines size={25} />
          </span>
          DRACIEL
        </a>
        <nav>
          {Object.entries(nav).map(([key, [name, Icon]], i) => (
            <React.Fragment key={key}>
              {(i === 0 || i === 3) && (
                <small>{i === 0 ? "Workspace" : "Case analysis"}</small>
              )}
              <a
                aria-current={key === page ? "page" : undefined}
                href={"#/" + key + (i >= 3 && id ? "/" + id : "")}
                onClick={() => {
                  if (innerWidth <= 900) toggle(false);
                }}
              >
                <Icon />
                {name}
              </a>
            </React.Fragment>
          ))}
        </nav>
        <div className="sidefoot">
          <HardDrive />
          <div>
            <b>Local workspace</b>
            <p>Stored on this device</p>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header className="top">
          <button
            className="icon"
            aria-label="Toggle navigation"
            onClick={() => toggle(!open)}
          >
            <PanelLeft />
          </button>
          <div className="crumb">
            <span>{detail ? "Case analysis" : "Workspace"}</span>
            <ChevronRight size={14} />
            <b>{title}</b>
          </div>
          <div className={"health " + (online ? "online" : "")}>
            <i />
            {online
              ? "System online"
              : health.error
                ? "API offline"
                : health.data
                  ? "Worker offline"
                  : "Connecting"}
          </div>
          <button aria-label="Help" className="icon" onClick={() => ask(true)}>
            <CircleHelp />
          </button>
        </header>
        <main>
          {health.error && (
            <p role="alert" className="mb-4">
              FastAPI is unavailable. Start the backend on port 8000.
            </p>
          )}
          {page === "dashboard" ? (
            <Dashboard select={choose} />
          ) : page === "history" ? (
            <History key={url} param={param} select={choose} />
          ) : page === "analyze" ? (
            <Analyze key={url} param={param} select={choose} />
          ) : id ? (
            <Case key={url + id} page={page} title={title} id={id} />
          ) : latest.data ? (
            <Empty />
          ) : (
            <Load state={latest} />
          )}
        </main>
      </div>
      {help && (
        <dialog
          ref={(d) => {
            if (d && !d.open) d.showModal();
          }}
          onCancel={() => ask(false)}
          className="card p-7 m-auto max-w-md space-y-4"
        >
          <div className="flex justify-between">
            <h2>Using DRACIEL</h2>
            <button aria-label="Close" onClick={() => ask(false)}>
              <X />
            </button>
          </div>
          <p>
            Upload or record speech from Analyze audio. Open a recording in
            History to select it for all four case analysis pages.
          </p>
          <p>
            Risk describes synthetic speech only. Model agreement cannot prove
            voice authenticity or identity. Review disputed results
            independently.
          </p>
          <p>
            Recordings stay in local SQLite storage until you delete their case.
            System status checks the database and worker.
          </p>
          <a className="link" target="_blank" href="http://127.0.0.1:8000/docs">
            FastAPI documentation ↗
          </a>
        </dialog>
      )}
    </div>
  );
}
createRoot(document.querySelector("#root")).render(<App />);
