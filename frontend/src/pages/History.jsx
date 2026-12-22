import { useEffect, useState, useRef, memo } from "react";
import {
  AudioLines,
  ShieldAlert,
  ShieldCheck,
  CircleHelp,
  Search,
  Trash2,
  ChevronRight,
  ChevronLeft,
  Play,
  Pause,
  ArrowRight,
  Upload,
  Mic,
  CalendarDays,
  Plus,
  History as Clock,
} from "lucide-react";
import { api, useApi, go, label, human, date, duration } from "../services/api";
import { Badge, Risk, Load, Panel, Heading } from "../components/UI";

const Wave = memo(function Wave() {
  const bell = (x, c, w) => Math.exp(-(((x - c) / w) ** 2));
  return (
    <svg
      className="hero-wave"
      viewBox="0 0 650 220"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="mint">
          <stop stopColor="#2ee8d5" stopOpacity="0" />
          <stop offset=".35" stopColor="#2dd4bf" />
          <stop offset=".59" stopColor="#64ffdf" />
          <stop offset="1" stopColor="#389cff" />
        </linearGradient>
        <pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse">
          <circle cx="3" cy="3" r=".85" fill="#86f2ff" opacity=".24" />
        </pattern>
      </defs>
      <rect width="650" height="220" fill="url(#dots)" />
      {Array.from({ length: 46 }, (_, i) => {
        const t = i / 45;
        const d = Array.from({ length: 217 }, (_, j) => {
          const x = j * 3,
            amp = bell(x, 368, 182) * 83 + bell(x, 635, 80) * 49;
          return (
            (j ? "L" : "M") +
            x +
            " " +
            (
              110 +
              amp *
                (Math.sin(x / 38 + t * 3.3) * 0.73 +
                  Math.sin(x / 67 - t * 3) * 0.35) +
              14 * (t - 0.5)
            ).toFixed(1)
          );
        }).join(" ");
        return (
          <path
            key={i}
            d={d}
            fill="none"
            stroke="url(#mint)"
            strokeWidth=".85"
            opacity={0.21 + 0.27 * Math.abs(t - 0.5)}
          />
        );
      })}
      {Array.from({ length: 130 }, (_, i) => {
        const x = i * 5,
          a =
            (6 +
              bell(x, 210, 45) * 36 +
              bell(x, 327, 35) * 93 +
              bell(x, 395, 27) * 58 +
              bell(x, 505, 48) * 51 +
              bell(x, 600, 30) * 28) *
            (0.26 + 0.74 * Math.abs(Math.sin(i * 34.2) * Math.cos(i * 3.27)));
        return (
          <path
            key={i}
            d={"M" + x + " " + (110 - a) + "v" + a * 2}
            stroke={x < 425 ? "#60ffe0" : "#64d8ff"}
            strokeWidth="2.4"
            strokeLinecap="round"
            opacity={Math.min(0.96, x / 280)}
          />
        );
      })}
    </svg>
  );
});
function Cases({ rows, remove, select }) {
  const audio = useRef(null),
    [playing, set] = useState(null),
    [err, error] = useState("");
  useEffect(() => () => audio.current?.pause(), []);
  function play(id) {
    audio.current?.pause();
    error("");
    if (playing === id) {
      set(null);
      return;
    }
    const a = new Audio("/api/audio/" + id);
    audio.current = a;
    a.onended = () => set(null);
    set(id);
    a.play().catch(() => {
      if (audio.current === a) {
        set(null);
        error("Playback unavailable for this recording.");
      }
    });
  }
  if (!rows.length)
    return <p className="p-8 text-center">No investigations found.</p>;
  return (
    <>
      {err && <p role="alert">{err}</p>}
      <div className="scroll case-list">
        <table>
          <thead>
            <tr>
              {[
                "Audio file",
                "Duration",
                "Classification",
                "Risk",
                "Date & time",
                "",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const id = r.case_id,
                open = () => {
                  select(id);
                  go("results", id);
                };
              return (
                <tr key={id} onClick={open}>
                  <td>
                    <div className="flex items-center gap-3">
                      <button
                        aria-label={
                          (playing === id ? "Pause " : "Play ") + r.filename
                        }
                        className="play"
                        onClick={(e) => {
                          e.stopPropagation();
                          play(id);
                        }}
                      >
                        {playing === id ? <Pause /> : <Play />}
                      </button>
                      <button
                        className="filename"
                        title={r.filename}
                        onClick={(e) => {
                          e.stopPropagation();
                          open();
                        }}
                      >
                        {r.filename}
                      </button>
                    </div>
                  </td>
                  <td>{duration(r.duration_seconds)}</td>
                  <td>
                    <Badge value={r.classification || r.status} />
                  </td>
                  <td>
                    <Risk value={r.risk} />
                  </td>
                  <td>{date(r.created_at)}</td>
                  <td>
                    <div className="flex gap-2 items-center justify-end">
                      {remove && r.status !== "running" && (
                        <button
                          className="icon danger"
                          aria-label={"Delete " + r.filename}
                          onClick={(e) => {
                            e.stopPropagation();
                            remove(r);
                          }}
                        >
                          <Trash2 />
                        </button>
                      )}
                      <ChevronRight size={16} />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}
export function Dashboard({ select }) {
  const recent = useApi("history?limit=5", 5000);
  const counts = ["likely_genuine", "likely_synthetic", "inconclusive"];
  const a = useApi("history?limit=1&classification=" + counts[0], 6000);
  const b = useApi("history?limit=1&classification=" + counts[1], 6000);
  const c = useApi("history?limit=1&classification=" + counts[2], 6000);
  return (
    <>
      <Heading title="Dashboard">
        <span className="flex items-center gap-2 muted">
          <CalendarDays size={16} />
          {new Date().toLocaleDateString("en-US", {
            weekday: "long",
            month: "long",
            day: "numeric",
            year: "numeric",
          })}
        </span>
      </Heading>
      <div className="hero">
        <Wave />
        <div className="relative">
          <h2>Analyze a voice recording</h2>
          <p>Check speech for signs of AI generation.</p>
          <div className="flex flex-wrap gap-3 mt-6">
            <button className="btn bright" onClick={() => go("analyze")}>
              <Upload />
              Upload audio
            </button>
            <button
              className="btn ghost"
              onClick={() => go("analyze", "record")}
            >
              <Mic />
              Record audio
            </button>
          </div>
        </div>
      </div>
      <div className="stats">
        {[recent, a, b, c].map((s, i) => {
          const Icon = [AudioLines, ShieldCheck, ShieldAlert, CircleHelp][i];
          return (
            <button
              key={i}
              onClick={() => go("history", counts[i - 1])}
              className="card stat"
            >
              <span className={"tile " + (counts[i - 1] || "total")}>
                <Icon />
              </span>
              <div>
                <p>{i ? label[counts[i - 1]] : "Total analyses"}</p>
                <strong>{s.data?.total ?? "—"}</strong>
              </div>
            </button>
          );
        })}
      </div>
      <Panel
        title="Recent investigations"
        action={
          <button className="link" onClick={() => go("history")}>
            View all <ArrowRight />
          </button>
        }
      >
        {recent.data ? (
          <Cases rows={recent.data.items} select={select} />
        ) : (
          <Load state={recent} />
        )}
      </Panel>
    </>
  );
}
export function History({ param, select }) {
  const [q, query] = useState(""),
    [filter, change] = useState(label[param] ? param : ""),
    [status, setStatus] = useState(""),
    [offset, page] = useState(0),
    [err, error] = useState("");
  const state = useApi(
    "history?" +
      new URLSearchParams({
        limit: 10,
        offset,
        q,
        classification: filter,
        status,
      }),
    5000,
  );
  async function remove(r) {
    if (
      !confirm(
        "Permanently delete " +
          r.filename +
          " and all associated investigation records?",
      )
    )
      return;
    try {
      await api("cases/" + r.case_id, { method: "DELETE" });
      if (localStorage.active === r.case_id) select("");
      if (state.data.items.length === 1) page(Math.max(0, offset - 10));
      state.retry();
    } catch (e) {
      error(e.message);
    }
  }
  return (
    <>
      <Heading title="Investigation history">
        <button className="btn" onClick={() => go("analyze")}>
          <Plus />
          New analysis
        </button>
      </Heading>
      <div className="filters">
        <label>
          <Search />
          <input
            type="search"
            placeholder="Search filename, ID or SHA-256"
            value={q}
            onChange={(e) => {
              query(e.target.value);
              page(0);
            }}
          />
        </label>
        <select
          aria-label="Classification"
          value={filter}
          onChange={(e) => {
            change(e.target.value);
            page(0);
          }}
        >
          <option value="">All classifications</option>
          {Object.entries(label).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <select
          aria-label="Status"
          value={status}
          onChange={(e) => {
            setStatus(e.target.value);
            page(0);
          }}
        >
          <option value="">All statuses</option>
          {["uploaded", "queued", "running", "completed", "failed"].map((k) => (
            <option key={k} value={k}>
              {human(k)}
            </option>
          ))}
        </select>
      </div>
      {err && <p role="alert">{err}</p>}
      {state.data ? (
        <Panel icon={Clock} title={state.data.total + " cases"}>
          <Cases rows={state.data.items} select={select} remove={remove} />
          <footer className="flex justify-end items-center gap-4 p-4">
            <button
              className="icon"
              disabled={!offset}
              onClick={() => page(offset - 10)}
            >
              <ChevronLeft />
            </button>
            Page {offset / 10 + 1}
            <button
              className="icon"
              disabled={offset + 10 >= state.data.total}
              onClick={() => page(offset + 10)}
            >
              <ChevronRight />
            </button>
          </footer>
        </Panel>
      ) : (
        <Load state={state} />
      )}
    </>
  );
}
