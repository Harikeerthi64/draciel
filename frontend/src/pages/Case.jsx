import { useState, useEffect } from "react";
import {
  AudioLines,
  ChartNoAxesColumn,
  ScanSearch,
  Download,
  Workflow,
  FileText,
  ShieldCheck,
  LoaderCircle,
  Printer,
  History,
  Search,
  ChartSpline,
} from "lucide-react";
import { api, useApi, human, go, date, pct, duration } from "../services/api";
import { Verdict, Load, Heading, Panel, Next, Facts } from "../components/UI";
import { Player } from "./Analyze";
const names = {
  E04: "Logistic regression",
  E05: "Random forest",
  E06: "XGBoost",
  E07: "AASIST",
};
const num = (n) => Number(n.toPrecision(5));
const prob = (x) =>
  x > 0.9999 ? ">99.99%" : x < 0.0001 ? "<0.01%" : (x * 100).toFixed(2) + "%";
function Models({ e }) {
  return (
    <Panel title="Detector comparison" icon={ChartNoAxesColumn}>
      <div className="p-5 grid gap-5">
        {Object.entries(names).map(([ref, name]) => {
          const m = e[ref];
          return (
            <div key={ref}>
              <div className="flex justify-between gap-2 mb-2 flex-wrap">
                <b>{name}</b>
                <span>
                  {human(m.prediction)} · {prob(m.synthetic_probability)}{" "}
                  synthetic
                </span>
              </div>
              <progress value={m.synthetic_probability} max="1" />
              <small>
                Raw score {num(m.raw_score)} · Threshold {num(m.raw_threshold)}{" "}
                · {ref}
              </small>
            </div>
          );
        })}
        <p>
          These are experimental estimates. Each detector uses its own
          threshold.
        </p>
      </div>
    </Panel>
  );
}
function Results({ d, e, id }) {
  const q = e.E02;
  return (
    <>
      <Verdict data={d} />
      <Panel
        title="Recording"
        icon={AudioLines}
        action={<span>{duration(d.case.duration_seconds)}</span>}
      >
        <Player url={"/api/audio/" + id} />
      </Panel>
      <div className="two">
        {e.E07 && <Models e={e} />}
        <div className="stack">
          <Panel title="Audio quality" icon={ShieldCheck}>
            <Facts
              rows={[
                ["Speech coverage", pct(q.speech_coverage)],
                ["Speech duration", duration(q.speech_seconds)],
                ["Clipped samples", prob(q.clipped_fraction)],
                ["Checks", q.flags.map(human).join(", ") || "Passed"],
              ]}
            />
          </Panel>
          <Panel
            title="Assessment"
            action={
              <Next page="report" id={id}>
                Full report
              </Next>
            }
          >
            <div className="p-5 space-y-3">
              <p>{d.explanation.technical}</p>
              {e.E10 && (
                <>
                  <b>
                    {e.E10.synthetic_votes} of 4 original detectors voted
                    synthetic
                  </b>
                  <p>
                    {e.E12 ? "Reference fusion" : "Selected fusion"} ·{" "}
                    {human(e.E11.selected)} ·{" "}
                    {human(e.E11.methods[e.E11.selected].prediction)}
                  </p>
                  <Next page="evidence" id={id}>
                    Explore evidence
                  </Next>
                </>
              )}
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}
function Evidence({ d, e, id }) {
  const [search, query] = useState(""),
    [offset, page] = useState(0);
  const features = Object.entries(e.E08 || {}).filter(([k]) =>
    k.includes(search.toLowerCase().replaceAll(" ", "_")),
  );
  return (
    <>
      <Panel title="Recording details · E01–E03" icon={AudioLines}>
        <Facts
          rows={[
            ["Original format", e.E01.format.toUpperCase()],
            ["Sample rate", e.E01.sample_rate + " Hz"],
            ["Channels", e.E01.channels],
            ["SHA-256", e.E01.sha256],
            ["Processing", e.E03.history.join(" · ")],
            ["Quality", e.E02.flags.map(human).join(", ") || "Passed"],
          ]}
        />
      </Panel>
      {e.E09 ? (
        <>
          <div className="two">
            <Panel title="XGBoost contributions · E09" icon={ChartSpline}>
              <div className="p-5 space-y-3">
                <p>
                  Negative values favor genuine speech. Positive values favor
                  synthetic speech. These explain the model’s raw score.
                </p>
                {e.E09.top.map((x) => (
                  <div
                    className="flex justify-between items-center gap-3"
                    key={x.feature}
                  >
                    <button
                      className="link text-left"
                      onClick={() => {
                        query(x.feature);
                        page(0);
                        document
                          .querySelector("#measurements")
                          .scrollIntoView();
                      }}
                    >
                      {x.feature}
                    </button>
                    <span className="shap">
                      <i
                        style={{
                          width:
                            Math.abs(
                              x.contribution / e.E09.top[0].contribution,
                            ) *
                              50 +
                            "%",
                          ...(x.contribution < 0
                            ? { right: "50%", background: "#009981" }
                            : { left: "50%" }),
                        }}
                      />
                    </span>
                    <code>{x.contribution.toFixed(3)}</code>
                  </div>
                ))}
              </div>
            </Panel>
            <div className="stack">
              <Panel title="Fusion methods · E10–E11">
                <Facts
                  rows={Object.entries(e.E11.methods).map(([k, m]) => [
                    human(k) +
                      (k === e.E11.selected
                        ? e.E12
                          ? " (reference)"
                          : " (selected)"
                        : ""),
                    human(m.prediction) + " · " + prob(m.synthetic_probability),
                  ])}
                />
                <p className="p-5">
                  Estimates share detector inputs. They are not independent
                  votes.
                </p>
              </Panel>
            </div>
          </div>
          <Panel title="AASIST windows · E07">
            <Facts
              rows={e.E07.segments.map((s) => [
                s.start_seconds + " – " + s.end_seconds + " s",
                human(s.prediction) + " · " + prob(s.synthetic_probability),
              ])}
            />
            <p className="p-5">
              {e.E12?.phase16
                ? "AASIST provides reference evidence only in speaker playback mode."
                : e.E12
                ? "Full-recording fusion uses the mean raw score across windows. The reference stack uses only the first."
                : "Only the first window enters fusion. Later windows are exploratory."}
            </p>
          </Panel>
          {e.E12 && (
            <Panel title="Full-recording fusion · E12">
              {e.E12.environment && (
                <div className="p-5">
                  <b>Automatic selection · {human(e.E12.environment.method)}</b>
                  <p>
                    {human(e.E12.environment.reason)}. Power above 4 kHz accounted for{" "}
                    {(e.E12.environment.high_fraction * 100).toFixed(5)}% of total power.
                    The playback score was {(100 * e.E12.environment.playback_score).toFixed(1)}/100
                    with a cutoff of {(100 * e.E12.environment.cutoff).toFixed(1)}.
                    Bandwidth checks take priority. This score estimates playback only.
                  </p>
                </div>
              )}
              {e.E12.phase16 && (
                <>
                  <div className="p-5">
                    <b>Phase 16 · Speaker playback</b>
                    <p>
                      Two models trained on physical recordings scored{" "}
                      {e.E12.phase16.windows.length} windows. The app weights
                      each window by speech duration. The final score uses a
                      bias of {num(e.E12.phase16.config.bias)} and the weighted
                      inputs below. Review required.
                    </p>
                  </div>
                  <Facts rows={e.E12.phase16.config.fields.map((field, i) => [
                    human(field),
                    num(e.E12.phase16.inputs[field]) + " × " +
                      num(e.E12.phase16.config.weights[i]),
                  ])} />
                  <p className="px-5 pt-5">
                    Phase 13 reference score{" "}
                    {(100 * e.E12.phase16.reference_score).toFixed(1)}/100.
                    AASIST and Dhwani contribute to the reference score only.
                  </p>
                </>
              )}
              {e.E12.phase15 && (
                <>
                  <div className="p-5">
                    <b>Phase 15 · Learned recording score</b>
                    <p>
                      Final synthetic score {(100 * e.E12.score).toFixed(1)}/100.
                      The model adds a bias of {num(e.E12.phase15.config.bias)} to
                      the weighted inputs below, then applies a sigmoid.
                      Training included simulated playback. Review required.
                    </p>
                  </div>
                  <Facts
                    rows={e.E12.phase15.config.fields.map((field, i) => [
                      human(field),
                      num(e.E12.phase15.inputs[field]) +
                        " × " +
                        num(e.E12.phase15.config.weights[i]),
                    ])}
                  />
                  <p className="px-5 pt-5">
                    Phase 13 reference score{" "}
                    {(100 * e.E12.phase15.reference_score).toFixed(1)}/100.
                    Dhwani contributes to this reference calculation only.
                  </p>
                </>
              )}
              {e.E12.room && (
                <div className="p-5">
                  <b>Phase 14 · Experimental playback assessment</b>
                  <p>
                    Original synthetic score {(100 * e.E12.room.base_score).toFixed(1)}/100.
                    Playback-trained detector {(100 * e.E12.room.score).toFixed(1)}/100.
                    Final score {(100 * e.E12.score).toFixed(1)}/100.
                  </p>
                  <p>
                    {e.E12.room.branch === "room_blend"
                      ? "The final score averages the original and playback-trained scores."
                      : e.E12.room.branch === "acoustic_blend"
                        ? "The original score was borderline. The adapted acoustic detector agreed with the reference stack, so its sigmoid score was averaged with the original score."
                        : "The original score was retained."}
                    {" "}Review required. Training used simulated playback.
                  </p>
                </div>
              )}
              {e.E12.call && (
                <div className="p-5">
                  <b>Limited-bandwidth assessment</b>
                  <p>
                    Power above 4 kHz was{" "}
                    {(100 * e.E12.call.high_fraction).toFixed(5)}% of total
                    power. The call model used the full recording and returned a
                    raw margin of {num(e.E12.call.margin)} against a cutoff of
                    zero. The general fusion calculation below is shown for
                    comparison.
                  </p>
                </div>
              )}
              <p className="p-5">
                For the original score, each input contributes its raw value times its fitted weight.
                The model adds a bias of {num(e.E12.config.bias)} before
                applying the sigmoid.
              </p>
              <Facts
                rows={e.E12.config.fields.map((field, i) => [
                  human(field),
                  num(e.E12.inputs[field]) +
                    " × " +
                    num(e.E12.config.weights[i]),
                ])}
              />
              <p className="p-5">Dhwani speech windows and synthetic scores</p>
              <Facts
                rows={e.E12.windows.map((w) => [
                  (w.start / 16000).toFixed(2) +
                    " – " +
                    (w.end / 16000).toFixed(2) +
                    " s",
                  prob(w.score),
                ])}
              />
            </Panel>
          )}
          <div id="measurements">
            <Panel title="Acoustic measurements · E08" icon={ScanSearch}>
              <div className="filters px-5 pt-4">
                <label>
                  <Search />
                  <input
                    type="search"
                    value={search}
                    onChange={(ev) => {
                      query(ev.target.value);
                      page(0);
                    }}
                    placeholder="Search features"
                  />
                </label>
              </div>
              <Facts
                rows={features
                  .slice(offset, offset + 12)
                  .map(([k, v]) => [k, num(v)])}
              />
              <div className="p-4 flex items-center justify-between">
                <button
                  className="link"
                  disabled={!offset}
                  onClick={() => page(offset - 12)}
                >
                  Previous
                </button>
                {features.length
                  ? offset +
                    1 +
                    "–" +
                    Math.min(offset + 12, features.length) +
                    " of " +
                    features.length
                  : "No matches"}
                <button
                  className="link"
                  disabled={offset + 12 >= features.length}
                  onClick={() => page(offset + 12)}
                >
                  Next
                </button>
              </div>
            </Panel>
          </div>
        </>
      ) : (
        <Verdict data={d} />
      )}
      <Next id={id} page="agents">
        Agent investigation
      </Next>
    </>
  );
}
function Agents({ d, e, id }) {
  const a = d.agents,
    v = a.validation;
  return (
    <>
      <Verdict data={d} />
      <div className="two">
        <Panel title="Investigation timeline" icon={Workflow}>
          <ol className="p-6">
            {a.trace.map((step, i) => (
              <li className="timeline" key={i}>
                <span>{i + 1}</span>
                <div>
                  <b>{human(step.agent)} agent</b>
                  <p>
                    {step.tools.map(human).join(", ")} · {human(step.status)}
                  </p>
                  <small>{date(step.timestamp)}</small>
                </div>
              </li>
            ))}
          </ol>
        </Panel>
        <div className="stack">
          <Panel title="Evidence validation">
            <Facts
              rows={[
                ["Analysis", human(a.analysis.status)],
                ["Consistency", human(v.status)],
                [
                  "Original detector agreement",
                  v.unanimous == null
                    ? "Skipped"
                    : v.unanimous
                      ? "Unanimous"
                      : "Conflict",
                ],
                [
                  "Support reference fusion",
                  v.supporting?.map((k) => names[k]).join(", ") || "—",
                ],
                [
                  "Disagree with fusion",
                  v.conflicting?.map((k) => names[k]).join(", ") || "—",
                ],
                ["Replay", human(a.replay?.status || "not_requested")],
                ["Policy", a.policy],
              ]}
            />
          </Panel>
          <Panel title="Decision basis">
            <div className="p-5 space-y-3">
              {a.decision.reasons.map((r) => (
                <p key={r}>{human(r)}</p>
              ))}
              <p>{d.explanation.risk_explanation}</p>
              <Next id={id} page="report">
                View report
              </Next>
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}
function Report({ d, e, id }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function downloadPDF() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/report/" + id + "/pdf");
      if (
        !response.ok ||
        !response.headers.get("content-type")?.includes("application/pdf")
      ) {
        const info = await response.json().catch(() => ({}));
        throw new Error(
          info.detail || "PDF unavailable. Check the local API and try again.",
        );
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await response.blob());
      link.download = "DRACIEL-" + id + ".pdf";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }
  const r = d.report,
    x = d.explanation;
  return (
    <>
      {error && <p role="alert">{error}</p>}
      <div className="actions flex flex-wrap gap-3 justify-end">
        <a
          className="btn outline"
          download={id + ".json"}
          href={"/api/results/" + id}
        >
          <Download />
          Export JSON
        </a>
        <button className="btn outline" onClick={() => window.print()}>
          <Printer />
          Print
        </button>
        <button className="btn" onClick={downloadPDF} disabled={busy}>
          <Download />
          {busy ? "Preparing PDF…" : "Download PDF"}
        </button>
      </div>
      <Verdict data={d} />
      <Panel
        title="Forensic explanation"
        icon={FileText}
        action={
          <small>
            {x.generation.mode === "ollama"
              ? "Ollama · " + x.generation.model.name
              : "Template fallback"}
          </small>
        }
      >
        <div className="p-6 space-y-4">
          <b>{x.technical}</b>
          <p>{x.risk_explanation}</p>
          {x.evidence.map((v, i) => (
            <div key={i}>
              {v.text} <code>{v.refs.join(" · ")}</code>
            </div>
          ))}
        </div>
      </Panel>
      <Panel title="Integrity and provenance" icon={ShieldCheck}>
        <Facts
          rows={[
            ["Case ID", id],
            ["Generated", date(r.generated_at)],
            ["Source check", human(r.integrity.source_check)],
            ["Audio SHA-256", e.E01.sha256],
            ["Assessment SHA-256", r.assessment_sha256],
            ["Policy", d.agents.policy],
          ]}
        />
      </Panel>
      <Panel title="Limitations">
        <ul className="list-disc pl-10 p-5 space-y-2">
          {r.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </Panel>
    </>
  );
}
const pages = {
  results: Results,
  evidence: Evidence,
  agents: Agents,
  report: Report,
};
export default function Case({ page, title, id }) {
  const state = useApi("status/" + id, 2000),
    r = state.data;
  const full = useApi(r?.status === "completed" ? "results/" + id : null);
  const [error, fail] = useState("");
  const Page = pages[page];
  async function retry() {
    try {
      await api("analyze/" + id, { method: "POST" });
      state.retry();
    } catch (e) {
      fail(e.message);
    }
  }
  return (
    <>
      <Heading title={title} subtitle={r?.filename}>
        <button className="link" onClick={() => go("history")}>
          <History />
          Switch case
        </button>
      </Heading>
      {!r ? (
        <Load state={state} />
      ) : r.status !== "completed" ? (
        <Panel title={human(r.status)}>
          <div className="p-6 space-y-4" aria-live="polite">
            <h2>
              {!["uploaded", "failed"].includes(r.status) && (
                <LoaderCircle className="animate-spin" />
              )}
              {human(r.stage)} · {r.progress}%
            </h2>
            <progress value={r.progress} max="100" />
            {(error || r.error) && <p role="alert">{error || r.error}</p>}
            {["uploaded", "failed"].includes(r.status) ? (
              <button className="btn" onClick={retry}>
                {r.status === "failed" ? "Retry" : "Start analysis"}
              </button>
            ) : (
              <p>
                Analysis continues in the background. You can reopen this case
                from History.
              </p>
            )}
          </div>
          <Facts
            rows={r.events.map((v, i) => [
              i + 1 + ". " + human(v.stage),
              date(v.timestamp),
            ])}
          />
        </Panel>
      ) : full.data ? (
        <div className="stack">
          <Page d={full.data} id={id} e={full.data.evidence.evidence} />
        </div>
      ) : (
        <Load state={full} />
      )}
    </>
  );
}
