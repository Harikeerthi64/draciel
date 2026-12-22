import {
  LoaderCircle,
  RefreshCw,
  ChevronRight,
  ShieldCheck,
  ShieldAlert,
  CircleHelp,
  AudioLines,
} from "lucide-react";
import { human, go } from "../services/api";
export function Load({ state }) {
  return (
    <div className="card center py-12">
      {state.error ? (
        <>
          <p role="alert">{state.error}</p>
          <button className="btn" onClick={state.retry}>
            <RefreshCw />
            Retry
          </button>
        </>
      ) : (
        <>
          <LoaderCircle className="animate-spin" />
          Loading…
        </>
      )}
    </div>
  );
}
export function Badge({ value }) {
  return (
    <span className={"badge " + value}>
      <i />
      {human(value)}
    </span>
  );
}
export function Risk({ value }) {
  return (
    <span className={"risk " + value}>
      <i />
      {human(value)}
    </span>
  );
}
export function Heading({ title, subtitle, children }) {
  return (
    <div className="flex items-center justify-between gap-3 flex-wrap mb-6">
      <div className="min-w-0">
        <h1>{title}</h1>
        {subtitle && <p className="mt-1">{subtitle}</p>}
      </div>
      {children}
    </div>
  );
}
export function Panel({ title, icon: Icon, action, children, extra = "" }) {
  return (
    <section className={"card " + extra}>
      <header className="panel">
        <h2>
          {Icon && <Icon />}
          {title}
        </h2>
        {action}
      </header>
      {children}
    </section>
  );
}
export function Next({ page, id, children }) {
  return (
    <button className="link" onClick={() => go(page, id)}>
      {children}
      <ChevronRight />
    </button>
  );
}
export function Facts({ rows }) {
  return (
    <dl>
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
export function Empty() {
  return (
    <div className="card center py-14">
      <AudioLines size={34} />
      <h2>No completed cases yet</h2>
      <button className="btn" onClick={() => go("analyze")}>
        Analyze audio
      </button>
    </div>
  );
}
export function Verdict({ data }) {
  const { classification: c, risk } = data.case;
  const records = data.evidence.evidence;
  const windows = records.E07?.segments || [];
  const synthetic = windows.filter(
    (item) => item.prediction === "synthetic",
  ).length;
  const legacy =
    records.E01.sample_rate > 16000 &&
    records.E03.history.some((step) => step.includes("soxr HQ")) &&
    [22050, 24000, 32000, 44100, 48000, 88200, 96000].includes(
      records.E01.sample_rate,
    );
  const Icon =
    c === "likely_genuine"
      ? ShieldCheck
      : c === "likely_synthetic"
        ? ShieldAlert
        : CircleHelp;
  return (
    <section className="card p-6 flex items-start gap-4 flex-wrap">
      <div className={"tile " + c}>
        <Icon />
      </div>
      <div className="flex-1 min-w-48">
        <h2 className="text-xl">{human(c)}</h2>
        {records.E12?.review_reasons?.includes("reference_stack_conflict") && (
          <p className="mt-2 font-semibold" role="note">
            Conflicting evidence · The reference model favored{" "}
            {records.E11.methods[records.E11.selected].prediction} speech.
            This label needs human review.
          </p>
        )}
        <p className="mt-1">{data.explanation.summary}</p>
      </div>
      <div>
        <small>Synthetic speech risk</small>
        <div className="mt-1">
          <Risk value={risk} />
        </div>
      </div>
      {records.E12 && (
        <div className="w-full space-y-2">
          <b>
            {records.E12.call
              ? "Narrowband call model"
              : "Full-recording fusion"}{" "}
            · E12
          </b>
          {records.E12.environment && (
            <p>
              <b>Automatic selection · Phase 17</b>{" "}
              {human(records.E12.environment.method)} analysis selected.{" "}
              {records.E12.environment.reason === "limited_bandwidth"
                ? "The spectrum resembles a narrowband call."
                : records.E12.environment.reason === "limited_evidence"
                  ? "Limited audio evidence led to standard analysis."
                  : "The recording channel was estimated from acoustic features."}
              {" "}If the channel looks wrong, choose a manual mode on Analyze.
            </p>
          )}
          {records.E12.phase16 && (
            <p>
              Phase 16 · Speaker playback. The score estimates the origin of
              speech captured by a microphone. Device and language differences
              can cause errors. Review required.
            </p>
          )}
          {records.E12.phase15 && (
            <p>
              Phase 15 · Two acoustic models and AASIST contribute to this
              score. Phone playback can hide signs of generated speech.
              Review the evidence before relying on the label.
            </p>
          )}
          {records.E12.room && (
            <p>
              Phase 14 · Tested on simulated playback. This result cannot
              establish whether a phone speaker was used. Review the evidence
              before relying on the label.
            </p>
          )}
          {records.E12.call && (
            <p>
              Limited high-frequency content triggered the call model trained on
              simulated channels. General fusion favored{" "}
              {records.E12.wideband.prediction} speech.
            </p>
          )}
          <p>
            Synthetic score {(100 * records.E12.score).toFixed(1)} / 100 ·
            Decision threshold 50. This is a model score, not a measured
            probability of authenticity.
          </p>
          <p>
            {windows.length} AASIST windows and {records.E12.windows.length}{" "}
            Dhwani speech windows analyzed.
            {data.explanation.review_required && (
              <strong> Manual review recommended.</strong>
            )}
          </p>
        </div>
      )}
      {!records.E12 && windows.length > 1 && (
        <p className="w-full">
          AASIST marked {synthetic} of {windows.length} overlapping windows as
          synthetic. Only the first 4.04 seconds enter fusion. Conflicting
          windows trigger review.
        </p>
      )}
      {windows.length > 0 && (
        <div className="w-full rounded-lg bg-amber-50 p-4 text-amber-950">
          {legacy && (
            <strong className="block mb-2">
              Earlier audio conversion could cause false alarms. Upload the
              original again for a new analysis with the updated backend.
            </strong>
          )}
          {records.E12?.phase16
            ? "The playback models use ReplayDF recordings. Use Standard analysis for direct calls."
            : records.E12
            ? "This experimental policy uses ASVspoof and InTheWild speech."
            : "This saved case uses the original ASVspoof policy."}{" "}
          Models can make mistakes on compressed calls, songs and newer AI
          voices, even when they agree. Risk indicates the review policy, not
          certainty.
        </div>
      )}
    </section>
  );
}
