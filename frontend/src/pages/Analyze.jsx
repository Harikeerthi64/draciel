import { useState, useEffect, useRef } from "react";
import WaveSurfer from "wavesurfer.js";
import Spectrogram from "wavesurfer.js/dist/plugins/spectrogram.esm.js";
import {
  Play,
  Pause,
  Mic,
  Square,
  Upload,
  AudioLines,
  ArrowRight,
  X,
  LoaderCircle,
} from "lucide-react";
import { Heading, Panel } from "../components/UI";
import { api, go } from "../services/api";

export function Player({ url }) {
  const wave = useRef(),
    spectro = useRef(),
    ws = useRef();
  const [show, toggle] = useState(false),
    [playing, set] = useState(false),
    [failed, fail] = useState(false),
    [time, tick] = useState(0),
    [length, total] = useState(0);
  useEffect(() => {
    fail(false);
    set(false);
    tick(0);
    total(0);
    const w = WaveSurfer.create({
      container: wave.current,
      height: 84,
      waveColor: "#91cfc9",
      progressColor: "#007e72",
      cursorColor: "#135a62",
      barWidth: 2,
      barGap: 2,
      barRadius: 3,
      sampleRate: 16000,
    });
    ws.current = w;
    if (show)
      w.registerPlugin(
        Spectrogram.create({
          container: spectro.current,
          labels: true,
          height: 155,
          fftSamples: 512,
        }),
      );
    w.on("play", () => set(true));
    w.on("pause", () => set(false));
    w.on("timeupdate", tick);
    w.on("ready", total);
    w.load(url).catch((e) => {
      if (e.name !== "AbortError") fail(true);
    });
    return () => w.destroy();
  }, [url, show]);
  return (
    <div className="p-5">
      <div ref={wave} />
      <div className="overflow-hidden" ref={spectro} />
      {failed ? (
        <p>
          Preview unavailable in this browser. You can still submit the
          recording.
        </p>
      ) : (
        <div className="flex flex-wrap gap-3 items-center mt-3">
          <button
            aria-label={playing ? "Pause" : "Play"}
            className="play"
            disabled={!length}
            onClick={() => ws.current.playPause().catch(() => fail(true))}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <span className="tabular-nums">
            {time.toFixed(1)} / {length.toFixed(1)} s
          </span>
          <button className="link ml-auto" onClick={() => toggle(!show)}>
            {show ? "Hide" : "Show"} spectrogram
          </button>
        </div>
      )}
    </div>
  );
}

async function toWav(chunks) {
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(
      await new Blob(chunks).arrayBuffer(),
    );
    const n = Math.min(audio.length, 300 * audio.sampleRate),
      v = new DataView(new ArrayBuffer(44 + 2 * n));
    const str = (offset, s) =>
      [...s].forEach((c, i) => v.setUint8(offset + i, c.charCodeAt(0)));
    const u = (o, x) => v.setUint32(o, x, true),
      short = (o, x) => v.setUint16(o, x, true);
    str(0, "RIFF");
    u(4, 36 + n * 2);
    str(8, "WAVEfmt ");
    u(16, 16);
    short(20, 1);
    short(22, 1);
    u(24, audio.sampleRate);
    u(28, 2 * audio.sampleRate);
    short(32, 2);
    short(34, 16);
    str(36, "data");
    u(40, n * 2);
    const samples = audio.getChannelData(0);
    for (let i = 0; i < n; i++)
      v.setInt16(
        44 + i * 2,
        Math.max(-32768, Math.min(32767, samples[i] * 32768)),
        true,
      );
    return new File([v], "microphone-" + Date.now() + ".wav", {
      type: "audio/wav",
    });
  } finally {
    await ctx.close();
  }
}
export default function Analyze({ param, select }) {
  const [mode, change] = useState(param === "record" ? "record" : "file"),
    [file, choose] = useState(null),
    [policy, setPolicy] = useState("standard"),
    [url, setURL] = useState(""),
    [err, error] = useState(""),
    [busy, wait] = useState(false),
    [seconds, count] = useState(null),
    [drag, hover] = useState(false);
  const input = useRef(),
    rec = useRef(),
    alive = useRef(true);
  useEffect(() => {
    if (file) {
      const uri = URL.createObjectURL(file);
      setURL(uri);
      return () => URL.revokeObjectURL(uri);
    }
  }, [file]);
  useEffect(
    () => () => {
      alive.current = false;
      rec.current?.stream.getTracks().forEach((t) => t.stop());
    },
    [],
  );
  useEffect(() => {
    if (seconds === null) return;
    if (seconds >= 300) {
      stop();
      return;
    }
    const id = setTimeout(() => count(seconds + 1), 1000);
    return () => clearTimeout(id);
  }, [seconds]);
  function pick(f) {
    if (!f) return;
    error("");
    if (
      !/\.(flac|wav|ogg|m4a|mp3)$/i.test(f.name) ||
      !f.size ||
      f.size > 52428800
    ) {
      error("Choose a nonempty supported audio file up to 50 MiB.");
      return;
    }
    choose(f);
  }
  async function start() {
    error("");
    wait(true);
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          noiseSuppression: false,
          echoCancellation: false,
          autoGainControl: false,
        },
      });
      if (!alive.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const r = new MediaRecorder(stream),
        chunks = [];
      rec.current = r;
      r.ondataavailable = (e) => chunks.push(e.data);
      r.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (!alive.current) return;
        count(null);
        wait(true);
        try {
          pick(await toWav(chunks));
        } catch {
          error("Could not read recording. Try uploading a file.");
        } finally {
          wait(false);
        }
      };
      r.start();
      count(0);
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      error(
        "Microphone unavailable. Allow microphone access or upload a recording.",
      );
    } finally {
      wait(false);
    }
  }
  function stop() {
    if (rec.current?.state === "recording") rec.current.stop();
  }
  async function submit() {
    wait(true);
    error("");
    try {
      const form = new FormData();
      form.append("file", file);
      const r = await api(`audio/upload?auto_analyze=true&automatic=${policy === "automatic"}&phase15=${policy === "phase15"}&phase16=${policy === "phase16"}`, {
        method: "POST",
        body: form,
      });
      select(r.case_id);
      if (alive.current) go("results", r.case_id);
    } catch (e) {
      error(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <Heading
        title="Analyze audio"
        subtitle="Upload a speech recording or record one with your microphone."
      />
      <Panel title="Audio source" icon={AudioLines}>
        <div className="p-6">
          {!file ? (
            <>
              <div className="tabs mb-5">
                {["file", "record"].map((m) => (
                  <button
                    key={m}
                    disabled={busy || seconds !== null}
                    className={m === mode ? "active" : ""}
                    onClick={() => {
                      change(m);
                      error("");
                    }}
                  >
                    {m === "file" ? "Upload file" : "Microphone"}
                  </button>
                ))}
              </div>
              {mode === "file" ? (
                <>
                  <input
                    hidden
                    type="file"
                    ref={input}
                    accept=".wav,.flac,.ogg,.mp3,.m4a"
                    onChange={(e) => {
                      pick(e.target.files[0]);
                      e.target.value = "";
                    }}
                  />
                  <button
                    className={"drop " + (drag ? "drag" : "")}
                    onDragOver={(e) => {
                      e.preventDefault();
                      hover(true);
                    }}
                    onDragLeave={() => hover(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      hover(false);
                      pick(e.dataTransfer.files[0]);
                    }}
                    onClick={() => input.current.click()}
                  >
                    <Upload />
                    <strong>Drop a recording here or browse files</strong>
                    <p>
                      WAV, FLAC, MP3, M4A or OGG · 50 MiB maximum · Up to 5
                      minutes
                    </p>
                  </button>
                </>
              ) : (
                <div className="center py-14">
                  <h1>
                    {seconds === null
                      ? "Ready to record"
                      : Math.floor(seconds / 60) +
                        ":" +
                        String(seconds % 60).padStart(2, "0")}
                  </h1>
                  <button
                    className="btn"
                    disabled={busy}
                    onClick={seconds === null ? start : stop}
                  >
                    {seconds === null ? (
                      <>
                        <Mic />
                        Start recording
                      </>
                    ) : (
                      <>
                        <Square />
                        Stop recording
                      </>
                    )}
                  </button>
                  <p>Recording stops automatically after 5 minutes.</p>
                </div>
              )}
            </>
          ) : (
            <>
              <div className="flex justify-between gap-3">
                <b className="break-all">{file.name}</b>
                <button
                  aria-label="Remove recording"
                  disabled={busy}
                  className="icon"
                  onClick={() => {
                    choose(null);
                    setPolicy("standard");
                    setURL("");
                    error("");
                  }}
                >
                  <X />
                </button>
              </div>
              {url && <Player url={url} />}
              <label className="block rounded-lg border p-4">
                <b>Analysis mode</b>
                <select
                  className="my-2 block w-full rounded-lg border p-2"
                  value={policy}
                  disabled={busy}
                  onChange={(event) => setPolicy(event.target.value)}
                >
                  <option value="standard">Standard analysis</option>
                  <option value="automatic">Automatic selection · Phase 17</option>
                  <option value="phase16">Speaker playback · Phase 16</option>
                  <option value="phase15">Experimental · Phase 15</option>
                </select>
                <span className="block text-sm">
                  {policy === "automatic"
                    ? "Estimates the recording channel and selects standard, call or speaker playback analysis. Check the selected method on the results page."
                    : policy === "phase16"
                    ? "For speech played through a loudspeaker and recorded with a microphone. Use Standard analysis for WhatsApp calls and direct files. This experimental mode requires review."
                    : policy === "phase15"
                      ? "For 12–40 seconds of speech. Limited-bandwidth calls use the call detector. Review required."
                      : "For direct audio uploads and microphone recordings. If the voice was played through a speaker and recorded, try Speaker playback."}
                </span>
              </label>
              <div className="flex justify-end">
                <button disabled={busy} onClick={submit} className="btn">
                  {busy ? (
                    <>
                      <LoaderCircle className="animate-spin" />
                      Uploading…
                    </>
                  ) : (
                    <>
                      Start analysis
                      <ArrowRight />
                    </>
                  )}
                </button>
              </div>
            </>
          )}
          {err && <p role="alert">{err}</p>}
        </div>
      </Panel>
      <p className="mt-5">
        Recordings and results stay on this computer until you delete the case
        from History.
      </p>
    </>
  );
}
