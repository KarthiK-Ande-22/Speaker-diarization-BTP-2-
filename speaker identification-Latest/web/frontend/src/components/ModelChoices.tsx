import { Cloud } from "lucide-react";
import type { ModelChoicesInfo, ModelPart, Models } from "../types";

interface Props {
  info: ModelChoicesInfo;
  models: Models;
  keyterms: string;
  onModels: (models: Models) => void;
  onKeyterms: (text: string) => void;
  compact?: boolean; // one column (the recording page's sidebar)
}

/** One choice per part of the pipeline. The first option (our own pipeline, on this computer) is the default. */
export default function ModelChoices({ info, models, keyterms, onModels, onKeyterms, compact }: Props) {
  const parts = Object.keys(info.models) as ModelPart[];
  const option = (part: ModelPart) => info.models[part].options.find((o) => o.key === models[part]);
  const providers = [...new Set(parts.map((part) => option(part)?.cloud).filter((c): c is string => !!c))];
  const usesKeyterms = Object.values(models).includes("scribe") || models.transcription.startsWith("sarvam");
  const keyName = (cloud: string) => `${cloud.toUpperCase()}_API_KEY`;

  return (
    <div className="models">
      <div className="models-head">
        <strong>Models</strong>
        <span className="muted small">Default: our own pipeline, on this computer</span>
      </div>
      <div className={`options models-grid${compact ? " compact" : ""}`}>
        {parts.map((part) => (
          <label key={part}>
            {info.models[part].title}
            <select value={models[part]} onChange={(e) => onModels({ ...models, [part]: e.target.value })}>
              {info.models[part].options.map((o) => (
                <option key={o.key} value={o.key} disabled={!!o.cloud && !info.available[o.cloud]}>
                  {o.label}
                  {o.cloud ? (info.available[o.cloud] ? " · cloud" : ` · needs ${keyName(o.cloud)}`) : ""}
                </option>
              ))}
            </select>
            <span className="option-help">{info.models[part].help}</span>
          </label>
        ))}
      </div>
      {usesKeyterms && (
        <div className="options models-grid compact">
          <label>
            Key terms for the online speech-to-text (optional)
            <input
              type="text"
              placeholder="e.g. metformin, salbutamol"
              value={keyterms}
              onChange={(e) => onKeyterms(e.target.value)}
            />
            <span className="option-help">
              comma-separated words it should spell correctly (ElevenLabs adds 20 % to its price; Sarvam uses the first 50)
            </span>
          </label>
        </div>
      )}
      {providers.map((provider) => (
        <p key={provider} className="cloud-note">
          <Cloud size={14} /> The audio is sent to {provider} for:{" "}
          {parts
            .filter((p) => option(p)?.cloud === provider)
            .map((p) => info.models[p].title.toLowerCase())
            .join(", ")}
          .
        </p>
      ))}
    </div>
  );
}
