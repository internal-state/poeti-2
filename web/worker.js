/*
 * worker.js - ES Module Web Worker running Poeti 2 inference completely off the UI thread
 * so canvas animations, breathing lamp, and keyboard stay 60fps smooth during composition.
 */

import { Poeti2Model } from "./poeti2.js?v=251";

let model = null;

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, cmd } = msg;

  try {
    if (cmd === "load") {
      model = await Poeti2Model.load(msg.weightsUrl, msg.vocabUrl, {
        onProgress: (frac) => self.postMessage({ type: "progress", value: frac }),
      });
      self.postMessage({
        id,
        ok: true,
        result: { paramCount: model.paramCount, byteSize: model.byteSize },
      });
      return;
    }

    if (!model) {
      throw new Error("Model is not loaded yet");
    }

    const onPhase = (phase) => self.postMessage({ type: "phase", id, phase });
    const onStep = () => self.postMessage({ type: "heartbeat", id });

    if (cmd === "respondToText") {
      const result = model.respondToText(msg.text, { ...(msg.options || {}), onPhase, onStep });
      self.postMessage({ id, ok: true, result });
    } else if (cmd === "respondToMusic") {
      onPhase("music");
      const result = model.respondToMusic(msg.notes, { ...(msg.options || {}), onStep });
      self.postMessage({ id, ok: true, result });
    } else if (cmd === "composeMiniature") {
      onPhase("music");
      const result = model.composeMiniature({ ...(msg.options || {}), onStep });
      self.postMessage({ id, ok: true, result });
    } else {
      throw new Error(`Unknown worker command: ${cmd}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
