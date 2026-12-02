// ThaiSLM Mobile (web build): the website's MediaPipe worker run on the page itself, for browsers whose Web Workers cannot run MediaPipe
// (iPhone Safari: "Can't find variable: document" inside the worker). The website does the same (lib/detector.ts falls back to the main
// thread). The worker's own code (webapp/web/public/workers/holistic.worker.js) is executed unchanged with a stand-in `self`, so the
// model, options, packing and hand fill stay exactly the website's; only where it runs changes (the page, so the UI may stutter a little).
// Returns a worker-like port: postMessage(message) / onmessage = (event) => … with event.data, like a real Worker.
window.thaislmMainThreadWorker = async function (workerUrl) {
  if (typeof Vision === "undefined") {
    await new Promise((ok, bad) => {
      const s = document.createElement("script");
      s.src = "/mediapipe/vision_bundle.js";                  // defines the global `Vision` (the worker importScripts() it)
      s.onload = ok;
      s.onerror = () => bad(new Error("vision_bundle.js did not load"));
      document.head.appendChild(s);
    });
  }
  const code = await (await fetch(workerUrl)).text();
  const port = { onmessage: null, onerror: null, terminate() {} };
  const inner = {
    onmessage: null,
    postMessage(m) { setTimeout(() => port.onmessage && port.onmessage({ data: m }), 0); },
    close() {},
  };
  port.postMessage = (m) => { setTimeout(() => inner.onmessage && inner.onmessage({ data: m }), 0); };
  new Function("self", "importScripts", code)(inner, function () { /* vision_bundle.js is already on the page */ });
  return port;
};
