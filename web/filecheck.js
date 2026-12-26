/*
 * filecheck.js - Classic script that runs even if opened via file:// (where ES module imports are blocked by CORS)
 * so local users immediately see a clear one-command HTTP server instruction instead of a silent hang.
 */
(function () {
  if (window.location && window.location.protocol === "file:") {
    document.addEventListener("DOMContentLoaded", function () {
      var main = document.getElementById("whisperMain");
      var sub = document.getElementById("whisperSub");
      var bar = document.getElementById("loadBarWrap");
      if (bar) bar.classList.add("hidden");
      if (main) main.textContent = "Poeti 2 needs a local web server to load her weights.";
      if (sub) {
        sub.textContent = "Run: python3 -m http.server 8080 --directory web — then open http://localhost:8080";
      }
    });
  }
})();
