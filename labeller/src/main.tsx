import { ExampleProvider } from "./shared/index.js";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.js";
import { initTheme } from "./theme/theme.js";

initTheme(); // before the first render: no flash of the light theme

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ExampleProvider>
      <App />
    </ExampleProvider>
  </StrictMode>,
);
