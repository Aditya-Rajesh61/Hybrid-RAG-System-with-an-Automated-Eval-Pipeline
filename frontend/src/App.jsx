import { useEffect, useState } from "react";
import { fetchHealth } from "./api.js";
import LandingPage from "./components/LandingPage.jsx";
import Workspace from "./components/Workspace.jsx";

function getInitialTheme() {
  const saved = window.localStorage.getItem("rag-theme");
  if (saved === "dark" || saved === "light") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

export default function App() {
  const [view, setView] = useState("landing");
  const [theme, setTheme] = useState(getInitialTheme);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-bs-theme", theme);
    window.localStorage.setItem("rag-theme", theme);
  }, [theme]);

  const refreshHealth = async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err.message || "Backend unreachable");
    }
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  const toggleTheme = () =>
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));

  if (view === "landing") {
    return (
      <LandingPage
        theme={theme}
        onToggleTheme={toggleTheme}
        health={health}
        healthError={healthError}
        onEnterWorkspace={() => setView("workspace")}
      />
    );
  }

  return (
    <Workspace
      theme={theme}
      onToggleTheme={toggleTheme}
      health={health}
      healthError={healthError}
      onRefreshHealth={refreshHealth}
      onBackToLanding={() => setView("landing")}
    />
  );
}
