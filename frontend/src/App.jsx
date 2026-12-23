import { useEffect, useState } from "react";
import { fetchHealth } from "./api.js";
import LandingPage from "./components/LandingPage.jsx";
import Workspace from "./components/Workspace.jsx";

export default function App() {
  const [view, setView] = useState("landing");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);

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
    document.documentElement.setAttribute("data-bs-theme", "light");
    refreshHealth();
  }, []);

  if (view === "landing") {
    return (
      <LandingPage
        health={health}
        healthError={healthError}
        onEnterWorkspace={() => setView("workspace")}
      />
    );
  }

  return (
    <Workspace
      health={health}
      healthError={healthError}
      onRefreshHealth={refreshHealth}
      onBackToLanding={() => setView("landing")}
    />
  );
}
