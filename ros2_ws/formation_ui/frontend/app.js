const API_BASE = "http://127.0.0.1:8000";

async function sendCommand(command) {
  const resultBox = document.getElementById("result");

  try {
    const response = await fetch(`${API_BASE}/command`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ command })
    });

    const data = await response.json();
    resultBox.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    resultBox.textContent = `Error: ${error}`;
  }
}

async function fetchStatus() {
  try {
    const response = await fetch(`${API_BASE}/status`);
    const data = await response.json();

    document.getElementById("mode").textContent = data.mode ?? "-";
    document.getElementById("phase").textContent = data.phase ?? "-";
    document.getElementById("pending_mode").textContent = data.pending_mode ?? "-";
    document.getElementById("ready_for_new_mode").textContent = data.ready_for_new_mode ?? "-";
    document.getElementById("target_bundle_ready").textContent = data.target_bundle_ready ?? "-";
    document.getElementById("active_drones").textContent = (data.active_drones || []).join(", ") || "-";
    document.getElementById("available_drones").textContent = (data.available_drones || []).join(", ") || "-";
  } catch (error) {
    console.error("Failed to fetch status:", error);
  }
}

setInterval(fetchStatus, 1000);
fetchStatus();