const button = document.getElementById("analyze-btn");
const input = document.getElementById("text-input");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");

button.addEventListener("click", async () => {
  const text = input.value.trim();
  errorBox.textContent = "";
  resultBox.classList.add("hidden");

  if (!text) {
    errorBox.textContent = "Please type something first.";
    return;
  }

  button.disabled = true;
  button.textContent = "Analyzing...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
         text: text,
        mode: document.querySelector('input[name="mode"]:checked').value
     })
    });
    const data = await response.json();

    if (!response.ok) {
      errorBox.textContent = data.error || "Something went wrong.";
    } else {
      document.getElementById("sentiment-label").textContent = data.sentiment;
      for (const name of ["positive", "neutral", "negative"]) {
        const value = data.scores[name] || 0;
        document.getElementById("bar-" + name).style.width = value + "%";
        document.getElementById("pct-" + name).textContent = value + "%";
      }
      resultBox.classList.remove("hidden");
    }
  } catch (err) {
    errorBox.textContent = "Could not reach the server.";
  }

  button.disabled = false;
  button.textContent = "Analyze Sentiment";
});