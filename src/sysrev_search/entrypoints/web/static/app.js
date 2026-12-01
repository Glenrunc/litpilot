// Suggestion chips: clicking one appends its term to the concept's textarea (one term
// per line), unless the term is already there. Nothing is added without a click.
document.addEventListener("click", (event) => {
  const chip = event.target.closest("button.chip[data-target]");
  if (!chip || !chip.form) return;
  const field = chip.form.elements.namedItem(chip.dataset.target);
  if (!field) return;
  const term = chip.dataset.term;
  const lines = field.value.split("\n").map((line) => line.trim()).filter(Boolean);
  if (!lines.some((line) => line.toLowerCase() === term.toLowerCase())) {
    lines.push(term);
    field.value = lines.join("\n");
  }
  chip.disabled = true;
});

// The user's own OpenAlex key: kept in this browser only (localStorage), never on the
// server, which receives it with each search and forgets it afterwards.
document.addEventListener("DOMContentLoaded", () => {
  const field = document.getElementById("openalex-key");
  if (!field) return;
  try {
    field.value = localStorage.getItem("openalex_key") || "";
  } catch {
    // Storage blocked (private window): the user types the key each time.
  }
  field.addEventListener("input", () => {
    try {
      localStorage.setItem("openalex_key", field.value.trim());
    } catch {
      // Storage blocked: the key still goes with this page's searches.
    }
  });
});
