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
