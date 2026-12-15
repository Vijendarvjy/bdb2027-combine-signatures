const form = document.querySelector('#prediction-form');
const position = document.querySelector('#position');
const featureList = document.querySelector('#feature-list');
const result = document.querySelector('#result');
const inputStatus = document.querySelector('#input-status');
const errorMessage = document.querySelector('#form-error');
let schema;

function updateInputStatus() {
  const inputs = [...featureList.querySelectorAll('input,select')];
  const supplied = inputs.filter((input) => input.value !== '').length;
  inputStatus.textContent = supplied
    ? `${supplied} of ${inputs.length} model inputs supplied. Blank fields use typical values.`
    : 'Enter at least one detail to personalize this estimate.';
}

function renderFields() {
  const profile = schema.positions[position.value];
  const features = profile.ranked_features.slice(0, 10);
  const largestImportance = Math.max(...features.map((feature) => feature.importance), 0);
  featureList.replaceChildren();
  document.querySelector('#feature-count').textContent = `${features.length} highest-importance inputs`;
  for (const [index, feature] of features.entries()) {
    const wrap = document.createElement('div');
    wrap.className = 'field';
    const id = `feature-${feature.key}`;
    const label = document.createElement('label');
    label.htmlFor = id;
    label.append(document.createTextNode(feature.label));
    const badge = document.createElement('em');
    badge.textContent = `#${index + 1}`;
    label.append(badge);
    let input;
    if (feature.default.type === 'select') {
      input = document.createElement('select');
      const defaultOption = document.createElement('option');
      defaultOption.value = '';
      defaultOption.textContent = `Typical: ${feature.default.default}`;
      input.append(defaultOption);
      for (const option of feature.default.options) {
        const item = document.createElement('option');
        item.value = option;
        item.textContent = option;
        input.append(item);
      }
    } else {
      input = document.createElement('input');
      input.type = 'number';
      input.step = feature.default.step;
      input.placeholder = `Typical: ${Number(feature.default.default).toFixed(feature.default.step < 1 ? 1 : 0)}`;
    }
    input.id = id;
    input.name = feature.key;
    input.dataset.kind = feature.default.type;
    input.addEventListener('input', updateInputStatus);
    input.addEventListener('change', updateInputStatus);
    const importance = document.createElement('div');
    importance.className = 'importance-track';
    importance.setAttribute('role', 'meter');
    importance.setAttribute('aria-label', `${feature.label} relative feature importance`);
    importance.setAttribute('aria-valuemin', '0');
    importance.setAttribute('aria-valuemax', '100');
    importance.setAttribute('aria-valuenow', String(largestImportance ? Math.round((feature.importance / largestImportance) * 100) : 0));
    const fill = document.createElement('span');
    fill.style.width = `${largestImportance ? (feature.importance / largestImportance) * 100 : 0}%`;
    importance.append(fill);
    wrap.append(label, input);
    if (feature.default.type === 'number' && feature.default.min !== null && feature.default.max !== null) {
      const range = document.createElement('small');
      const decimals = feature.default.step < 1 ? 1 : 0;
      range.className = 'field-hint';
      range.textContent = `Typical range: ${feature.default.min.toFixed(decimals)}–${feature.default.max.toFixed(decimals)}`;
      wrap.append(range);
    }
    wrap.append(importance);
    featureList.append(wrap);
  }
  const mae = profile.mae === null ? 'not available' : `~${Math.round(profile.mae)} snaps`;
  document.querySelector('#model-note').textContent = `Selected by development MAE · typical historical error ${mae}. Blank fields use training defaults; shown ranges are guides, not limits.`;
  errorMessage.hidden = true;
  updateInputStatus();
  result.hidden = true;
}

position.addEventListener('change', renderFields);

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  errorMessage.hidden = true;
  const inputs = [...featureList.querySelectorAll('input,select')];
  const suppliedInputs = inputs.filter((input) => input.value !== '').length;
  if (suppliedInputs === 0) {
    errorMessage.textContent = 'Enter at least one player detail before requesting a prediction.';
    errorMessage.hidden = false;
    featureList.querySelector('input,select')?.focus();
    return;
  }
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  form.setAttribute('aria-busy', 'true');
  button.querySelector('span:first-child').textContent = 'Calculating projection…';
  const payload = { combine_position: position.value };
  for (const input of inputs) {
    if (input.value === '') continue;
    payload[input.name] = input.dataset.kind === 'number' ? Number(input.value) : input.value;
  }
  try {
    const response = await fetch('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction could not be generated.');
    document.querySelector('#prediction').textContent = data.prediction.toLocaleString();
    document.querySelector('#result-model').textContent = data.model;
    document.querySelector('#result-mae').textContent = data.mae === null ? '—' : `${Math.round(data.mae)} snaps`;
    document.querySelector('#result-inputs').textContent = `${suppliedInputs} / ${inputs.length}`;
    result.hidden = false;
    result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    errorMessage.textContent = error.message || 'Prediction could not be generated. Check the inputs and try again.';
    errorMessage.hidden = false;
  } finally {
    button.disabled = false;
    form.removeAttribute('aria-busy');
    button.querySelector('span:first-child').textContent = 'Estimate first-season snaps';
  }
});

document.querySelector('#reset').addEventListener('click', () => { result.hidden = true; });

fetch('/api/schema')
  .then((response) => {
    if (!response.ok) throw new Error('Could not load model features.');
    return response.json();
  })
  .then((data) => { schema = data; renderFields(); })
  .catch((error) => {
    document.querySelector('#model-note').textContent = `${error.message} Restart the local app and refresh.`;
    form.querySelector('button[type="submit"]').disabled = true;
  });
