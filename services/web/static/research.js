const form = document.querySelector('#research-form');
const status = document.querySelector('#research-status');
const results = document.querySelector('#research-results');
const criteria = {TR:'Task response', CC:'Coherence and cohesion', LR:'Lexical resource', GRA:'Grammar'};
document.querySelector('#research-example').addEventListener('click', async () => {
  try {
    const response = await fetch('/research-example.json');
    if (!response.ok) throw new Error('The example could not be loaded.');
    const sample = await response.json();
    form.elements.prompt.value = sample.prompt;
    form.elements.essay.value = sample.essay;
    results.hidden = true;
    status.textContent = '';
  } catch (error) { status.textContent = error.message; status.dataset.error = 'true'; }
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  const payload = {prompt:form.elements.prompt.value.trim(), essay:form.elements.essay.value.trim()};
  if (!payload.prompt || !payload.essay) {
    status.textContent = 'Enter a question and an essay first.';
    status.dataset.error = 'true';
    return;
  }
  results.hidden = true;
  status.dataset.error = 'false';
  status.textContent = 'Scoring your essay. The first request can take longer while the model loads.';
  const controls = [...form.querySelectorAll('button,textarea')];
  controls.forEach(control => { control.disabled = true; });
  const started = performance.now();
  try {
    const response = await fetch('/api/research-score', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
    const data = await response.json().catch(() => {
      throw new Error('The research scorer is temporarily unavailable. Please try again.');
    });
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Please check the question and essay.');
    if (!data.scores || Object.keys(data.scores).length !== 4 ||
        !Object.keys(criteria).every(key => typeof data.scores[key] === 'number' &&
          Number.isFinite(data.scores[key]) && data.scores[key] >= 0 && data.scores[key] <= 9))
      throw new Error('The research model did not return four valid scores.');
    const list = document.querySelector('#research-scores');
    list.replaceChildren();
    for (const [key,label] of Object.entries(criteria)) {
      const item = document.createElement('div');
      const name = document.createElement('dt'); name.textContent = label;
      const value = document.createElement('dd');
      value.textContent = Number.isInteger(data.scores[key]) ? data.scores[key].toFixed(1) : String(data.scores[key]);
      item.append(name,value); list.append(item);
    }
    document.querySelector('#research-notice').textContent = data.notice;
    document.querySelector('#research-receipt').textContent = `${data.model} · Training run ${data.training_run_id}`;
    results.hidden = false;
    status.textContent = `Request completed in ${((performance.now()-started)/1000).toFixed(1)} seconds.`;
    results.scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) { status.textContent = error.message; status.dataset.error = 'true'; }
  finally { controls.forEach(control => { control.disabled = false; }); }
});
