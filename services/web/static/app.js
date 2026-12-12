import {streamedRequest,generatedRequest,startProgress} from './progress.js';
const backgroundVideo = document.querySelector('.page-background-video');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
if (backgroundVideo && !reducedMotion.matches) {
  const playBackground = () => backgroundVideo.play().catch(() => {});
  backgroundVideo.addEventListener('canplay', playBackground, { once: true });
  if (backgroundVideo.readyState >= 3) playBackground();
  document.addEventListener('pointerdown', () => {
    if (backgroundVideo.paused) playBackground();
  }, { once: true });
}
const $=id=>document.getElementById(id);
const isMoE=scorer=>scorer?.mode==='modernbert_moe_finetuned'||scorer?.scorer_format==='modernbert-moe-v1';
const scorerName=scorer=>isMoE(scorer)?'Fine-tuned ModernBERT MoE':scorer?.mode==='qwen_numeric_finetuned'?'Fine-tuned Qwen':'Trained scorer';
const feedbackCredit=r=>r.scoring?`Scores by ${scorerName(r.scoring)} · Feedback by Gemini with official IELTS guidance`:'Assessed with Google Gemini and official IELTS guidance';
function essayCredit(result){
  if(!result.evaluation)return '';
  const scorer=scorerName(result.evaluation);
  return result.revision_history?.length>1
    ? `Gemini wrote and revised this essay using ${scorer}’s independent scores and the official IELTS rubric. ${scorer} checked the final draft without seeing your target band.`
    : `Gemini wrote this essay using the official IELTS rubric. ${scorer} checked it without seeing your target band; no revision was needed.`;
}
let report=null,brief=null,feedbackInput=null,flowMode='gemini-rag';
let scoreOnly = false;
let localScore = null;
const criterionNames = {
  TR: 'Task Response', CC: 'Coherence and Cohesion',
  LR: 'Lexical Resource', GRA: 'Grammatical Range and Accuracy',
};
const hasCurrentReview=()=>report&&feedbackInput?.prompt===$('prompt').value.trim()&&feedbackInput?.essay===$('essay').value.trim();
const escapeHtml=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
for (const [value,label] of [['5.5-6.5','Band 5.5–6.5'],['6.5-7.5','Band 6.5–7.5'],['7.5+','Band 7.5+']]) $('goal-band').add(new Option(label,value,false,value==='6.5-7.5'));
function error(text){$('error').textContent=text;$('error').classList.toggle('hidden',!text)}
function screen(name){
  if (scoreOnly) {
    if (name === 'feedback') {
      if (!localScore) {
        error('Score your draft first.');
        return;
      }
      name = 'local-scores';
    }
    if (name === 'goals' || name === 'model') {
      error('Configure Vertex AI to enable reference essays.');
      return;
    }
  }
  if(name==='goals'&&flowMode==='qwen-gemini-v1'&&!hasCurrentReview()){error('Review your current essay first, then choose your writing target.');return}if(name==='feedback'&&!report){error('Review your draft first to see feedback.');return}if(name==='model'&&!brief){error('Generate your model essay first.');return}error('');document.querySelectorAll('.screen').forEach(e=>e.classList.toggle('hidden',e.id!==name));document.querySelectorAll('.steps button').forEach(e=>e.classList.toggle('active',e.dataset.step===(name==='local-scores'?'feedback':name)));window.scrollTo({top:0,behavior:'smooth'})}
document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>screen(b.dataset.step)));
$('essay').addEventListener('input',()=>{$('word-count').textContent=`${$('essay').value.trim().split(/\s+/).filter(Boolean).length} words`});
const sample={"prompt":"School children are becoming far too dependent on computers and this is having an alarming effect on reading and writing skills. Teachers need to avoid using computers in the classroom at all costs and go back to teaching basic study skills.\n\nTo what extent do you agree or disagree?","essay":"Children are born into the digital world. From young age, they know how to operate computers, iPad, and TV. It is part of their daily life. School age children is no exception to the use of computers. They are confident users of computers and very dependent on them which can lead to decline in reading and writing skills. Some teachers utilise the computers well in their lessons, while others avoid the use of computers in their classrooms. I believe good balance of both is needed to help students’ reading and writing skills to improve.\n\nComputers can help students with reading. For example, if students come across unknown words, they can search the unknown words and hear the pronunciation. If it was not for the computers, they have to find someone who knows how to pronounce the words for them. Therefore, computers can play positive role in students’ reading skills.\n\nOn the other hands, writing skills need to be improved by lots of handwritten works. If students are using computers all the time and getting the help of autocorrection, they will not improve their writing skills. They will not know how to edit as autocorrect is doing the job for them.\n\nIn conclusion, I believe that teachers should not allow students to do all the work on the computers especially writing tasks. However, teacher should not avoid the use of computer as computers can be a great help if they use it effectively. Rather than avoiding computers that students are so used to, teachers need to come up with how to use it effectively to enhance students’ reading and writing skills."};
$('sample').addEventListener('click',()=>{$('prompt').value=sample.prompt;$('essay').value=sample.essay;$('essay').dispatchEvent(new Event('input'));error('')});
function sourceLink(source, label) {
  const title = source.source_id === 'ielts-writing-band-descriptors-2023'
    ? 'IELTS Writing Band Descriptors' : source.source_title || source.source_id;
  return `<a href="${escapeHtml(source.source_url)}#page=${escapeHtml(source.page)}" target="_blank" rel="noopener">${escapeHtml(label || `${title} · Page ${source.page}`)} ↗</a>`;
}
const normalizeQuote = quote => (quote || '').trim().replace(/\s+/g, ' ');
function officialFocusHtml(detail) {
  if (!detail?.official_standard) return '';
  return `<p class="feedback-standard"><strong>Official focus:</strong> ${escapeHtml(normalizeQuote(detail.official_standard))}
    ${detail.source ? sourceLink(detail.source, 'Source') : ''}</p>`;
}
function findingHtml(detail, anchor) {
  return `<div class="feedback-finding"${anchor}>
    ${officialFocusHtml(detail)}
    <blockquote>“${escapeHtml(detail.essay_quote)}”</blockquote>
    <p>${escapeHtml(detail.explanation)}</p>
  </div>`;
}
function distinctFindings(details, limit, excluded = []) {
  const seen = new Set(['', ...excluded]);
  const findings = [];
  for (const detail of details) {
    const quote = normalizeQuote(detail.essay_quote);
    if (seen.has(quote)) continue;
    seen.add(quote);
    findings.push(detail);
    if (findings.length === limit) break;
  }
  return findings;
}
function reviewExamples(c) {
  const revisions = c.examples?.length ? c.examples : [c.example];
  const originalQuotes = revisions.map(example => normalizeQuote(example.before));
  const strengths = c.subcriteria.filter(detail => detail.judgment === 'strength');
  const gaps = c.subcriteria.filter(detail => detail.judgment !== 'strength');
  const preferredStrengths = distinctFindings(strengths, 2, originalQuotes);
  const visibleStrengths = preferredStrengths.length ? preferredStrengths : distinctFindings(strengths, 1);
  const usedQuotes = [...originalQuotes, ...visibleStrengths.map(detail => normalizeQuote(detail.essay_quote))];
  return {
    strengths: visibleStrengths,
    otherGaps: distinctFindings(gaps, 1, usedQuotes),
    revisions: revisions.map(example => ({...example,
      finding: gaps.find(detail => normalizeQuote(detail.essay_quote) === normalizeQuote(example.before))}))
  };
}
function overallText(result) {
  if (result.overall_feedback) return result.overall_feedback;
  const criteria = [...result.criteria].sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  return [...new Set([criteria[0]?.rationale, criteria.at(-1)?.next_step])].filter(Boolean).join(' ');
}
function detailHtml(c, examples, modelTarget) {
  const model = modelTarget != null;
  const scored = Number.isFinite(c.score);
  const nextBand = scored ? Math.min(9, Math.floor(c.score) + 1) : Math.ceil(modelTarget);
  const {strengths, otherGaps, revisions} = examples;
  const descriptor = c.rubric.find(row => row.band === nextBand) || (!scored && c.standard_references?.refinement?.source);
  const heading = !scored ? 'How to strengthen this criterion' : c.score === 9 ? 'How to sustain Band 9' : `What to improve for Band ${nextBand}`;
  const anchor = key => model ? ` id="model-note-${key}" tabindex="-1"` : '';
  return `
    <p class="feedback-criterion">${escapeHtml(c.name)}${scored ? ` · Band ${c.score.toFixed(1)}` : ''}</p>
    <h2 id="${model ? 'model-criterion-title' : 'feedback-criterion-title'}">${escapeHtml(c.title)}</h2>
    <p class="rationale">${escapeHtml(c.rationale)}</p>
    <section class="feedback-section">
      <h3>What already works</h3>
      ${strengths.length ? strengths.map((detail, index) => findingHtml(detail, anchor(`strength-${index}`))).join('') : '<p>No clear strength was identified for this criterion in this draft.</p>'}
    </section>
    <section class="feedback-section">
      <h3>${heading}</h3>
      ${c.higher_band_gap ? `<p class="feedback-gap">${escapeHtml(c.higher_band_gap)}</p>` : ''}
      ${descriptor ? `<p class="feedback-source">${sourceLink(descriptor, `Official Band ${descriptor.band ?? nextBand} descriptor`)}</p>` : ''}
      ${otherGaps.map((detail, index) => findingHtml(detail, anchor(`gap-${index}`))).join('')}
      <div class="feedback-next-step">
        <h4>What to change</h4>
        <p>${escapeHtml(c.next_step)}</p>
      </div>
      <div class="feedback-revisions">
        <h4>Sentences to improve</h4>
        ${revisions.map((revision, index) => `<div class="feedback-revision"${anchor(`revision-${index}`)}>
          <h5>${revision.kind === 'refinement' ? 'Optional refinement' : 'Revision'} ${index + 1}</h5>
          ${officialFocusHtml(revision.finding)}
          <div class="example">
            <div><small>${model ? 'From the model essay' : 'Your original'}</small>${escapeHtml(revision.before)}</div>
            <div><small>Suggested revision</small>${escapeHtml(revision.after)}</div>
          </div>
          ${revision.reason || revision.finding ? `<p class="feedback-revision-note"><strong>Why this change?</strong> ${escapeHtml(revision.reason || revision.finding.explanation)}</p>` : ''}
        </div>`).join('')}
      </div>
    </section>`;
}
function calculationHtml(report) {
  const calculation = report.score_calculation;
  if (!calculation) return '';
  const scores = calculation.criterion_scores.map(score => Number(score).toFixed(1)).join(' + ');
  return `<details class="calculation">
    <summary>How your score is calculated</summary>
    <p>(${scores}) ÷ 4 = <b>${escapeHtml(calculation.raw_mean)}</b> → <b>${escapeHtml(calculation.rounded_band)}</b></p>
    <small>Each criterion has equal weight. The exact mean is converted to a half-band practice estimate: .25 rounds to .5; .75 rounds to the next whole band. Official descriptor rows use whole bands.</small>
  </details>`;
}
function renderCriteria(criteria, tabsId, detailId, modelTarget) {
  const tabs = $(tabsId);
  const detail = $(detailId);
  tabs.innerHTML = criteria.map((c, index) => `
    <button type="button" data-criterion="${index}" aria-pressed="false" aria-controls="${detailId}">
      <strong>${escapeHtml(c.name)}</strong>
      ${Number.isFinite(c.score) ? `<span class="criterion-score">${c.score.toFixed(1)}</span>` : ''}
    </button>`).join('');
  const select = index => {
    const c = criteria[index];
    for (const button of tabs.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.criterion) === index));
    }
    const examples = reviewExamples(c);
    detail.innerHTML = detailHtml(c, examples, modelTarget);
    if (modelTarget != null) annotateModelEssay(brief.essay, examples);
  };
  tabs.onclick = event => {
    const button = event.target.closest('button[data-criterion]');
    if (button && button.getAttribute('aria-pressed') !== 'true') select(Number(button.dataset.criterion));
  };
  select(0);
}
async function showLocalScore(payload) {
  const button = $('review');
  button.disabled = true;
  button.textContent = 'Scoring your writing…';
  try {
    const response = await fetch('/api/research-score', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      throw Error(typeof result.detail === 'string' ? result.detail : 'Check the question and essay, then try again.');
    }
    localScore = result;
    $('local-score-summary').innerHTML =
      `<div><span>Estimated Task 2 band</span><strong>${result.overall_band.toFixed(1)}</strong></div>` +
      calculationHtml(result);
    $('local-score-criteria').innerHTML = Object.entries(criterionNames).map(([code, name]) =>
      `<div><span>${name}</span><strong>${result.scores[code].toFixed(1)}</strong></div>`).join('');
    screen('feedback');
  } finally {
    button.disabled = false;
    button.textContent = 'Score my writing →';
  }
}

$('essay-form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = $('review');
  const payload = { prompt: $('prompt').value, essay: $('essay').value };
  error('');
  if (scoreOnly) {
    try { await showLocalScore(payload); }
    catch (failure) { error(failure.message); }
    return;
  }

  const progress = startProgress('feedback');
  button.textContent = 'Reviewing your writing…';
  try {
    report = await streamedRequest('/api/feedback/stream', payload, progress.update);
    feedbackInput = { prompt: payload.prompt.trim(), essay: payload.essay.trim() };
    $('feedback-notice').textContent = (isMoE(report.scoring)
      ? 'These are practice estimates. Gemini uses the four scores and official IELTS guidance to explain your next steps.'
      : report.summary) + (report.session_reused ? ' Showing your verified review from this tab.' : '');
    $('feedback-overall').textContent = overallText(report);
    $('score-summary').innerHTML =
      `<div><span>Estimated Task 2 band</span><strong>${report.overall_band.toFixed(1)}</strong></div>` +
      `<p>${report.word_count} words · Four equally weighted criteria<br>${feedbackCredit(report)}</p>` +
      calculationHtml(report);
    renderCriteria(report.criteria, 'criteria-tabs', 'feedback-detail');
    screen('feedback');
  } catch (failure) {
    error(failure.message);
  } finally {
    progress.stop();
    button.textContent = 'Review my writing →';
  }
});
function annotatedParagraph(paragraph, notes) {
  const matches = [];
  for (const note of notes) {
    const quote = note.quote.trim();
    const start = quote ? paragraph.indexOf(quote) : -1;
    if (start !== -1) matches.push({...note, start, end: start + quote.length});
  }
  matches.sort((a, b) => a.start - b.start);
  let html = '';
  let offset = 0;
  for (const match of matches) {
    if (match.start < offset) continue;
    const text = paragraph.slice(match.start, match.end);
    const label = match.tone === 'strength' ? 'Strength' : 'Needs work';
    html += escapeHtml(paragraph.slice(offset, match.start));
    html += `<a class="essay-mark essay-mark-${match.tone}" href="#model-note-${match.key}" aria-label="${label}: ${escapeHtml(text)}">${escapeHtml(text)}</a>`;
    offset = match.end;
  }
  return `<p>${html}${escapeHtml(paragraph.slice(offset))}</p>`;
}
function annotateModelEssay(essay, {strengths, otherGaps, revisions}) {
  const notes = [
    ...revisions.map((revision, index) => ({quote:revision.before, tone:'gap', key:`revision-${index}`})),
    ...strengths.map((detail, index) => ({quote:detail.essay_quote, tone:'strength', key:`strength-${index}`})),
    ...otherGaps.map((detail, index) => ({quote:detail.essay_quote, tone:'gap', key:`gap-${index}`}))
  ];
  $('model-essay-text').innerHTML = essay.split(/\n\s*\n/).map(paragraph => annotatedParagraph(paragraph, notes)).join('');
}
$('model-essay-text').addEventListener('click', event => {
  const link = event.target.closest('a.essay-mark');
  if (!link) return;
  const note = $(link.hash.slice(1));
  if (!note) return;
  event.preventDefault();
  note.focus({preventScroll: true});
  note.scrollIntoView({block: 'center'});
});
function showModelEssay() {
  const target = brief.requirements.target_band;
  const range = brief.target_range || brief.requirements.target_range;
  const rangeLabel = range === '7.5+' ? '7.5+' : range?.replace('-', '–');
  $('model-notice').textContent = [essayCredit(brief), brief.notice].filter(Boolean).join(' ');
  $('model-overall').textContent = overallText(brief.commentary);
  $('model-meta').textContent = `${brief.word_count} words · Target ${rangeLabel ? `Band ${rangeLabel}` : `Band ${target.toFixed(1)}`}`;
  $('model-title').textContent = brief.title;
  const estimate = brief.commentary.overall_band;
  $('model-estimate-value').textContent = Number.isFinite(estimate) ? estimate.toFixed(1) : '';
  $('model-estimate').classList.toggle('hidden', !Number.isFinite(estimate));
  const comparison = $('score-comparison');
  const rows = brief.commentary.criteria.map(item => {
    const draft = report?.criteria.find(c => c.criterion === item.criterion && c.name === item.name);
    if (!Number.isFinite(draft?.score) || !Number.isFinite(item.score)) return '';
    const change = item.score - draft.score;
    const label = change > 0 ? '+' + change.toFixed(1) : change.toFixed(1);
    return `<tr><th scope="row">${escapeHtml(item.name)}</th>
      <td>${draft.score.toFixed(1)}</td><td>${item.score.toFixed(1)}</td>
      <td class="${change > 0 ? 'gain' : change < 0 ? 'loss' : ''}">${label}</td></tr>`;
  });
  comparison.hidden = !hasCurrentReview() || rows.length !== 4 || !rows.every(Boolean);
  comparison.innerHTML = comparison.hidden ? '' : `<table>
    <caption>How the two essays compare</caption>
    <thead><tr><th scope="col">Criterion</th><th scope="col">Draft</th>
    <th scope="col">Model</th><th scope="col">Change</th></tr></thead>
    <tbody>${rows.join('')}</tbody></table>
    <small>These estimates compare two essays on the same question. They do not measure your progress over time.</small>`;
  renderCriteria(brief.commentary.criteria, 'model-assessment-tabs', 'model-assessment-detail', target);
  screen('model');
}
$('goals-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (flowMode === 'qwen-gemini-v1' && !hasCurrentReview()) {
    error('Review your current essay first, then choose your writing target.');
    return;
  }
  if ($('prompt').value.trim().length < 10) {
    error('Add your essay question in step 1 first.');
    return;
  }
  if (!$('essay').value.trim() && !$('position').value.trim()) {
    error('Add your original essay in step 1, or enter a position below.');
    return;
  }
  const progress = startProgress('model');
  const button = $('prepare');
  button.textContent = 'Writing and preparing feedback…';
  error('');
  try {
    brief = await generatedRequest({
      prompt: $('prompt').value,
      source_essay: $('essay').value,
      target_band: {'5.5-6.5':6,'6.5-7.5':7,'7.5+':8}[$('goal-band').value],
      target_range: $('goal-band').value,
      position: $('position').value,
      ideas: $('ideas').value
    }, progress.update);
    showModelEssay();
  } catch (err) {
    error(err.message);
  } finally {
    progress.stop();
    button.textContent = 'Generate my model essay →';
  }
});
$('download').addEventListener('click',()=>{if(!brief)return;const text=`${brief.title}\n\n${brief.essay}\n\nTarget band range: ${brief.target_range || brief.requirements.target_range || brief.requirements.target_band}\n\n${essayCredit(brief)||brief.commentary.summary}\n\nOverall feedback: ${overallText(brief.commentary)}\n\n${brief.commentary.criteria.map(c=>`${c.name}\n${c.rationale}\nNext step: ${c.next_step}\n${(c.examples?.length ? c.examples : [c.example]).map(e => `${e.before} → ${e.after}${e.reason ? ` (${e.reason})` : ''}`).join('\n')}\nSources: ${c.rubric.map(r=>r.source_url+'#page='+r.page).join(' ')}\n`).join('\n')}`;const blob=new Blob([text],{type:'text/plain'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='stepwise-model-essay.txt';link.click();URL.revokeObjectURL(url)});
$('review').disabled = true;
fetch('/api/ready').then(response => {
  if (!response.ok) throw Error('Local API or rubric unavailable');
  return response.json();
}).then(ready => {
  flowMode = ready.scoring_flow || 'gemini-rag';
  $('connection').textContent = 'Official IELTS rubric connected';
  $('connection-dot').classList.add('ready');
  if (!isMoE(ready.scorer)) return;

  scoreOnly = ready.generation?.project_configured === false;
  const roles = $('model-roles');
  roles.textContent = scoreOnly
    ? 'Score your essay on this computer. Connect Vertex AI to add written feedback and reference essays.'
    : 'Fine-tuned ModernBERT MoE scores your essay. Gemini writes your feedback and a reference essay. MoE checks the draft independently and its scores guide any Gemini revision.';
  roles.classList.remove('hidden');
  if (scoreOnly) {
    $('review').textContent = 'Score my writing →';
    $('privacy-note').textContent = 'This score is computed locally. Stepwise does not save your draft.';
    const steps = document.querySelector('.steps');
    steps.classList.add('scores-only');
    steps.querySelector('[data-step="feedback"]').textContent = 'Your Scores';
    steps.querySelectorAll('[data-step="goals"], [data-step="model"]')
      .forEach(button => { button.hidden = true; });
  }
}).catch(() => {
  $('connection').textContent = 'Stepwise connection unavailable. Please retry shortly.';
}).finally(() => { $('review').disabled = false; });
