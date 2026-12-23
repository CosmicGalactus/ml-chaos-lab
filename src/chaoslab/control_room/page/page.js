// Draws what /status says. Every text goes in as text and never as HTML, because an AI wrote some of them.

const EVERY = 5000  // milliseconds. The monitor measures just as often.
const DAY = 86400
const FAULTS = [
  ['A useless model goes on trial', 'bad_model.yaml'],
  ['A new model has learned amounts in another currency', 'feature_skew.yaml'],
  ['The amount is missing in many purchases', 'broken_schema.yaml'],
  ['People buy differently for 30 days', 'long_drift.yaml'],
]

const $ = (id) => document.getElementById(id)
const builder = (create) => (tag, attributes = {}, ...children) => {
  const node = create(tag)
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value)
  node.append(...children)
  return node
}
const make = builder((tag) => document.createElement(tag))
const draw = builder((tag) => document.createElementNS('http://www.w3.org/2000/svg', tag))
const ring = (state) => draw('svg', {class: 'ring', 'data-state': state, 'aria-hidden': true}, draw('use', {href: '#ring'}))

// The simulated clock has no time zone. It comes as UTC and is shown as UTC.
const formatter = (options) => {
  const format = new Intl.DateTimeFormat('en-GB', {timeZone: 'UTC', ...options})
  return (seconds) => format.format(seconds * 1000)
}
const asDay = formatter({day: 'numeric', month: 'short'})
const asTime = formatter({day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'})
const asClock = formatter({weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', hour: '2-digit', minute: '2-digit'})

let story = null
let heard = 0  // when it came, on this computer's clock
let pinned = null  // the round that the slider points to. Null means the newest.
let hovered = null

// Draw something again, and leave the keyboard where it was.
function swap(parent, nodes) {
  const key = parent.contains(document.activeElement) && document.activeElement.dataset.key
  parent.replaceChildren(...nodes)
  if (key) parent.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({preventScroll: true})
}

// ---- the state ----

function sayHeadline(text) {  // a screen reader reads it out loud, so only when it is news
  if ($('headline').textContent !== text) $('headline').textContent = text
}

function showState() {
  document.body.classList.toggle('live', document.body.dataset.state !== 'unknown')
  document.body.dataset.state = story.state
  document.title = `${story.headline} · ML Chaos Lab`
  sayHeadline(story.headline)
  $('text').textContent = story.text
  const incident = story.incidents.find(({id}) => id === story.about)
  $('steps').replaceChildren(...(incident ? incident.steps.map(step) : []))
  swap($('your-turn'), incident ? decide(incident) : [])
}

function step({name, text, at}) {
  return make('li', {class: at ? 'done' : text ? 'now' : 'later'},
    make('strong', {}, name), ' ', make('time', {}, at ? asTime(at) : ''), make('p', {}, text))
}

function decide({commands}) {
  return commands.length ? [make('p', {}, 'You can tell the platform what to do:'), ...commands.map(command)] : []
}

function command(text) {
  const button = make('button', {type: 'button', 'data-key': text}, 'Copy')
  button.addEventListener('click', async () => {
    await navigator.clipboard.writeText(text)
    button.textContent = 'Copied'
    setTimeout(() => { button.textContent = 'Copy' }, 2000)
  })
  return make('div', {class: 'command'}, make('code', {}, text), button)
}

function tick() {
  if (!story?.clock) return
  const {at, age, speed} = story.clock
  // Between two looks, the clock runs on by itself. It stops if nothing new comes.
  const since = Math.min(age + (performance.now() - heard) / 1000, 15)
  const running = story.state !== 'unknown' && speed > 0
  $('clock').textContent = asClock(running ? at + since * speed : at)
  $('speed').textContent = running ? `simulated: a day takes ${Math.round(DAY / speed)} seconds` : 'simulated'
}

// ---- the graphs ----

const written = {
  share: (value) => `${Number((value * 100).toFixed(value < 0.1 ? 1 : 0))}%`,
  times: (value) => `${Number(value.toFixed(1))}×`,
  number: (value) => value.toFixed(2),
}
const isBeyond = ({good, values, limits}, i) =>
  values[i] !== null && limits[i] !== null && (good === 'high' ? values[i] < limits[i] : values[i] > limits[i])

function span() {
  const times = story.times
  const last = times.at(-1) ?? 0
  const days = document.querySelector('[name=span]:checked').value
  const first = days === 'all' ? times[0] ?? 0 : Math.max(times[0], last - days * DAY)
  return [first, Math.max(last, first + 14 * DAY)]
}

function path(xs, ys) {
  let text = '', pen = 'M'
  ys.forEach((y, i) => {
    if (y !== null) text += `${pen}${xs[i].toFixed(1)} ${y.toFixed(1)}${pen === 'M' ? 'h0' : ''}`
    pen = y === null ? 'M' : 'L'
  })
  return text
}

function area(xs, ys, edge) {
  const known = ys.flatMap((y, i) => y === null ? [] : [i])
  if (!known.length) return ''
  return `M${xs[known[0]]} ${edge}` + known.map((i) => `L${xs[i]} ${ys[i]}`).join('') + `L${xs[known.at(-1)]} ${edge}Z`
}

function roundUp(value) {
  const unit = 10 ** Math.floor(Math.log10(value))
  return unit * [1, 1.5, 2, 3, 4, 5, 6, 8, 10].find((step) => step * unit >= value * 0.999)
}

function showSigns() {
  const [from, to] = span()
  const seen = story.times.flatMap((time, i) => time >= from ? [i] : [])
  const x = (time) => Math.min(Math.max((time - from) / (to - from), 0), 1) * 1000
  const xs = seen.map((i) => x(story.times[i]))
  $('signs').replaceChildren(...story.signs.map((sign) => {
    const pick = (list) => seen.map((i) => list[i])
    const numbers = pick(sign.values).filter((value) => value !== null)
    const low = Math.min(sign.scale[0], ...numbers.map((value) => Math.floor(value * 10) / 10))
    const high = Math.max(...numbers) > sign.scale[1] ? roundUp(Math.max(...numbers)) : sign.scale[1]
    const y = (value) => value === null ? null : 96 - (value - low) / (high - low) * 92
    const values = pick(sign.values).map(y)
    const limits = pick(sign.limits).map(y)
    const beyond = seen.map((i) => isBeyond(sign, i) ? y(sign.values[i]) : null)
    return make('div', {class: 'sign'},
      make('div', {class: 'label'}, make('h3', {}, sign.name), make('p', {class: 'value'}), make('p', {}, sign.about)),
      draw('svg', {viewBox: '0 0 1000 100', preserveAspectRatio: 'none', 'aria-hidden': true},
        draw('path', {class: 'allowed', d: area(xs, limits, y(sign.good === 'high' ? high : low))}),
        ...story.incidents.flatMap((incident) => bands(incident, x)),
        draw('path', {class: 'limit', d: path(xs, limits)}),
        draw('path', {class: 'known', d: path(xs, values)}),
        draw('path', {class: 'beyond', d: path(xs, beyond)})),
      make('div', {class: 'scale', 'aria-hidden': true}, make('span', {}, written[sign.unit](high)), make('span', {}, written[sign.unit](low))))
  }))
  showAxis(from, to, x)
  showMoment()
}

function bands({state, from, eased, until}, x) {
  const now = story.times.at(-1)
  const band = (name, start, end) => draw('rect', {class: name, x: x(start), y: 0, height: 100, width: Math.max(x(end) - x(start), 0)})
  return [band(state === 'human' ? 'left-alone' : 'harm', from, eased ?? until ?? now),
    ...(eased ? [band('watch', eased, until ?? now)] : [])]
}

function showAxis(from, to, x) {
  const at = (node, time) => { node.style.left = `${x(time) / 10}%`; return node }
  const days = (to - from) / DAY
  const every = days > 45 ? 14 : days > 20 ? 7 : 2
  const first = Math.ceil(from / DAY) * DAY
  $('days').replaceChildren(...Array.from({length: Math.floor((to - first) / DAY / every) + 1}, (_, i) =>
    at(make('span', {}, asDay(first + i * every * DAY)), first + i * every * DAY)))
  let before = -Infinity
  swap($('marks'), [...story.incidents].reverse().filter(({until}) => (until ?? to) >= from).map((incident) => {
    const mark = at(make('a', {class: 'mark', 'data-state': incident.state, href: `#incident-${incident.id}`, 'data-key': incident.id,
      'aria-label': `Incident ${incident.id}: ${incident.title}`}, String(incident.id)), incident.from)
    if (x(incident.from) - before < 28) mark.classList.add('second-row')
    else before = x(incident.from)
    return mark
  }))
  const slider = $('moment')
  Object.assign(slider, {min: from, max: to, value: story.times[pinned ?? story.times.length - 1] ?? to})
}

function showMoment() {
  const newest = story.times.length - 1
  const i = hovered ?? pinned ?? newest
  const looksBack = i !== newest
  const [from, to] = span()
  $('line').hidden = !looksBack
  $('line').style.left = `${(story.times[i] - from) / (to - from) * 100}%`
  $('moment-text').textContent = i < 0 ? '' : looksBack ? asTime(story.times[i]) : 'Now'
  const read = story.signs.map((sign, n) => {
    const value = sign.values[i] ?? null, limit = sign.limits[i] ?? null, beyond = isBeyond(sign, i)
    const allowed = limit === null ? '' : `${sign.good === 'high' ? 'at least' : 'at most'} ${written[sign.unit](limit)}`
    const shown = value === null ? 'not known' : written[sign.unit](value)
    const node = $('signs').children[n].querySelector('.value')
    node.classList.toggle('beyond', beyond)
    node.replaceChildren(make('b', {}, shown), ' ', beyond ? `too ${sign.good === 'high' ? 'low' : 'high'}, ${allowed} is allowed` : allowed)
    return `${sign.name}: ${shown}`
  })
  $('moment').setAttribute('aria-valuetext', i < 0 ? '' : `${asTime(story.times[i])}. ${read.join(', ')}`)
}

function nearest(time) {
  let best = 0
  story.times.forEach((other, i) => { if (Math.abs(other - time) < Math.abs(story.times[best] - time)) best = i })
  return best
}

function showTable() {
  if (!$('table').open) return
  const lastOfDay = story.times.flatMap((time, i) =>
    Math.floor(time / DAY) !== Math.floor((story.times[i + 1] ?? Infinity) / DAY) ? [i] : []).reverse()
  $('table').querySelector('div').replaceChildren(make('table', {},
    make('thead', {}, make('tr', {}, make('th', {scope: 'col'}, 'End of'), ...story.signs.map(({name}) => make('th', {scope: 'col'}, name)))),
    make('tbody', {}, ...lastOfDay.map((i) => make('tr', {}, make('th', {scope: 'row'}, asDay(story.times[i])),
      ...story.signs.map((sign) => make('td', isBeyond(sign, i) ? {class: 'beyond'} : {},
        sign.values[i] === null ? '–' : written[sign.unit](sign.values[i]) + (isBeyond(sign, i) ? ' !' : ''))))))))
}

// ---- incidents and releases ----

function showIncidents() {
  const open = new Set([...document.querySelectorAll('.incident[open]')].map(({id}) => id))
  const isNew = (incident) => incident.state !== 'over' && !$(`incident-${incident.id}`)
  const nodes = story.incidents.map((incident) => {
    const node = make('details', {class: 'incident', id: `incident-${incident.id}`},
      make('summary', {'data-key': incident.id}, ring(incident.state), make('span', {class: 'number'}, String(incident.id)),
        make('strong', {}, incident.title), make('time', {}, asTime(incident.from)), make('span', {class: 'result'}, incident.result)),
      make('ol', {class: 'steps'}, ...incident.steps.map(step)), ...decide(incident), ...evidence(incident), ...ai(incident))
    node.open = open.has(node.id) || isNew(incident)
    return node
  })
  swap($('incidents'), nodes.length ? nodes : [make('p', {}, 'Nothing so far. You can change that further down.')])
}

function evidence({evidence: numbers, decided_by: who}) {
  if (!numbers.length) return []
  const columns = {Number: 'name', Measured: 'value', ...(numbers.some(({limit}) => limit) && {Allowed: 'limit'})}
  return [make('table', {},
    make('caption', {}, who ? `What spoke for it, according to ${who}` : 'What spoke for it'),
    make('thead', {}, make('tr', {}, ...Object.keys(columns).map((title) => make('th', {scope: 'col'}, title)))),
    make('tbody', {}, ...numbers.map((number) => make('tr', {}, ...Object.values(columns).map((key) =>
      key === 'name' ? make('th', {scope: 'row'}, number.name) : make('td', {}, number[key]))))))]
}

function ai({ai: found}) {
  if (!found) return []
  const cost = found.dollars ? `$${found.dollars.toFixed(2)}` : 'nothing'
  return [make('div', {class: 'ai'},
    make('h3', {}, 'What the investigator says'), make('p', {}, found.text),
    make('dl', {},
      ...[['Investigator', found.name], ['Its answer', found.says || 'none'], ['The simple rules say', found.rules_say],
        ['Looks it took', found.looks], ['Time', `${Math.round(found.seconds)} seconds`], ['Cost', cost]]
        .flatMap(([name, value]) => [make('dt', {}, name), make('dd', {}, String(value))])))]
}

function showReleases() {
  $('releases').replaceChildren(...story.releases.map(({at, text, by}) =>
    make('li', {}, make('time', {}, at ? asTime(at) : 'Start'), make('p', {}, text, by ? make('span', {}, ` (${by})`) : ''))))
}

function showFaults() {
  if (!story.config) return
  $('faults').replaceChildren(...FAULTS.flatMap(([what, file]) =>
    [make('h3', {}, what), command(`python -m chaoslab.chaos.inject experiments/faults/${file} --now --config ${story.config}`)]),
  make('p', {}, 'For the last one, leave this running in another terminal. It trains the new model:'),
  command(`python -m chaoslab.training.retrain --watch --config ${story.config}`))
}

// ---- keeping it up to date ----

const shown = {}

function update(name, data, show) {  // only what has changed, so that nothing closes while someone reads it
  const text = JSON.stringify(data)
  if (shown[name] !== text) {
    shown[name] = text
    show()
  }
}

async function look() {
  try {
    const answer = await fetch('status')
    if (!answer.ok) throw new Error(answer.statusText)
    story = await answer.json()
    heard = performance.now()
    if (Math.max(pinned, hovered) >= story.times.length) pinned = hovered = null  // someone has started all over
    update('state', [story.state, story.headline, story.text, story.about, story.incidents], showState)
    update('signs', [story.times.at(-1), story.incidents], () => { showSigns(); showTable() })
    update('incidents', story.incidents, showIncidents)
    update('releases', story.releases, showReleases)
    update('faults', story.config, showFaults)
  } catch {
    shown.state = null
    document.body.dataset.state = 'unknown'
    sayHeadline('The platform does not answer')
    $('text').textContent = 'It is still starting, or it has stopped. This page asks again every five seconds.'
    $('steps').replaceChildren()
  }
  tick()
}

document.querySelectorAll('[name=span]').forEach((input) => input.addEventListener('change', () => { pinned = null; showSigns() }))
$('moment').addEventListener('input', ({target}) => {
  const i = nearest(Number(target.value))
  pinned = i === story.times.length - 1 ? null : i
  showMoment()
})
$('over').addEventListener('pointermove', ({clientX, currentTarget}) => {
  if (!story?.times.length) return
  const {left, width} = currentTarget.getBoundingClientRect()
  const [from, to] = span()
  hovered = nearest(from + (clientX - left) / width * (to - from))
  showMoment()
})
$('over').addEventListener('pointerleave', () => { hovered = null; if (story) showMoment() })
$('table').addEventListener('toggle', () => { if (story) showTable() })
addEventListener('hashchange', () => { const node = $(location.hash.slice(1)); if (node?.matches('details')) node.open = true })

look()
setInterval(() => { if (!document.hidden) look() }, EVERY)
setInterval(tick, 100)
document.addEventListener('visibilitychange', () => { if (!document.hidden) look() })
