"use strict";
// Every value is put on the page as text, never as HTML.
const token = document.querySelector("meta[name=studio-token]").content;
const main = document.getElementById("main"), note = document.getElementById("note");
// The address names the character and the step, so a reload or a second tab stays with the same one.
let state, chosen = "", step = "", dirty = false, noteTimer;

function el(tag, attrs = {}, ...inside) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "value" || (name in node && typeof value !== "string")) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...inside.filter((part) => part !== null && part !== undefined && part !== false));
  return node;
}

function say(text) {
  note.textContent = text;
  clearTimeout(noteTimer);
  noteTimer = setTimeout(() => { note.textContent = ""; }, 5000);
}

async function ask(path, body, raw) {
  const asked = chosen, options = { headers: { "X-Studio-Token": token, "X-Studio-Character": encodeURIComponent(asked) } };
  if (body !== undefined) Object.assign(options, { method: "POST", body: raw ? body : JSON.stringify(body) });
  let answer;
  try { answer = await fetch("/api/" + path, options); } catch { throw new Error("Studio is closed. Start it again the way you opened it."); }
  if (!answer.ok) throw new Error((await answer.json().catch(() => ({}))).error || "That did not work.");
  if (asked !== chosen) throw new Error("That was still for the character you had open before.");
  return answer.headers.get("Content-Type").startsWith("application/json") ? answer.json() : answer.blob();
}

// --- Page parts ---

/** One section of a step: what it is about on the left, its fields on the right. */
function part(title, about, ...body) {
  return el("section", { class: "part" }, el("div", {}, el("h2", {}, title), about && el("p", { class: "about" }, about)), el("div", { class: "body" }, ...body));
}

let count = 0;
function field(name, label, help, control, ...beside) {
  const id = "f" + (++count);
  control.id = id;
  control.dataset.name = name;
  if (help) control.setAttribute("aria-describedby", id + "h");
  return el("div", { class: "field" }, el("div", { class: "top" }, el("label", { for: id }, label), ...beside), control, help && el("span", { class: "help", id: id + "h" }, help));
}
const text = (name, label, help, value, more = {}) => field(name, label, help, el("input", { type: "text", value: value || "", autocomplete: "off", ...more }));
const area = (name, label, help, value, more = {}) => field(name, label, help, el("textarea", { value: value || "", maxLength: 20000, ...more }));
// Some browsers check spelling online: a text about the two of you is not for them.
const PRIVATE = { spellcheck: false };
const choice = (name, label, help, value, options) =>
  field(name, label, help, el("select", {}, ...options.map(([v, l]) => el("option", { value: v, selected: v === value }, l))));
/** Time zones by country. One that was saved before and is not on the list stays as it is. */
const zone = (name, label, help, value, ...first) => {
  const rows = [...first, ...state.options.timezones];
  return choice(name, label, help, value, rows.some(([z]) => z === value) ? rows : [[value, value], ...rows]);
};

/** The time zone of this computer: where a new persona starts, unless another is picked. "" when the browser does not say. */
const hereZone = () => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || ""; } catch { return ""; } };

// A password field would make the browser offer to save the key, often to an online account. This one is only covered with dots.
const COVERED = CSS.supports("-webkit-text-security", "disc") ? { type: "text", class: "covered" } : { type: "password" };

function secret(name, label, help) {
  const there = state.keys[name];
  return field(name, label, help, el("input", { ...COVERED, autocomplete: "off", autocapitalize: "off", spellcheck: false, placeholder: there ? "••••••••••••••••" : "" }),
    there && el("span", { class: "badge" }, "Saved, type to replace"),
    there && el("button", { type: "button", class: "link", "aria-label": `Remove: ${label}`, onclick: () => beside(() => ask("remove-key", { name }), "Removed.", name) }, "Remove"));
}

/** A setting on one line: what it is on the left, its value on the right. */
function setting(s) {
  const id = "f" + (++count), about = { id, "aria-describedby": s.help ? id + "h" : null };
  if (!s.help) delete about["aria-describedby"];
  const control = s.kind === "bool" ? el("input", { ...about, type: "checkbox", role: "switch", class: "switch", checked: s.value ? s.value === "true" : s.default })
    : el("input", { ...about, type: "text", autocomplete: "off", spellcheck: false, value: s.value, placeholder: s.placeholder || String(s.default) || (s.group === "Models" ? "Everyday model" : ""),
      ...(s.kind === "str" ? {} : { class: "amount", inputMode: "decimal" }) });
  control.dataset.name = s.name;
  return el("div", { class: s.kind === "str" ? "field wide" : "field" },
    el("div", {}, el("div", { class: "top" }, el("label", { for: id }, s.label)), s.help && el("span", { class: "help", id: id + "h" }, s.help)), control);
}

function command(line) {
  return el("div", { class: "command" }, el("code", {}, line), el("button", { type: "button", class: "button small", "aria-label": `Copy: ${line}`, onclick: async () => {
    try { await navigator.clipboard.writeText(line); say("Copied."); } catch { say("Copying did not work. Select the text instead."); }
  } }, "Copy"));
}

function values(from = main) {
  const found = {};
  for (const control of from.querySelectorAll("[data-name]")) found[control.dataset.name] = control.type === "checkbox" ? control.checked : control.value;
  return found;
}

function showErrors(errors) {
  note.textContent = "";
  for (const old of main.querySelectorAll(".error")) old.remove();
  for (const old of main.querySelectorAll(".wrong")) old.classList.remove("wrong");
  let first;
  for (const [name, why] of Object.entries(errors)) {
    const control = main.querySelector(`[data-name="${CSS.escape(name)}"]`) || main.querySelector(`[data-group="${CSS.escape(name)}"]`);
    if (!control) { say(why); continue; }
    const box = control.closest(".field, fieldset");
    box.classList.add("wrong");
    box.append(el("span", { class: "error" }, why));
    first = first || control;
  }
  if (first) (first.matches("fieldset") ? first.querySelector("input") : first).focus();
}

/** Run something that changes the state, then show the step again as it is now. */
async function act(what, done) {
  try {
    const result = await what();
    if (result && result.state) state = result.state;
    if (result && result.errors && Object.keys(result.errors).length) { showErrors(result.errors); return false; }
    dirty = false;
    draw();
    if (done) say(done);
    return result || true;
  } catch (error) { say(error.message); return false; }
}

/** Like act, for a button beside the fields: what is typed but not saved yet stays typed, except in the field called gone. */
async function beside(what, done, gone) {
  let typed = {}, unsaved = false;
  const result = await act(async () => {
    const answer = await what();
    typed = values();
    unsaved = dirty;
    return answer;
  }, done);
  if (!result || !unsaved) return;
  for (const control of main.querySelectorAll("[data-name]")) {
    if (control.dataset.name !== gone && control.dataset.name in typed) control[control.type === "checkbox" ? "checked" : "value"] = typed[control.dataset.name];
  }
  changed();
}

const place = () => steps.findIndex((one) => one.id === step);

function changed() {
  dirty = true;
  const now = main.querySelector(".bar .state");
  if (now) now.textContent = "Unsaved changes";
}

function bar(...inside) {
  const before = steps[place() - 1];
  return el("div", { class: "bar" }, before && el("button", { type: "button", class: "button back", onclick: () => go(before.id) }, "Back"), ...inside);
}

function form(title, lead, save, ...parts) {
  const run = async (onward) => {
    if (await act(save, "Saved.") && onward) go(steps[place() + 1].id);
  };
  main.replaceChildren(el("form", { class: "page", noValidate: true, oninput: changed, onsubmit: (event) => { event.preventDefault(); run(true); } },
    el("div", { class: "content" }, el("h1", {}, title), el("p", { class: "lead" }, lead), ...parts),
    bar(el("span", { class: "state", "aria-live": "polite" }), el("button", { type: "button", class: "button", onclick: () => run(false) }, "Save"),
      el("button", { type: "submit", class: "button main" }, "Save and continue"))));
}

// --- Steps ---

const persona = (changes) => ask("persona", { ...state.persona, ...changes });

function who() {
  const p = state.persona, picked = new Set(p.languages);
  const languages = el("fieldset", { "data-group": "languages" }, el("legend", { class: "skip" }, "Languages"),
    el("div", { class: "picks" }, ...Object.entries(state.options.languages).map(([code, name]) =>
      el("label", { class: "tick" }, el("input", { type: "checkbox", value: code, checked: picked.has(code) }), name))));
  const bundle = el("input", { type: "file", accept: ".zip", hidden: true, onchange: (e) => e.target.files[0] && act(() => ask("import", e.target.files[0], true), "Imported.") });
  form("Identity", "The facts on paper. Home, work, friends and the past are left open: the persona decides those while living.", () => {
    const v = values();
    const spoken = [...languages.querySelectorAll("input:checked")].map((box) => box.value);
    // The first language stays first: it is the one used when nothing else decides.
    spoken.sort((a, b) => (p.languages.indexOf(a) + 1 || 99) - (p.languages.indexOf(b) + 1 || 99));
    return persona({ ...v, handle: v.handle.trim().replace(/^@/, ""), languages: spoken });
  },
  state.exists ? null : el("p", { class: "notice" }, "Already have a persona file? ", el("button", { type: "button", class: "link", onclick: () => bundle.click() }, "Import it"), bundle),
  part("Name", "How the persona is called, in full and every day.",
    el("div", { class: "pair" }, text("full_name", "Full name", "", state.exists ? p.full_name : ""), text("given_name", "Everyday name", "", state.exists ? p.given_name : ""),
      text("native_name", "Name in another script", "Optional, such as 하미라.", p.native_name), choice("pronouns", "Pronouns", "", p.pronouns, state.options.pronouns.map((o) => [o, o])))),
  part("Age and place", "",
    el("div", { class: "pair" }, field("birthday", "Birthday", "Has to be 18 or older.", el("input", { type: "date", value: state.exists ? p.birthday : "" })),
      zone("home_timezone", "Time zone at the start", "The nearest city in their country. Gives their clock and weather until their home names a town.", state.exists ? p.home_timezone : hereZone() || p.home_timezone))),
  part("Bluesky", "Optional: a public account made for this persona. Without one they only talk with you on Telegram.", text("handle", "Handle", "Empty for none, or such as name.bsky.social. Letters, digits and hyphens only.", p.handle)),
  part("Languages", "What they read and write in public. Posts in other languages are passed over.", languages));
}

const prompts = (changes) => ask("prompts", { ...state.prompts, ...changes });

function character() {
  form("Character", "Write to the persona in your own words, such as “You are curious and a little stubborn”. Traits, humour, tastes and flaws work better than rules.",
    () => prompts(values()),
    part("How to write it", "What fills most of the text fills most of their talk.",
      el("ul", { class: "tips" }, ...[
        ["Start with the person, not the hobby.", "How are they with people? What makes them laugh, and what gets on their nerves? What are they like when tired, or wrong?"],
        ["One sentence for each interest.", "Name several of different kinds. If one hobby is in every second sentence, they will talk about little else."],
        ["Add something that does not fit.", "A flaw, a contradiction, something they are bad at. It makes them less predictable."],
        ["Say how they talk, without example lines.", "Dry, blunt, chatty, slow to open up? Example lines come back word for word."],
        ["Leave their life open.", "Home, job, friends and routines are theirs to choose."],
        ["Check it at the end.", "Read it once without the sentences about the main hobby. If hardly anyone is left, write more about the person."],
      ].map(([what, why]) => el("li", {}, el("strong", {}, what), " ", why)))),
    part("Everywhere", "Shapes every decision and the private chat.", area("personality", "Character", "", state.prompts.personality)),
    part("In public", "Only for a persona with a Bluesky account. The only text that reaches Bluesky posts and replies. Describe the same person, and keep anything private out of it.",
      area("public_personality", "Public character", "", state.prompts.public_personality)));
}

function telegram() {
  const op = state.persona.operator;
  const people = el("div", { "aria-live": "polite" });
  const find = async () => {
    const typed = values().TELEGRAM_BOT_TOKEN;
    try {
      if (typed) await ask("keys", { TELEGRAM_BOT_TOKEN: typed });
      const found = (await ask("telegram-people", {})).people;
      people.replaceChildren(found.length ? el("div", { class: "line" }, ...found.map((one) => el("button", { type: "button", class: "button small", onclick: () => {
        main.querySelector('[data-name="TELEGRAM_CHAT_ID"]').value = one.id; changed(); } }, `Use ${one.name || "this person"} (${one.id})`)))
        : el("p", { class: "help" }, "Nobody has written to the bot yet. Send it any message in Telegram, then try again."));
    } catch (error) { say(error.message); }
  };
  form("Private chat", "On Telegram you talk with the persona alone. They answer, remember, text you first when they want to and send photos. Nothing from this chat goes to Bluesky.",
    async () => {
      const v = values();
      const saved = await persona({ operator: { pronouns: v["operator.pronouns"], language: v["operator.language"].trim(), timezone: v["operator.timezone"].trim() } });
      if (Object.keys(saved.errors).length) return saved;
      state = saved.state;
      const savedPrompts = await prompts({ private_persona: v.private_persona, who_he_is: v.who_he_is });
      state = savedPrompts.state || state;
      return ask("keys", { TELEGRAM_BOT_TOKEN: v.TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID: v.TELEGRAM_CHAT_ID });
    },
    state.exists ? null : el("p", { class: "notice care" }, el("strong", {}, "Identity comes first. "), "Fill in that step, then come back here."),
    part("The two of you", "What the persona knows about you and how they treat you.",
      area("who_he_is", "Who you are to them", "What they should know about you, and who you are to each other.", state.prompts.who_he_is, PRIVATE),
      area("private_persona", "How they are with you", "Closer, sharper or calmer than in public? Empty means warm, candid and able to disagree.", state.prompts.private_persona, PRIVATE)),
    part("About you", "",
      el("div", { class: "pair" }, choice("operator.pronouns", "Your pronouns", "", op.pronouns, state.options.pronouns.map((o) => [o, o])), text("operator.language", "Your language", "", op.language),
        zone("operator.timezone", "Your time zone", "Optional, so they know when it is late for you.", op.timezone, ["", "Not set"]))),
    part("Telegram bot", "Only you are ever answered.",
      el("ol", { class: "guide" }, el("li", {}, el("span", {}, "In Telegram, write ", el("code", {}, "/newbot"), " to @BotFather.")), el("li", {}, "Paste the token it gives you below."),
        el("li", {}, "Send your new bot any message, then press Find my ID.")),
      secret("TELEGRAM_BOT_TOKEN", "Bot token", ""), secret("TELEGRAM_CHAT_ID", "Your Telegram ID", "Not your phone number. The button below finds it."),
      el("div", { class: "line" }, el("button", { type: "button", class: "button", onclick: find }, "Find my ID")), people));
}

const SLOTS = { front: "Face, from the front", body: "Whole body", smile: "Smile", open_smile: "Laughing", tilted_smile: "Smile, head tilted", half_smile: "Half smile",
  away: "Looking away", left: "From the left", right: "From the right" };

function shot(kind, name, label, there, allowed, needed) {
  const send = (event) => { const file = event.target.files[0]; if (file) beside(() => ask(`picture?kind=${kind}&name=${encodeURIComponent(name)}`, file, true), "Picture saved."); };
  const box = el("label", { class: there ? "shot full" : "shot" }, there ? "" : "Add", kind === "portrait" && el("input", { type: "file", accept: "image/png,image/jpeg,image/webp",
    disabled: !allowed, "aria-label": label, onchange: send }));
  if (there) ask(`picture?kind=${kind}&name=${encodeURIComponent(name)}`).then((blob) => box.prepend(el("img", { src: URL.createObjectURL(blob), alt: label }))).catch(() => {});
  return el("div", { class: "slot" }, box, el("span", {}, label), there
    ? el("div", {}, el("button", { type: "button", class: "link", "aria-label": `Remove: ${label}`, onclick: () => beside(() => ask(`delete-picture?kind=${kind}&name=${encodeURIComponent(name)}`, {}), "Picture removed.") }, "Remove"))
    : needed && el("small", {}, "Needed for selfies"));
}

let rightsConfirmed = false;
function looks() {
  const pics = state.pictures, slots = Object.entries(SLOTS).map(([slot, label]) => shot("portrait", slot, label, pics.portraits[slot], rightsConfirmed, pics.needed.includes(slot)));
  const rooms = Object.entries(pics.rooms).flatMap(([name, files]) => files.map((one) => shot("room", one, name.replaceAll("_", " "), true, true)));
  const room = el("input", { type: "text", placeholder: "Room, such as kitchen", "aria-label": "Name of the room" });
  const file = el("input", { type: "file", hidden: true, accept: "image/png,image/jpeg,image/webp", onchange: (event) => {
    if (event.target.files[0]) beside(() => ask(`picture?kind=room&name=${encodeURIComponent(room.value)}`, event.target.files[0], true), "Picture saved."); } });
  form("Appearance", "Reference pictures keep the face and the rooms the same in every photo. This step is optional: without pictures, the persona takes no selfies.",
    () => ask("keys", { KIE_API_KEY: values().KIE_API_KEY }),
    part("Photo service", "Makes the photos. Each one costs a few cents.", secret("KIE_API_KEY", "Kie key", "From kie.ai. If a photo cannot be made, the persona tells you.")),
    part("Portraits", "Clear pictures of one and the same face. Every photo takes after them, so choose plain ones: everyday clothes, normal light, no retouching.",
      el("label", { class: "tick consent" }, el("input", { type: "checkbox", checked: rightsConfirmed, onchange: (event) => {
        rightsConfirmed = event.target.checked;
        for (const one of main.querySelectorAll(".shot input")) one.disabled = !rightsConfirmed;
      } }), el("span", {}, "These pictures show an adult, and I have the right to use them, for example because I generated them.")),
      el("div", { class: "slots" }, ...slots)),
    part("Rooms and places", "Places in their first home, without people.",
      rooms.length > 0 && el("div", { class: "slots" }, ...rooms),
      el("div", { class: "line" }, room, el("button", { type: "button", class: "button", onclick: () => room.value.trim() ? file.click() : (say("Give the room a name first."), room.focus()) }, "Add a picture"), file)));
}

function accountsStep() {
  const results = el("ul", { class: "rows checks", hidden: true });
  const names = { bluesky: "Bluesky", openrouter: "OpenRouter", telegram: "Telegram" };
  const check = async (event) => {
    const button = event.target;
    button.disabled = true;
    try {
      const answer = await ask("check", values());
      results.hidden = false;
      results.replaceChildren(...Object.entries(answer).map(([id, one]) => el("li", {}, mark(one.ok, one.ok === null ? "" : "!"), el("div", {}, names[id], el("span", { class: "soft" }, one.says)))));
    } catch (error) { say(error.message); }
    button.disabled = false;
  };
  form("Accounts", "Keys are stored encrypted on this computer, and only your account on it can open them. Studio never shows them again and sends them only to the service they belong to.",
    () => ask("keys", values()),
    part("OpenRouter", "Pays for thinking and writing.", secret("OPENROUTER_API_KEY", "API key", "From openrouter.ai, under Keys.")),
    part("Bluesky", "Optional. Leave it empty if you only want to chat on Telegram. The persona labels this account as a bot by itself. Say in the profile that it is an AI.",
      secret("BSKY_APP_PASSWORD", "App password", "In Bluesky: Settings, Privacy and security, App passwords. Allow direct messages. Never use your real password.")),
    part("Connection test", "Asks each service once. It is free, and nothing is posted or sent.",
      el("div", { class: "line" }, el("button", { type: "button", class: "button", onclick: check }, "Test the accounts"), el("span", { class: "help" }, "Tests what is typed above, or else what is saved.")), results));
}

const GROUPS = { Spending: "How much the persona may spend.", Models: "OpenRouter model names. Empty keeps the one shown.", "What is allowed": "What the persona may do without asking.", "Local extras": "Optional features that run on this computer. Off by default.", Life: "" };

function limits() {
  const groups = new Map();
  for (const s of state.settings) groups.set(s.group, [...(groups.get(s.group) || []), s]);
  form("Settings", "Everything here already has a sensible value. Change only what you want to.", () => {
    const v = values();
    // A switch left as the program has it is not written down, like an empty field.
    for (const s of state.settings) if (s.kind === "bool") v[s.name] = v[s.name] === s.default ? "" : String(v[s.name]);
    return ask("settings", v);
  }, ...[...groups].map(([name, rows]) => part(name, GROUPS[name], el("div", { class: "rows" }, ...rows.map(setting)))));
}

function mark(done, open = "") {
  return el("span", { class: done ? "mark done" : "mark", role: "img", "aria-label": done ? "Done" : "Open" }, done ? "" : open);
}

/** Start and Stop, and what the character is doing right now. It looks again by itself while it is on the page. */
function life() {
  const name = state.exists ? state.persona.full_name : "The character", box = el("div", { class: "life", "aria-live": "polite" });
  const says = {
    off: `${name} is not running.`, starting: `Starting ${name}…`, on: `${name} is running.`,
    stopping: `${name} is finishing and saving. This can take a minute, longer while a photo is being made.`,
    elsewhere: `${name} is running in another window. Stop it there with Ctrl+C.`,
    moved: `${name} lives on another computer now, so this copy does not start: two of them would both answer you.`,
  };
  let shown = "", timer;
  const show = (one) => {
    clearTimeout(timer);
    timer = setTimeout(look, ["starting", "stopping"].includes(one.now) ? 1000 : 4000);
    if (shown === one.now + one.said) return;  // left alone while nothing changes, so a button keeps its focus
    shown = one.now + one.said;
    box.replaceChildren(el("p", {}, el("span", { class: one.now === "on" ? "dot on" : "dot", "aria-hidden": "true" }), says[one.now]),
      ...(one.said ? [el("p", { class: "notice care" }, one.said)] : []),
      ...(one.now === "off" ? [el("button", { type: "button", class: "button main", onclick: press("start") }, "Start")] : []),
      ...(["starting", "on"].includes(one.now) ? [el("button", { type: "button", class: "button", onclick: press("stop") }, "Stop")] : []));
  };
  const press = (what) => async (event) => {
    event.target.disabled = true;
    try { show(await ask(what, {})); } catch (error) { shown = ""; say(error.message); look(); }
  };
  const look = async () => {
    try { const one = await ask("running"); if (box.isConnected) show(one); }
    catch (error) { if (box.isConnected) { shown = ""; box.replaceChildren(el("p", { class: "notice care" }, error.message)); timer = setTimeout(look, 4000); } }
  };
  setTimeout(look);  // once it is on the page
  return box;
}

/** The key is shown outside the browser. Where Studio can open a window for that, a button does it. */
function memoryKey(which) {
  const way = el("div", {}, command("python scripts/maintain.py show-memory-key" + which));
  ask("running").then((one) => {
    if (one.window) way.replaceChildren(el("button", { type: "button", class: "button", onclick: async () => {
      try { await ask("show-key", {}); say("The key is in a new window."); } catch (error) { say(error.message); }
    } }, "Show the key in a new window"));
  }).catch(() => {});
  return way;
}

function start() {
  const open = state.ready.filter((row) => row.needed && !row.done), memory = state.ready.find((row) => row.id === "memory").done;
  const where = { persona: "who", character: "character", looks: "looks", telegram: "telegram", bluesky: state.persona.handle ? "accounts" : "who", openrouter: "accounts" };
  const begin = async () => {
    try {
      const answer = await ask("begin", {});
      state = answer.state;
      draw();
      say(answer.says || "The memory is ready.");
    } catch (error) { say(error.message); }
  };
  const save = async () => {
    try {
      const url = URL.createObjectURL(await ask("export"));
      el("a", { href: url, download: "persona.zip" }).click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { say(error.message); }
  };
  const which = state.name ? ` --persona ${state.name}` : "";
  const row = (one) => el("li", {}, mark(one.done), el("div", {}, one.label, !one.needed && el("span", { class: "soft" }, "Optional")),
    !one.done && (where[one.id] ? el("button", { type: "button", class: "button small", onclick: () => go(where[one.id]) }, "Fill in")
      : el("button", { type: "button", class: "button small", disabled: !state.exists, onclick: begin }, "Create")));
  main.replaceChildren(el("div", { class: "page" }, el("div", { class: "content" },
    el("h1", {}, open.length ? "Launch" : "Ready to launch"),
    el("p", { class: "lead" }, open.length ? "Finish the open parts below, then start the persona from here." : "Everything the persona needs is in place."),
    part("Checklist", open.length ? `${open.length} still open.` : "All done.", el("ul", { class: "rows checks" }, ...state.ready.map(row)),
      memory && el("p", { class: "notice care" }, el("strong", {}, "Save the memory key in a password manager. "),
        "It is the only key to this persona's memories, and nobody can restore it. It is never shown on this page."),
      memory && memoryKey(which)),
    !open.length && part("Go live", `The persona answers you on Telegram${state.persona.handle ? ", may post on Bluesky," : ""} and spends money within your limits.`, life(),
      el("p", { class: "help" }, "It lives as long as the Studio window is open and this computer is awake; this page may be closed. What you change in Studio counts from the next start. To leave it on day and night, use a small server: deploy/README_VPS.md shows how.")),
    !open.length && part("In a terminal", "The same without Studio. The first two send nothing and cost nothing.",
      command("python agent_runner.py --status" + which),
      command("python agent_runner.py --preflight" + which),
      command("python agent_runner.py --daemon" + which),
      el("p", { class: "help" }, "Ctrl+C stops it and saves. Never run two copies at once.")),
    part("Folder", state.name ? "Everything of this character, apart from the code and from other characters." : "This character lies loose in the program's folder.",
      el("code", { class: "path" }, state.folder), el("p", { class: "help" }, "Who they are, the keys and the memory. Do not move or delete it while the persona runs.")),
    state.exists && part("Export", "One file with who they are, their texts and pictures.",
      el("p", { class: "help" }, "Keys, chats and memories are not in it. The texts about you are, and the file is not encrypted: share it with care."),
      el("div", { class: "line" }, el("button", { type: "button", class: "button", onclick: save }, "Export the persona")))), bar()));
}

const steps = [
  { id: "who", label: "Identity", needs: ["persona"], draw: who }, { id: "character", label: "Character", needs: ["character"], draw: character },
  { id: "telegram", label: "Private chat", needs: ["telegram"], draw: telegram }, { id: "looks", label: "Appearance", needs: ["looks"], optional: true, draw: looks },
  { id: "accounts", label: "Accounts", needs: ["bluesky", "openrouter"], draw: accountsStep }, { id: "limits", label: "Settings", needs: [], optional: true, draw: limits },
  { id: "start", label: "Launch", needs: ["memory"], draw: start }];

function draw() {
  const done = (one) => one.needs.length > 0 && one.needs.map((id) => state.ready.find((row) => row.id === id)).every((row) => row.done || (!one.optional && !row.needed));
  if (!steps.some((one) => one.id === step)) step = steps[0].id;
  const needed = steps.filter((one) => !one.optional), ready = needed.filter(done).length, meter = document.getElementById("progress");
  document.getElementById("who").textContent = state.exists ? state.persona.full_name : state.name || "New persona";
  document.getElementById("count").textContent = `${ready} of ${needed.length} steps done`;
  meter.max = needed.length;
  meter.value = ready;
  document.getElementById("steps").replaceChildren(...steps.map((one, at) => el("li", {}, el("button", { type: "button", ...(one.id === step ? { "aria-current": "step" } : {}), onclick: () => go(one.id) },
    mark(done(one), String(at + 1)), el("span", {}, one.label), one.optional && el("small", {}, "Optional")))));
  document.querySelector("nav [aria-current]").scrollIntoView({ block: "nearest", inline: "center" });
  steps.find((one) => one.id === step).draw();
}

const leaving = () => !dirty || confirm("Leave without saving what you typed here?");

function go(id) {
  if (id === step || !leaving()) return;
  dirty = false;
  step = id;
  history.pushState(null, "", address(chosen, id));
  draw();
  window.scrollTo(0, 0);
  main.focus();
}

// --- Which character ---

const address = (who, at) => `#${encodeURIComponent(who)}/${at}`;

let visit = 0;
/** Show what the address names; without a character there, the only one, or the list. */
async function arrive() {
  const [who, at] = location.hash.slice(1).split("/");
  const same = state && chosen && who === encodeURIComponent(chosen);
  const mine = ++visit;
  dirty = false;
  step = at || "";
  if (same) return draw();
  state = undefined;
  main.replaceChildren();
  frame(false);
  try {
    chosen = decodeURIComponent(who);
    if (!chosen) {
      const found = await ask("characters");
      if (!found.start || step === "all") return characters(found);
      chosen = found.start;
      history.replaceState(null, "", address(chosen, step || steps[0].id));
    }
    state = await ask("state");
    frame(true);
    draw();
  } catch (error) {
    if (mine !== visit) return;
    document.getElementById("all").hidden = false;
    main.replaceChildren(el("div", { class: "content" }, el("p", { class: "notice care", role: "alert" }, error.message)));
  }
}

/** The parts beside the page that belong to one character. */
function frame(shown) {
  for (const one of document.querySelectorAll(".persona, nav, #all")) one.hidden = !shown;
}

function open(who, at = "") {
  history.pushState(null, "", address(who, at));
  arrive();
  window.scrollTo(0, 0);
}

function characters(found) {
  const create = async (event) => {
    event.preventDefault();
    try { open((await ask("new", values())).id, "who"); } catch (error) { showErrors({ name: error.message }); }
  };
  main.replaceChildren(el("div", { class: "content" }, el("h1", {}, "Characters"),
    el("p", { class: "lead" }, "Each character has a folder of its own, apart from the code: who they are, the keys and the memory."),
    found.characters.length > 0 && part("Open", "The ones on this computer.", el("ul", { class: "rows" }, ...found.characters.map((one) =>
      el("li", {}, el("div", {}, el("strong", {}, one.name), el("span", { class: "help path" }, one.folder)),
        el("button", { type: "button", class: "button small", "aria-label": `Open ${one.name}`, onclick: () => open(one.id) }, "Open"))))),
    part("New character", "Makes an empty folder, then you fill in the rest.", el("form", { class: "body", noValidate: true, onsubmit: create },
      text("name", "Name", `The folder gets this name, in ${found.folder}. What the character is called comes next and can be different.`, "", { maxLength: 40 }),
      el("div", { class: "line" }, el("button", { type: "submit", class: "button main" }, "Create"))))));
}

// --- Updates ---

const updates = document.getElementById("updates"), news = document.getElementById("update");
const ZIP = "https://github.com/Protoxid/unscriptle/archive/refs/heads/main.zip";
let update = null;  // what GitHub said; null while nobody asked
// A browser can forbid a page to remember anything: then it looks each time.
const looking = () => { try { return localStorage.getItem("updates") !== "off"; } catch { return true; } };

async function look() {
  try {  // not with ask(): this belongs to no character, and one may be opened meanwhile
    const answer = await fetch("/api/update", { headers: { "X-Studio-Token": token } });
    if (!answer.ok) throw new Error();
    update = await answer.json();
  } catch { update = { status: "unknown", how: "", changes: [], more: 0 }; }
  const there = update.status === "new";
  updates.textContent = there ? "New version available" : "Updates";
  updates.classList.toggle("news", there);
  if (news.open) tell();
}

function howTo(how) {
  const install = el("div", {}, el("p", { class: "help" }, "Not needed if you open Studio with start-studio.bat: it installs by itself."), command("pip install -r requirements.txt"));
  const stop = el("li", {}, el("span", {}, "Press Ctrl+C in the Studio window and wait for “Closed.” It stops the characters you started here first. Stop one that runs in a window of its own the same way."));
  const start = el("li", {}, el("span", {}, "Start Studio and your character again."));
  if (how === "git") return el("ol", { class: "guide" }, stop, el("li", {}, el("div", {}, "In the program's folder, run:", command("git pull"), install)), start);
  return el("ol", { class: "guide" }, stop,
    el("li", {}, el("span", {}, el("a", { href: ZIP, target: "_blank", rel: "noopener noreferrer" }, "Download the new version"), " and unpack it into a new folder.")),
    el("li", {}, el("span", {}, "Move the folder ", el("code", {}, "characters"), " from the old folder into the new one. It holds your characters, their keys and their memory. If the old one also has ", el("code", {}, "persona"), ", ", el("code", {}, "data"), " or ", el("code", {}, ".env"), " of its own, move those too.")),
    el("li", {}, el("div", {}, "In the new folder, run:", install)), start);
}

function tell() {
  const says = !update ? (looking() ? "Looking…" : "Studio does not look for new versions.")
    : update.status === "new" ? "Your characters, keys and memories stay as they are."
    : update.status === "latest" ? "You have the newest version."
    : update.how === "other" ? "This copy cannot be compared with the one on GitHub: it came from somewhere else, or was changed."
    : "GitHub could not be asked. Try again later.";
  const fresh = update && update.status === "new";
  news.replaceChildren(el("h2", { id: "update-title" }, fresh ? "New version available" : "Updates"), el("p", {}, says),
    ...(fresh ? [el("h3", {}, "What changed"), el("ul", { class: "changes" }, ...update.changes.map((one) => el("li", {}, one)), update.more > 0 && el("li", {}, `and ${update.more} more`)),
      el("h3", {}, "How to update"), howTo(update.how)] : []),
    el("label", { class: "tick" }, el("input", { type: "checkbox", checked: looking(), onchange: (event) => {
      try { localStorage.setItem("updates", event.target.checked ? "on" : "off"); } catch { say("This browser does not let Studio remember that."); }
      if (event.target.checked && !update) { look(); tell(); }
    } }), "Look for new versions when Studio opens"),
    el("p", { class: "help" }, "Studio asks GitHub for the latest changes. It sends nothing about you or your characters."),
    el("div", { class: "line" }, el("button", { type: "button", class: "button", onclick: () => news.close() }, "Close")));
}

updates.addEventListener("click", () => { tell(); news.append(note); news.showModal(); });
news.addEventListener("close", () => document.body.append(note));  // a message under an open window would not be seen
if (looking()) look();

document.getElementById("all").addEventListener("click", () => { if (leaving()) open("", "all"); });
window.addEventListener("popstate", arrive);
window.addEventListener("beforeunload", (event) => { if (dirty) event.preventDefault(); });
arrive();
