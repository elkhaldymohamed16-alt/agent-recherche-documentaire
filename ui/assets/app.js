"use strict";
const $ = s => document.querySelector(s);
const form = $("form"), input = $("#question"), chat = $("#chat"), main = $("main");
let current = null;
function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function resize() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
  $("#send").disabled = !ready || Boolean(current) || !input.value.trim();
}
input.oninput = resize;
input.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!$("#send").disabled) form.requestSubmit();
  }
};
// Les contenus restent dans IndexedDB, dans le profil de ce navigateur.
const mobile = matchMedia("(max-width:800px)");
const dialog = $("dialog");
const sessions = new Map();
let active = null, pendingDelete = null, db = null, ready = false;
const sessionKey = "atlas.current.v1";

function panel(open) {
  document.body.classList.toggle("panel", open);
  $("#toggle").setAttribute("aria-expanded", String(open));
  for (const part of [main, $("footer"), $("header")]) part.inert = mobile.matches && open;
  if (mobile.matches && open) $("#close").focus();
}
$("#toggle").onclick = () => panel(!document.body.classList.contains("panel"));
$("#close").onclick = $("#shade").onclick = () => {panel(false);$("#toggle").focus();};
mobile.onchange = () => panel(!mobile.matches);
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !dialog.open && mobile.matches) panel(false);
});
panel(!mobile.matches);

function titleFor(text) {
  const clean = text.replace(/\s+/g," ").trim().replace(/[?.!]+$/u,"").trim();
  const law = clean.match(/\bloi\s+(?:n°\s*)?(\d{1,4}-\d{1,4})/i);
  if (law && /autorité|supervis|contrôle/i.test(clean)) return "Loi "+law[1]+" · Autorité";
  if (law) return "Loi "+law[1]+" · "+(clean.split(law[0]).at(-1).trim().slice(0,24) || "Cadre légal");
  if (/artefacts?/i.test(clean) && /versionn/i.test(clean)) return "Artefacts à versionner";
  const topic = clean
    .replace(/^(?:quels? sont|quelles? sont|quel est|quelle est|qu’est-ce que|qu'est-ce que|explique[- ]moi|peux-tu expliquer|comment|pourquoi)\s+/i,"")
    .replace(/^(?:quel|quelle|quels|quelles|expliquer|définir|décrire)\s+/i,"")
    .replace(/^(?:les|le|la|des|un|une)\s+/i,"").trim() || clean || text;
  const words = topic.split(" ");
  const head = words.slice(0,8).join(" ");
  return head.charAt(0).toLocaleUpperCase("fr") + head.slice(1,60) +
    (words.length > 8 || head.length > 60 ? "…" : "");
}
function notify(message) {
  $("#warning").hidden = !message;
  $("#warning").textContent = message;
}
function openDatabase() {
  return new Promise((resolve,reject) => {
    const r = indexedDB.open("atlas.discussions",1);
    r.onupgradeneeded = () => r.result.createObjectStore("history",{keyPath:"id"});
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}
function store(action, value) {
  return new Promise((resolve,reject) => {
    const tx = db.transaction("history",action==="getAll"?"readonly":"readwrite");
    const table = tx.objectStore("history");
    const r = action==="getAll" ? table.getAll() : table[action](value);
    tx.oncomplete = () => resolve(r.result);
    tx.onabort = () => reject(tx.error);
  });
}
function remember() {
  try {
    if (active) sessionStorage.setItem(sessionKey,active.id);
    else sessionStorage.removeItem(sessionKey);
  } catch { /* Le stockage de session peut être désactivé. */ }
}
function sidebar() {
  const nav = $("nav");
  nav.replaceChildren();
  $("#empty").hidden = sessions.size>0;
  const today = new Date();
  today.setHours(0,0,0,0);
  const yesterday = new Date(today);
  yesterday.setDate(today.getDate()-1);
  let group;
  for (const item of [...sessions.values()].sort((a,b)=>b.updated-a.updated)) {
    const label = item.updated>=today ? "Aujourd’hui" : item.updated>=yesterday ? "Hier" : "Précédemment";
    if (label!==group) {add(nav,"h2",label);group=label;}
    const row = add(nav,"div","");
    row.className = "entry" + (active?.id===item.id?" active":"");
    const open = add(row,"button",item.title);
    open.className="open";
    open.title=item.title;
    if (active?.id===item.id) open.setAttribute("aria-current","true");
    open.onclick = () => selectSession(item);
    const del = add(row,"button","");
    del.className="trash";
    del.setAttribute("aria-label","Supprimer "+item.title);
    del.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/></svg>';
    del.onclick = () => {
      pendingDelete=item;
      $("#deleteName").textContent=item.title;
      dialog.showModal();
      $("#cancel").focus();
    };
  }
}
$("#cancel").onclick=()=>dialog.close();
dialog.onclose=()=>{pendingDelete=null;};
$("#remove").onclick=async()=>{
  const item=pendingDelete;
  if (!item) return;
  $("#remove").disabled=true;
  if (active===item) {current?.abort();current=null;}
  try {
    if (db) await store("delete",item.id);
    sessions.delete(item.id);
    dialog.close();
    if (active===item) selectSession(null);
    else sidebar();
  } catch {
    dialog.close();
    notify("Suppression impossible. Réessayez.");
    selectSession(active);
  } finally {$("#remove").disabled=false;}
};

function messages(question) {
  add(chat,"article",question).className="user";
  const reply=add(chat,"article","");
  reply.className="reply";
  reply.append($("strong svg").cloneNode(true));
  return add(reply,"div","Recherche dans les documents…");
}
function selectSession(item) {
  current?.abort();
  current=null;
  active=item;
  remember();
  chat.replaceChildren();
  $("#intro").hidden=Boolean(item);
  if (item) {
    for (const turn of item.turns) render(messages(turn.question),turn.result);
    $("#mode").value=item.turns.at(-1).mode;
  }
  sidebar();
  if (mobile.matches) panel(false);
  input.value="";
  resize();
  main.scrollTop=main.scrollHeight;
}
$("#reset").onclick=()=>{selectSession(null);input.focus();};

async function restore() {
  try {
    db=await openDatabase();
    for (const s of await store("getAll")) sessions.set(s.id,s);
  } catch {
    db=null;
    notify("Stockage local indisponible. Les discussions resteront en mémoire pendant cette visite.");
  }
  let id;
  try {id=sessionStorage.getItem(sessionKey);} catch {}
  ready=true;
  selectSession(sessions.get(id)||null);
}
for (const idea of document.querySelectorAll("[data-q]")) {
  idea.onclick = () => {
    input.value = idea.dataset.q;
    resize();
    form.requestSubmit();
  };
}
async function search(question, mode, signal) {
  const collections = /\b[A-Z]{3}-\d{3}\b/i.test(question) ? ["extended","sample"] : ["sample","extended"];
  for (const corpus of collections) {
    const res = await fetch("/ask", {
      method:"POST", headers:{"Content-Type":"application/json"}, signal,
      body: JSON.stringify({question, mode, corpus, top_k:3})
    });
    if (!res.ok) throw Error("Recherche indisponible");
    const result = await res.json();
    if (!result.abstention && result.citations.length) return result;
  }
  return null;
}
function render(box, result) {
  if (!result) {
    box.textContent = "Je n’ai pas trouvé de réponse dans les documents disponibles.";
    return;
  }
  box.replaceChildren();
  const first = result.citations[0];
  add(box, "p", first.texte);
  const refs = add(box, "details", "");
  add(refs, "summary", result.corpus === "extended" ? "Sources · Guides synthétiques" : "Sources");
  for (const c of result.citations) {
    const item = add(refs, "div", "");
    add(item, "b", c.source);
    add(item, "span", c.section);
    if (c !== first) add(item, "p", c.texte);
  }
}
form.onsubmit = async e => {
  e.preventDefault();
  const question = input.value.trim(), mode = $("#mode").value;
  if (!ready || !question || current) return;
  const request = new AbortController();
  current = request;
  $("#intro").hidden = true;
  const box = messages(question);
  const reply = box.parentElement;
  input.value = "";
  resize();
  input.focus();
  main.scrollTop = main.scrollHeight;
  const timeout = setTimeout(()=>request.abort(),30000);
  try {
    const result = await search(question,mode,request.signal);
    if (current !== request) return;
    render(box,result);
    if (!active) {
      active = {id:crypto.randomUUID(), title:titleFor(question), turns:[]};
      sessions.set(active.id,active);
    }
    active.turns.push({question,mode,result});
    active.updated=Date.now();
    remember();
    sidebar();
    if (db) {
      try {await store("put",active);}
      catch {notify("Enregistrement impossible. Vérifiez l’espace disponible du navigateur.");}
    }
  } catch {
    if (current === request) {
      box.textContent = "La recherche a échoué. Vérifiez la connexion et réessayez.";
      if (!input.value) input.value = question;
    }
  } finally {
    clearTimeout(timeout);
    if (current === request) {
      current = null;
      resize();
      reply.scrollIntoView({block:"nearest"});
    }
  }
};
restore();
