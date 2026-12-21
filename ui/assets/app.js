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
  $("#send").disabled = Boolean(current) || !input.value.trim();
}
input.oninput = resize;
input.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!$("#send").disabled) form.requestSubmit();
  }
};
$("#reset").onclick = () => {
  current?.abort();
  current = null;
  chat.replaceChildren();
  $("#intro").hidden = false;
  input.value = "";
  resize();
  input.focus();
};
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
  if (!question || current) return;
  const request = new AbortController();
  current = request;
  $("#intro").hidden = true;
  add(chat, "article", question).className = "user";
  const reply = add(chat, "article", "");
  reply.className = "reply";
  reply.append($("strong svg").cloneNode(true));
  const box = add(reply, "div", "Recherche dans les documents…");
  input.value = "";
  resize();
  input.focus();
  main.scrollTop = main.scrollHeight;
  const timeout = setTimeout(()=>request.abort(),30000);
  try {
    const result = await search(question,mode,request.signal);
    if (current === request) render(box,result);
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
resize();
