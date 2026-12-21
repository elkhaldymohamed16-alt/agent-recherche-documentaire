"use strict";
const el = selector => document.querySelector(selector);
const form = el("form"), corpus = el("#corpus"), question = el("#question");
const answer = el("#answer"), info = el("#info"), rows = el("tbody");
const pct = x => (100*x).toFixed(1)+" %";
function add(parent, tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  parent.append(node);
  return node;
}
async function get(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(()=>({}));
    throw Error(typeof body.detail==="string" ? body.detail : "Requête refusée ("+response.status+")");
  }
  return response.json();
}
let generation = 0;
async function refresh(){
  const id = ++generation, suffix = "?corpus="+corpus.value;
  rows.replaceChildren();
  answer.replaceChildren();
  info.textContent = "Lecture du corpus…";
  el("#note").textContent = "";
  try {
    const h = await get("/health"+suffix);
    if(id!==generation) return;
    info.textContent = [h.nb_documents+" documents",h.nb_passages+" passages",h.modele||"ML indisponible"].join(" · ");
    const data = await get("/metrics"+suffix);
    if(id!==generation) return;
    el("#note").textContent = data[0].nb_questions+" questions dont "+data[0].nb_hors_corpus+" hors corpus. "+
      (corpus.value==="extended" ? "Les questions ciblées incluent la référence du guide, ce qui facilite la recherche." : "Une seule question hors corpus. Interprétez ce taux avec prudence.");
    for(const r of data){
      const tr = add(rows,"tr","");
      for(const v of [r.experience,pct(r.recall_at_1),pct(r.recall_at_3),pct(r.couverture_complete_at_3),r.mrr,pct(r.taux_abstention_hors_corpus),r.fausses_abstentions,r.latence_p95_ms]) add(tr,"td",v);
    }
  } catch(e) { if(id===generation) el("#note").textContent = info.textContent = e.message; }
}
corpus.onchange = ()=>{question.value="";refresh();};
el("#example").onclick = ()=>{
  question.value = corpus.value==="sample" ? "Quelle autorité supervise la loi 09-08 au Maroc ?" : "Quel est le seuil opérationnel et la métrique suivie pour la notification d'incident de sécurité (CON-060) ?";
  question.focus();
};
form.onsubmit = async event=>{
  event.preventDefault();
  if(!question.value.trim()){question.focus();return;}
  const payload = {question:question.value.trim(),corpus:corpus.value,mode:el("#mode").value,top_k:Number(el("#count").value)};
  answer.textContent="Recherche en cours…";
  for(const c of form.elements)c.disabled=true;
  try{
    const r=await get("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    answer.replaceChildren();
    add(answer,"h2",r.abstention?"Réponse indisponible":"Extrait le mieux classé");
    add(answer,"article",r.reponse);
    add(answer,"p",[r.mode,"Score "+r.score_max,"Seuil "+r.seuil,r.latence_ms+" ms","Domaine prédit : "+(r.domaine_predit||"—")].join(" · "));
    for(const [i,c] of r.citations.entries()){
      const d=add(answer,"details","");
      add(d,"summary",(i+1)+". "+c.source+" · "+c.section+" · "+c.score);
      add(d,"p",c.texte);
      add(d,"small",Object.entries(c.scores_detail).map(([k,v])=>k+" "+v).join(" · "));
    }
  }catch(e){answer.textContent=e.message;}
  finally{for(const c of form.elements)c.disabled=false;}
};
refresh();
